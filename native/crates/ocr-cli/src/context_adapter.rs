//! Experimental 65 KB 1-layer bidirectional residual line-context adapter (`[L, 128] -> [L, 128]`).
//!
//! Applied to L2-normalized per-character embeddings BEFORE `.q8pack` CosFace prototype lookup.
//! Pure Rust, zero Python, with finite-difference gradient verification.

use crate::{
    apply_jp_heuristics, crop_line_chars_to_32x32_u8, fresh_random_seed, next_arg,
    select_sample_indices, BenchItem,
};
use ocr_formats::{LocrFile, Q8PackFile};
use ocr_infer::{Prediction, StandaloneRecogniser};
use ocr_render::compositor::{render_glyph_u8_with_profile, AugmentConfig};
use ocr_render::{BackgroundBank, FontBank};
use ocr_train::TrainableModel;
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

const D: usize = 128;
const R: usize = 32;
const NH: usize = 4;
const N_BINS: usize = 7; // rel dist bins: <-2, -2, -1, 0, +1, +2, >+2
const EPS: f32 = 1e-6;

#[inline]
fn rel_bin(j: usize, i: usize) -> usize {
    let diff = j as isize - i as isize;
    match diff {
        d if d <= -3 => 0,
        -2 => 1,
        -1 => 2,
        0 => 3,
        1 => 4,
        2 => 5,
        _ => 6,
    }
}

/// 1-layer bidirectional residual context adapter (`16,540` params = `66,160` bytes FP32 ≈ 64.6 KiB).
#[derive(Clone)]
pub struct ContextAdapter {
    pub d: usize,
    pub r: usize,
    pub nh: usize,
    pub hd: usize,
    pub norm_g: Vec<f32>,   // [D]
    pub wq: Vec<f32>,       // [R, D]
    pub wk: Vec<f32>,       // [R, D]
    pub wv: Vec<f32>,       // [R, D]
    pub wo: Vec<f32>,       // [D, R] (zero-initialized -> exact identity at step 0)
    pub rel_bias: Vec<f32>, // [NH, N_BINS]
}

#[derive(Clone)]
struct AdapterGrads {
    norm_g: Vec<f32>,
    wq: Vec<f32>,
    wk: Vec<f32>,
    wv: Vec<f32>,
    wo: Vec<f32>,
    rel_bias: Vec<f32>,
}

impl AdapterGrads {
    fn zeros(d: usize, r: usize, nh: usize) -> Self {
        Self {
            norm_g: vec![0.0; d],
            wq: vec![0.0; r * d],
            wk: vec![0.0; r * d],
            wv: vec![0.0; r * d],
            wo: vec![0.0; d * r],
            rel_bias: vec![0.0; nh * N_BINS],
        }
    }

    fn add_assign(&mut self, other: &Self) {
        for (a, b) in self.norm_g.iter_mut().zip(&other.norm_g) {
            *a += *b;
        }
        for (a, b) in self.wq.iter_mut().zip(&other.wq) {
            *a += *b;
        }
        for (a, b) in self.wk.iter_mut().zip(&other.wk) {
            *a += *b;
        }
        for (a, b) in self.wv.iter_mut().zip(&other.wv) {
            *a += *b;
        }
        for (a, b) in self.wo.iter_mut().zip(&other.wo) {
            *a += *b;
        }
        for (a, b) in self.rel_bias.iter_mut().zip(&other.rel_bias) {
            *a += *b;
        }
    }
}

struct AdapterCache {
    inv_rms: Vec<f32>,
    xn: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    p: Vec<f32>,
    ctx: Vec<f32>,
    y_norm: Vec<f32>,
    y_inv_norm: Vec<f32>,
}

impl AdapterCache {
    fn new() -> Self {
        Self {
            inv_rms: Vec::new(),
            xn: Vec::new(),
            q: Vec::new(),
            k: Vec::new(),
            v: Vec::new(),
            p: Vec::new(),
            ctx: Vec::new(),
            y_norm: Vec::new(),
            y_inv_norm: Vec::new(),
        }
    }
}

impl ContextAdapter {
    pub fn new(d: usize, r: usize, nh: usize, seed: u64) -> Self {
        assert_eq!(r % nh, 0, "r must be divisible by nh");
        let mut rng = SmallRng::seed_from_u64(seed);
        let bound_qkv = (1.0 / d as f32).sqrt();
        let wq = (0..r * d).map(|_| rng.gen_range(-bound_qkv..=bound_qkv)).collect();
        let wk = (0..r * d).map(|_| rng.gen_range(-bound_qkv..=bound_qkv)).collect();
        let wv = (0..r * d).map(|_| rng.gen_range(-bound_qkv..=bound_qkv)).collect();
        // Zero-init wo so initial adapter is exact identity (y = x).
        let wo = vec![0.0; d * r];
        Self {
            d,
            r,
            nh,
            hd: r / nh,
            norm_g: vec![1.0; d],
            wq,
            wk,
            wv,
            wo,
            rel_bias: vec![0.0; nh * N_BINS],
        }
    }

    pub fn param_count(&self) -> usize {
        self.norm_g.len()
            + self.wq.len()
            + self.wk.len()
            + self.wv.len()
            + self.wo.len()
            + self.rel_bias.len()
    }

    pub fn fp32_bytes(&self) -> usize {
        self.param_count() * 4
    }

    pub fn flat_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.fp32_bytes() + 16);
        out.extend_from_slice(b"LCA1");
        out.extend_from_slice(&(self.d as u32).to_le_bytes());
        out.extend_from_slice(&(self.r as u32).to_le_bytes());
        out.extend_from_slice(&(self.nh as u32).to_le_bytes());
        for slice in [
            &self.norm_g,
            &self.wq,
            &self.wk,
            &self.wv,
            &self.wo,
            &self.rel_bias,
        ] {
            for &v in slice {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        out
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        let bytes = fs::read(path)
            .map_err(|e| format!("Failed to read context adapter {}: {e}", path.display()))?;
        if bytes.len() < 16 || &bytes[0..4] != b"LCA1" {
            return Err(format!(
                "Invalid context adapter magic/header in {}",
                path.display()
            ));
        }
        let d = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
        let r = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        let nh = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        if d == 0 || r == 0 || nh == 0 || r % nh != 0 {
            return Err(format!(
                "Invalid context adapter dims (d={d}, r={r}, nh={nh}) in {}",
                path.display()
            ));
        }
        let n_floats = d + r * d + r * d + r * d + d * r + nh * N_BINS;
        let expected_bytes = 16 + n_floats * 4;
        if bytes.len() != expected_bytes {
            return Err(format!(
                "Context adapter size mismatch in {}: got {} bytes, expected {}",
                path.display(),
                bytes.len(),
                expected_bytes
            ));
        }
        let mut off = 16usize;
        let mut read_vec = |len: usize| -> Vec<f32> {
            let mut v = Vec::with_capacity(len);
            for _ in 0..len {
                let val = f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
                v.push(val);
                off += 4;
            }
            v
        };
        let norm_g = read_vec(d);
        let wq = read_vec(r * d);
        let wk = read_vec(r * d);
        let wv = read_vec(r * d);
        let wo = read_vec(d * r);
        let rel_bias = read_vec(nh * N_BINS);
        Ok(Self {
            d,
            r,
            nh,
            hd: r / nh,
            norm_g,
            wq,
            wk,
            wv,
            wo,
            rel_bias,
        })
    }

    /// Forward pass over a line of embeddings `x` (`[len, d]`), returning L2-normalized `[len, d]`.
    pub fn forward(&self, x: &[f32], len: usize) -> Vec<f32> {
        if len == 0 {
            return Vec::new();
        }
        let mut cache = AdapterCache::new();
        self.forward_with_cache(x, len, &mut cache);
        cache.y_norm
    }

    fn forward_with_cache(&self, x: &[f32], len: usize, c: &mut AdapterCache) {
        let d = self.d;
        let r = self.r;
        let nh = self.nh;
        let hd = self.hd;
        let scale = 1.0 / (hd as f32).sqrt();

        c.inv_rms.resize(len, 0.0);
        c.xn.resize(len * d, 0.0);
        c.q.resize(len * r, 0.0);
        c.k.resize(len * r, 0.0);
        c.v.resize(len * r, 0.0);
        c.p.resize(nh * len * len, 0.0);
        c.ctx.resize(len * r, 0.0);
        c.y_norm.resize(len * d, 0.0);
        c.y_inv_norm.resize(len, 0.0);

        // 1. RMSNorm
        for t in 0..len {
            let xr = &x[t * d..(t + 1) * d];
            let mut ss = 0.0f32;
            for &v in xr {
                ss += v * v;
            }
            let inv = 1.0 / (ss / d as f32 + EPS).sqrt();
            c.inv_rms[t] = inv;
            let xnr = &mut c.xn[t * d..(t + 1) * d];
            for j in 0..d {
                xnr[j] = xr[j] * inv * self.norm_g[j];
            }
        }

        // 2. Q, K, V projections: [len, d] @ [r, d]^T -> [len, r]
        for t in 0..len {
            let xnr = &c.xn[t * d..(t + 1) * d];
            for o in 0..r {
                let wqr = &self.wq[o * d..(o + 1) * d];
                let wkr = &self.wk[o * d..(o + 1) * d];
                let wvr = &self.wv[o * d..(o + 1) * d];
                let mut sq = 0.0f32;
                let mut sk = 0.0f32;
                let mut sv = 0.0f32;
                for j in 0..d {
                    let xv = xnr[j];
                    sq += wqr[j] * xv;
                    sk += wkr[j] * xv;
                    sv += wvr[j] * xv;
                }
                c.q[t * r + o] = sq;
                c.k[t * r + o] = sk;
                c.v[t * r + o] = sv;
            }
        }

        // 3. Bidirectional MHA with 1D relative position bias
        for h in 0..nh {
            let hoff = h * hd;
            let p_h = &mut c.p[h * len * len..(h + 1) * len * len];
            for i in 0..len {
                let qi = &c.q[i * r + hoff..i * r + hoff + hd];
                let pr = &mut p_h[i * len..(i + 1) * len];
                let mut mx = f32::NEG_INFINITY;
                for j in 0..len {
                    let kj = &c.k[j * r + hoff..j * r + hoff + hd];
                    let mut dot = 0.0f32;
                    for m in 0..hd {
                        dot += qi[m] * kj[m];
                    }
                    let s = dot * scale + self.rel_bias[h * N_BINS + rel_bin(j, i)];
                    pr[j] = s;
                    if s > mx {
                        mx = s;
                    }
                }
                let mut sum_e = 0.0f32;
                for v in pr.iter_mut() {
                    let e = (*v - mx).exp();
                    *v = e;
                    sum_e += e;
                }
                let inv_s = 1.0 / sum_e;
                for v in pr.iter_mut() {
                    *v *= inv_s;
                }
                let ctx_i = &mut c.ctx[i * r + hoff..i * r + hoff + hd];
                ctx_i.fill(0.0);
                for j in 0..len {
                    let pj = pr[j];
                    let vj = &c.v[j * r + hoff..j * r + hoff + hd];
                    for m in 0..hd {
                        ctx_i[m] += pj * vj[m];
                    }
                }
            }
        }

        // 4. Residual output projection + L2 norm
        for t in 0..len {
            let ct = &c.ctx[t * r..(t + 1) * r];
            let xt = &x[t * d..(t + 1) * d];
            let yt = &mut c.y_norm[t * d..(t + 1) * d];
            let mut ss = 0.0f32;
            for o in 0..d {
                let wor = &self.wo[o * r..(o + 1) * r];
                let mut delta = 0.0f32;
                for j in 0..r {
                    delta += wor[j] * ct[j];
                }
                let yv = xt[o] + delta;
                yt[o] = yv;
                ss += yv * yv;
            }
            let inv = 1.0 / (ss + 1e-12).sqrt();
            c.y_inv_norm[t] = inv;
            for v in yt.iter_mut() {
                *v *= inv;
            }
        }
    }

    /// Forward + backward for one line using frozen normalized prototypes `[nc, d]`.
    /// Accumulates gradients into `grads` and returns `(loss_sum, correct_count)`.
    fn fwd_bwd_line(
        &self,
        x: &[f32],
        labels: &[usize],
        proto_norm: &[f32],
        n_classes: usize,
        cos_scale: f32,
        inv_norm_tokens: f32,
        res_reg: f32,
        c: &mut AdapterCache,
        grads: &mut AdapterGrads,
    ) -> (f32, usize) {
        let len = labels.len();
        if len == 0 {
            return (0.0, 0);
        }
        self.forward_with_cache(x, len, c);

        let d = self.d;
        let r = self.r;
        let nh = self.nh;
        let hd = self.hd;
        let scale = 1.0 / (hd as f32).sqrt();

        let mut loss_sum = 0.0f32;
        let mut correct = 0usize;
        let mut d_y = vec![0.0f32; len * d];
        let mut logits = vec![0.0f32; n_classes];

        // Loss + d_y_norm + l2norm_bw per token
        for t in 0..len {
            let yt = &c.y_norm[t * d..(t + 1) * d];
            let lbl = labels[t];
            let mut mx = f32::NEG_INFINITY;
            let mut best_c = 0usize;
            for cls in 0..n_classes {
                let pr = &proto_norm[cls * d..(cls + 1) * d];
                let mut dot = 0.0f32;
                for j in 0..d {
                    dot += yt[j] * pr[j];
                }
                let l = cos_scale * dot;
                logits[cls] = l;
                if l > mx {
                    mx = l;
                    best_c = cls;
                }
            }
            if best_c == lbl {
                correct += 1;
            }
            let mut sum_e = 0.0f32;
            for v in logits.iter_mut() {
                let e = (*v - mx).exp();
                *v = e;
                sum_e += e;
            }
            let inv_s = 1.0 / sum_e;
            let p_lbl = (logits[lbl] * inv_s).max(1e-30);
            loss_sum -= p_lbl.ln();

            let mut d_yn = vec![0.0f32; d];
            let g_scale = cos_scale * inv_norm_tokens;
            for cls in 0..n_classes {
                let p = logits[cls] * inv_s;
                let g = (p - if cls == lbl { 1.0 } else { 0.0 }) * g_scale;
                if g.abs() > 1e-12 {
                    let pr = &proto_norm[cls * d..(cls + 1) * d];
                    for j in 0..d {
                        d_yn[j] += g * pr[j];
                    }
                }
            }

            // l2norm backward: d_y = inv_norm * (d_yn - dot(d_yn, yt) * yt)
            let mut dot_gy = 0.0f32;
            for j in 0..d {
                dot_gy += d_yn[j] * yt[j];
            }
            let inv_n = c.y_inv_norm[t];
            let ct = &c.ctx[t * r..(t + 1) * r];
            let dyr = &mut d_y[t * d..(t + 1) * d];
            for j in 0..d {
                let mut g_val = inv_n * (d_yn[j] - dot_gy * yt[j]);
                if res_reg > 0.0 {
                    // Residual anchor: 0.5 * res_reg * ||delta||^2 where delta = Wo @ ctx
                    let wor = &self.wo[j * r..(j + 1) * r];
                    let mut delta = 0.0f32;
                    for m in 0..r {
                        delta += wor[m] * ct[m];
                    }
                    loss_sum += 0.5 * res_reg * delta * delta;
                    g_val += res_reg * delta * inv_norm_tokens;
                }
                dyr[j] = g_val;
            }
        }

        // Backward through Wo
        let mut d_ctx = vec![0.0f32; len * r];
        for t in 0..len {
            let dyr = &d_y[t * d..(t + 1) * d];
            let ct = &c.ctx[t * r..(t + 1) * r];
            let dct = &mut d_ctx[t * r..(t + 1) * r];
            for o in 0..d {
                let dy = dyr[o];
                let wor = &self.wo[o * r..(o + 1) * r];
                let gwor = &mut grads.wo[o * r..(o + 1) * r];
                for j in 0..r {
                    gwor[j] += dy * ct[j];
                    dct[j] += dy * wor[j];
                }
            }
        }

        // Backward through MHA + rel_bias
        let mut d_q = vec![0.0f32; len * r];
        let mut d_k = vec![0.0f32; len * r];
        let mut d_v = vec![0.0f32; len * r];
        let mut dp = vec![0.0f32; len];

        for h in 0..nh {
            let hoff = h * hd;
            let p_h = &c.p[h * len * len..(h + 1) * len * len];
            for i in 0..len {
                let dci = &d_ctx[i * r + hoff..i * r + hoff + hd];
                let pr = &p_h[i * len..(i + 1) * len];
                let mut dot_p_dp = 0.0f32;
                for j in 0..len {
                    let vj = &c.v[j * r + hoff..j * r + hoff + hd];
                    let pj = pr[j];
                    let mut d_p = 0.0f32;
                    for m in 0..hd {
                        d_p += dci[m] * vj[m];
                        d_v[j * r + hoff + m] += pj * dci[m];
                    }
                    dp[j] = d_p;
                    dot_p_dp += pj * d_p;
                }
                let qi = &c.q[i * r + hoff..i * r + hoff + hd];
                for j in 0..len {
                    let ds = pr[j] * (dp[j] - dot_p_dp);
                    grads.rel_bias[h * N_BINS + rel_bin(j, i)] += ds;
                    let dss = ds * scale;
                    let kj = &c.k[j * r + hoff..j * r + hoff + hd];
                    for m in 0..hd {
                        d_q[i * r + hoff + m] += dss * kj[m];
                        d_k[j * r + hoff + m] += dss * qi[m];
                    }
                }
            }
        }

        // Backward through Wq, Wk, Wv
        let mut d_xn = vec![0.0f32; len * d];
        for t in 0..len {
            let xnr = &c.xn[t * d..(t + 1) * d];
            let dxnr = &mut d_xn[t * d..(t + 1) * d];
            for o in 0..r {
                let dq = d_q[t * r + o];
                let dk = d_k[t * r + o];
                let dv = d_v[t * r + o];
                let wqr = &self.wq[o * d..(o + 1) * d];
                let wkr = &self.wk[o * d..(o + 1) * d];
                let wvr = &self.wv[o * d..(o + 1) * d];
                let gwqr = &mut grads.wq[o * d..(o + 1) * d];
                let gwkr = &mut grads.wk[o * d..(o + 1) * d];
                let gwvr = &mut grads.wv[o * d..(o + 1) * d];
                for j in 0..d {
                    let xv = xnr[j];
                    gwqr[j] += dq * xv;
                    gwkr[j] += dk * xv;
                    gwvr[j] += dv * xv;
                    dxnr[j] += dq * wqr[j] + dk * wkr[j] + dv * wvr[j];
                }
            }
        }

        // Backward through RMSNorm (norm_g only; input x is frozen)
        for t in 0..len {
            let xr = &x[t * d..(t + 1) * d];
            let dxnr = &d_xn[t * d..(t + 1) * d];
            let inv = c.inv_rms[t];
            for j in 0..d {
                grads.norm_g[j] += dxnr[j] * xr[j] * inv;
            }
        }

        (loss_sum, correct)
    }

    fn save_bin(&self, path: &Path) -> Result<(), String> {
        fs::write(path, self.flat_bytes()).map_err(|e| format!("save {}: {e}", path.display()))
    }
}

struct AdamWState {
    t: usize,
    m: Vec<f32>,
    v: Vec<f32>,
}

impl AdamWState {
    fn new(n: usize) -> Self {
        Self {
            t: 0,
            m: vec![0.0; n],
            v: vec![0.0; n],
        }
    }

    fn step(&mut self, adapter: &mut ContextAdapter, grads: &AdapterGrads, lr: f32, wd: f32) {
        self.t += 1;
        let b1 = 0.9f32;
        let b2 = 0.999f32;
        let eps = 1e-8f32;
        let bc1 = 1.0 - b1.powi(self.t as i32);
        let bc2 = 1.0 - b2.powi(self.t as i32);
        let step_size = lr / bc1;
        let inv_sqrt_bc2 = 1.0 / bc2.sqrt();

        // Global grad clip at 1.0
        let mut sq = 0.0f32;
        for s in [
            &grads.norm_g,
            &grads.wq,
            &grads.wk,
            &grads.wv,
            &grads.wo,
            &grads.rel_bias,
        ] {
            for &g in s {
                sq += g * g;
            }
        }
        let norm = sq.sqrt();
        let clip = if norm > 1.0 { 1.0 / norm } else { 1.0 };

        let mut idx = 0usize;
        for (p_slice, g_slice, decay) in [
            (&mut adapter.norm_g, &grads.norm_g, false),
            (&mut adapter.wq, &grads.wq, true),
            (&mut adapter.wk, &grads.wk, true),
            (&mut adapter.wv, &grads.wv, true),
            (&mut adapter.wo, &grads.wo, true),
            (&mut adapter.rel_bias, &grads.rel_bias, false),
        ] {
            for (p, &g_raw) in p_slice.iter_mut().zip(g_slice.iter()) {
                let g = g_raw * clip;
                let m = b1 * self.m[idx] + (1.0 - b1) * g;
                let v = b2 * self.v[idx] + (1.0 - b2) * g * g;
                self.m[idx] = m;
                self.v[idx] = v;
                if decay {
                    *p *= 1.0 - lr * wd;
                }
                *p -= step_size * m / (v.sqrt() * inv_sqrt_bc2 + eps);
                idx += 1;
            }
        }
    }
}

struct CachedLine {
    embs: Vec<f32>, // [len * d]
    labels: Vec<usize>,
}

struct VocabBuckets {
    hira: Vec<(char, usize)>,
    kata: Vec<(char, usize)>,
    kanji: Vec<(char, usize)>,
    ascii_upper: Vec<(char, usize)>,
    ascii_lower: Vec<(char, usize)>,
    digits: Vec<(char, usize)>,
    char_to_idx: HashMap<char, usize>,
}

impl VocabBuckets {
    fn from_pack(pack: &Q8PackFile) -> Self {
        let mut hira = Vec::new();
        let mut kata = Vec::new();
        let mut kanji = Vec::new();
        let mut ascii_upper = Vec::new();
        let mut ascii_lower = Vec::new();
        let mut digits = Vec::new();
        let mut char_to_idx = HashMap::new();
        for (idx, e) in pack.entries.iter().enumerate() {
            let Some(ch) = e.ch.chars().next() else {
                continue;
            };
            char_to_idx.entry(ch).or_insert(idx);
            if ('\u{3041}'..='\u{3096}').contains(&ch) {
                hira.push((ch, idx));
            } else if ('\u{30A1}'..='\u{30FA}').contains(&ch) {
                kata.push((ch, idx));
            } else if ('\u{4E00}'..='\u{9FFF}').contains(&ch) {
                kanji.push((ch, idx));
            } else if ch.is_ascii_uppercase() {
                ascii_upper.push((ch, idx));
            } else if ch.is_ascii_lowercase() {
                ascii_lower.push((ch, idx));
            } else if ch.is_ascii_digit() {
                digits.push((ch, idx));
            }
        }
        Self {
            hira,
            kata,
            kanji,
            ascii_upper,
            ascii_lower,
            digits,
            char_to_idx,
        }
    }

    fn idx_of(&self, ch: char) -> Option<usize> {
        self.char_to_idx.get(&ch).copied()
    }

    fn pick<R: Rng>(pool: &[(char, usize)], rng: &mut R) -> Option<(char, usize)> {
        if pool.is_empty() {
            None
        } else {
            Some(pool[rng.gen_range(0..pool.len())])
        }
    }

    fn push_ch(&self, out: &mut Vec<(char, usize)>, ch: char) {
        if let Some(id) = self.idx_of(ch) {
            out.push((ch, id));
        }
    }
}

/// Generate a synthetic, zero-leakage line tailored for script continuity & confusion resolution.
fn sample_synthetic_line<R: Rng>(vb: &VocabBuckets, fonts: &FontBank, rng: &mut R) -> Vec<(char, usize)> {
    let mut out = Vec::with_capacity(24);
    let kind: f32 = rng.gen();

    let hira_conf: &[char] = &['り', 'へ', 'べ', 'ぺ', 'し', 'い', 'っ', 'つ'];
    let kata_conf: &[char] = &['リ', 'ヘ', 'ベ', 'ペ', 'ー', 'ッ', 'ツ'];
    let end_punct: &[char] = &['！', '？', '。', '…', '，', '、'];
    let ascii_conf_num: &[char] = &['0', '1', '2', '3', '4', '5', '6', '7', '8', '9'];
    let ascii_conf_upper: &[char] = &['I', 'O', 'A', 'B', 'C', 'E', 'L', 'N', 'R', 'S', 'T'];
    let ascii_conf_lower: &[char] = &['l', 'o', 'i', 'a', 'c', 'e', 'n', 'r', 's', 't'];

    if kind < 0.45 {
        // General Japanese line: mostly unquoted (75%), balanced 「...」 vs 『...』 (50/50) when quoted!
        let wrap_quotes = rng.gen_bool(0.25);
        let use_double = rng.gen_bool(0.50);
        let (open_q, close_q) = if use_double { ('『', '』') } else { ('「', '」') };
        let body_len = rng.gen_range(6..=18);
        if wrap_quotes {
            vb.push_ch(&mut out, open_q);
        }
        let mut mode_kata = rng.gen_bool(0.25);
        for pos in 0..body_len {
            if pos > 0 && rng.gen_bool(0.18) {
                mode_kata = !mode_kata;
            }
            let r: f32 = rng.gen();
            if r < 0.04 {
                vb.push_ch(&mut out, '一');
                if let Some(p) = VocabBuckets::pick(&vb.kanji, rng) {
                    out.push(p);
                }
            } else if r < 0.28 {
                if let Some(p) = VocabBuckets::pick(&vb.kanji, rng) {
                    out.push(p);
                }
            } else if mode_kata && r < 0.88 {
                if rng.gen_bool(0.12) {
                    let ch = kata_conf[rng.gen_range(0..kata_conf.len())];
                    vb.push_ch(&mut out, ch);
                } else if let Some(p) = VocabBuckets::pick(&vb.kata, rng) {
                    out.push(p);
                }
            } else if r < 0.90 {
                if rng.gen_bool(0.12) {
                    let ch = hira_conf[rng.gen_range(0..hira_conf.len())];
                    vb.push_ch(&mut out, ch);
                } else if let Some(p) = VocabBuckets::pick(&vb.hira, rng) {
                    out.push(p);
                }
            } else if rng.gen_bool(0.35) {
                vb.push_ch(&mut out, '…');
                vb.push_ch(&mut out, '…');
            } else {
                let p = end_punct[rng.gen_range(0..end_punct.len())];
                vb.push_ch(&mut out, p);
            }
        }
        if rng.gen_bool(0.18) {
            vb.push_ch(&mut out, 'ー');
            if rng.gen_bool(0.4) {
                vb.push_ch(&mut out, 'っ');
            }
        }
        if rng.gen_bool(0.45) {
            let p = end_punct[rng.gen_range(0..end_punct.len())];
            vb.push_ch(&mut out, p);
        }
        if wrap_quotes {
            vb.push_ch(&mut out, close_q);
        }
    } else if kind < 0.62 {
        // Hiragana-dominant line (moderate 15% confusable enrichment)
        let n = rng.gen_range(6..=16);
        for _ in 0..n {
            if rng.gen_bool(0.15) {
                let ch = hira_conf[rng.gen_range(0..hira_conf.len())];
                vb.push_ch(&mut out, ch);
            } else if rng.gen_bool(0.12) {
                if let Some(p) = VocabBuckets::pick(&vb.kanji, rng) {
                    out.push(p);
                }
            } else if let Some(p) = VocabBuckets::pick(&vb.hira, rng) {
                out.push(p);
            }
        }
        if rng.gen_bool(0.35) {
            let p = end_punct[rng.gen_range(0..end_punct.len())];
            vb.push_ch(&mut out, p);
        }
    } else if kind < 0.78 {
        // Katakana-dominant line (moderate 15% confusable enrichment)
        let n = rng.gen_range(5..=14);
        for _ in 0..n {
            if rng.gen_bool(0.15) {
                let ch = kata_conf[rng.gen_range(0..kata_conf.len())];
                vb.push_ch(&mut out, ch);
            } else if rng.gen_bool(0.10) {
                if let Some(p) = VocabBuckets::pick(&vb.kanji, rng) {
                    out.push(p);
                }
            } else if let Some(p) = VocabBuckets::pick(&vb.kata, rng) {
                out.push(p);
            }
        }
        if rng.gen_bool(0.35) {
            let p = end_punct[rng.gen_range(0..end_punct.len())];
            vb.push_ch(&mut out, p);
        }
    } else if kind < 0.91 {
        // Pure ASCII / numeric runs (teaches I/l/1 and 0/O context!)
        let sub: f32 = rng.gen();
        if sub < 0.40 {
            // Numeric run biased toward 0 and 1
            let n = rng.gen_range(3..=10);
            for _ in 0..n {
                if rng.gen_bool(0.45) {
                    vb.push_ch(&mut out, if rng.gen_bool(0.5) { '0' } else { '1' });
                } else if rng.gen_bool(0.5) {
                    let ch = ascii_conf_num[rng.gen_range(0..ascii_conf_num.len())];
                    vb.push_ch(&mut out, ch);
                } else if let Some(p) = VocabBuckets::pick(&vb.digits, rng) {
                    out.push(p);
                }
            }
        } else if sub < 0.70 {
            // Title-case or lowercase alphabetic word (I/O at start, l/o inside)
            let n = rng.gen_range(3..=10);
            let title_case = rng.gen_bool(0.5);
            for pos in 0..n {
                if pos == 0 && title_case {
                    let ch = if rng.gen_bool(0.45) {
                        if rng.gen_bool(0.5) { 'I' } else { 'O' }
                    } else {
                        ascii_conf_upper[rng.gen_range(0..ascii_conf_upper.len())]
                    };
                    vb.push_ch(&mut out, ch);
                } else if rng.gen_bool(0.35) {
                    vb.push_ch(&mut out, if rng.gen_bool(0.5) { 'l' } else { 'o' });
                } else if rng.gen_bool(0.45) {
                    let ch = ascii_conf_lower[rng.gen_range(0..ascii_conf_lower.len())];
                    vb.push_ch(&mut out, ch);
                } else if let Some(p) = VocabBuckets::pick(&vb.ascii_lower, rng) {
                    out.push(p);
                }
            }
        } else {
            // ALL-CAPS acronym/word (I/O/L inside uppercase context)
            let n = rng.gen_range(2..=8);
            for _ in 0..n {
                if rng.gen_bool(0.45) {
                    vb.push_ch(&mut out, if rng.gen_bool(0.5) { 'I' } else { 'O' });
                } else if rng.gen_bool(0.45) {
                    let ch = ascii_conf_upper[rng.gen_range(0..ascii_conf_upper.len())];
                    vb.push_ch(&mut out, ch);
                } else if let Some(p) = VocabBuckets::pick(&vb.ascii_upper, rng) {
                    out.push(p);
                }
            }
        }
    } else {
        // Japanese line with embedded multi-char ASCII or numeric token
        let left = rng.gen_range(2..=5);
        for _ in 0..left {
            if rng.gen_bool(0.4) {
                if let Some(p) = VocabBuckets::pick(&vb.kanji, rng) {
                    out.push(p);
                }
            } else if let Some(p) = VocabBuckets::pick(&vb.hira, rng) {
                out.push(p);
            }
        }
        let mid = rng.gen_range(2..=5);
        let is_num = rng.gen_bool(0.5);
        for _ in 0..mid {
            if is_num {
                let ch = ascii_conf_num[rng.gen_range(0..ascii_conf_num.len())];
                vb.push_ch(&mut out, ch);
            } else if let Some(p) = VocabBuckets::pick(&vb.ascii_upper, rng) {
                out.push(p);
            }
        }
        let right = rng.gen_range(2..=5);
        for _ in 0..right {
            if let Some(p) = VocabBuckets::pick(&vb.hira, rng) {
                out.push(p);
            }
        }
        if rng.gen_bool(0.5) {
            vb.push_ch(&mut out, '！');
        }
    }

    // Also include a small check that fonts cover glyphs (skip missing).
    out.retain(|&(ch, _)| fonts.has_glyph(ch));
    out
}

fn generate_cached_lines(
    rec: &mut StandaloneRecogniser,
    vb: &VocabBuckets,
    fonts: &FontBank,
    bgs: &BackgroundBank,
    aug_cfg: &AugmentConfig,
    n_lines: usize,
    seed: u64,
) -> Vec<CachedLine> {
    let mut rng = SmallRng::seed_from_u64(seed);
    let mut out = Vec::with_capacity(n_lines);
    let d = rec.config().embed_dim;

    for _ in 0..n_lines {
        let line = sample_synthetic_line(vb, fonts, &mut rng);
        if line.len() < 2 {
            continue;
        }
        let profile = aug_cfg.profile_probs.sample(&mut rng);
        let font_idx = rng.gen_range(0..fonts.len());
        let font = fonts.get(font_idx);
        let mut cells: Vec<[u8; 1024]> = Vec::with_capacity(line.len());
        let mut labels: Vec<usize> = Vec::with_capacity(line.len());

        for &(ch, lbl) in &line {
            let use_font = if fonts.has_glyph(ch) {
                let (px, _) = render_glyph_u8_with_profile(
                    ch,
                    font,
                    aug_cfg,
                    bgs.as_slice(),
                    false,
                    profile,
                    &mut rng,
                );
                if px.len() == 1024 {
                    let mut arr = [0u8; 1024];
                    arr.copy_from_slice(&px);
                    Some(arr)
                } else {
                    None
                }
            } else {
                None
            };
            if let Some(arr) = use_font {
                cells.push(arr);
                labels.push(lbl);
            }
        }
        if cells.len() < 2 {
            continue;
        }
        let embs_v = rec.encode_batch(&cells);
        let mut embs = Vec::with_capacity(cells.len() * d);
        for e in embs_v {
            embs.extend_from_slice(&e);
        }
        out.push(CachedLine { embs, labels });
    }
    out
}

#[derive(Default)]
struct EvalStats {
    total: usize,
    top1: usize,
    top5: usize,
    per_cat: BTreeMap<String, (usize, usize)>,
    focus_counts: BTreeMap<String, usize>,
}

impl EvalStats {
    fn pct(h: usize, t: usize) -> f64 {
        if t > 0 { 100.0 * h as f64 / t as f64 } else { 0.0 }
    }
}

fn focus_group(gt: char, pred: char) -> Option<&'static str> {
    match (gt, pred) {
        ('I' | 'l' | '1', 'I' | 'l' | '1') if gt != pred => Some("I/l/1"),
        ('0' | 'O', '0' | 'O') if gt != pred => Some("0/O"),
        ('ー' | '一' | '－' | '-' | '─', 'ー' | '一' | '－' | '-' | '─') if gt != pred => {
            Some("ー/一/－")
        }
        ('っ' | 'つ', 'っ' | 'つ') if gt != pred => Some("っ/つ"),
        ('へ' | 'ヘ', 'へ' | 'ヘ') if gt != pred => Some("へ/ヘ"),
        ('べ' | 'ベ', 'べ' | 'ベ') if gt != pred => Some("べ/ベ"),
        ('ぺ' | 'ペ', 'ぺ' | 'ペ') if gt != pred => Some("ぺ/ペ"),
        ('「' | '」' | '『' | '』', '「' | '」' | '『' | '』') if gt != pred => Some("「/」/『/』"),
        ('り' | 'リ', 'り' | 'リ') if gt != pred => Some("り/リ"),
        ('い' | 'ぃ', 'い' | 'ぃ') if gt != pred => Some("い/ぃ"),
        ('！' | '／', '！' | '／') if gt != pred => Some("！/／"),
        ('，' | '・', '，' | '・') if gt != pred => Some("，/・"),
        ('…' | '・', '…' | '・') if gt != pred => Some("…/・"),
        _ => None,
    }
}

fn eval_predictions(
    items: &[&BenchItem],
    preds_per_item: &[Vec<Vec<Prediction>>],
    apply_heur: bool,
) -> EvalStats {
    let mut st = EvalStats::default();
    for (item, raw_preds) in items.iter().zip(preds_per_item.iter()) {
        let mut bp = raw_preds.clone();
        if apply_heur {
            apply_jp_heuristics(&mut bp);
        }
        let gt_chars: Vec<char> = item.text.chars().collect();
        let entry = st.per_cat.entry(item.category.clone()).or_insert((0, 0));
        for (idx, preds) in bp.iter().enumerate() {
            let gt_c = gt_chars[idx];
            let gt = gt_c.to_string();
            let pred_s = preds.first().map(|p| p.ch.as_str()).unwrap_or("");
            let pred_c = pred_s.chars().next().unwrap_or('\0');
            st.total += 1;
            entry.1 += 1;
            if pred_s == gt.as_str() {
                st.top1 += 1;
                entry.0 += 1;
            } else if let Some(grp) = focus_group(gt_c, pred_c) {
                *st.focus_counts.entry(grp.to_string()).or_insert(0) += 1;
            }
            if preds.iter().any(|p| p.ch == gt) {
                st.top5 += 1;
            }
        }
    }
    st
}

fn eval_suite(
    label: &str,
    rec: &mut StandaloneRecogniser,
    adapter: &ContextAdapter,
    manifest_path: &Path,
    sample_n: usize,
    seed: u64,
) -> Result<(), String> {
    let raw = fs::read_to_string(manifest_path)
        .map_err(|e| format!("Failed to read {}: {e}", manifest_path.display()))?;
    let all_items: Vec<BenchItem> = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
    let base_dir = manifest_path.parent().unwrap_or_else(|| Path::new("."));
    let selected = select_sample_indices(all_items.len(), sample_n, seed);
    let items: Vec<&BenchItem> = selected.iter().map(|&idx| &all_items[idx]).collect();
    let d = rec.config().embed_dim;

    let mut raw_preds_all: Vec<Vec<Vec<Prediction>>> = Vec::with_capacity(items.len());
    let mut adp_preds_all: Vec<Vec<Vec<Prediction>>> = Vec::with_capacity(items.len());

    for item in &items {
        let img_path = base_dir.join(&item.image_path);
        let img = image::open(&img_path)
            .map_err(|e| format!("Failed to open {}: {e}", img_path.display()))?
            .to_luma8();
        let cells = crop_line_chars_to_32x32_u8(&img, &item.char_boxes, &item.orientation);
        let gt_chars: Vec<char> = item.text.chars().collect();
        let n = gt_chars.len().min(cells.len());
        let embs_v = rec.encode_batch(&cells[..n]);
        let mut flat = Vec::with_capacity(n * d);
        for e in &embs_v {
            flat.extend_from_slice(e);
        }
        let adapted = adapter.forward(&flat, n);

        let mut rp = Vec::with_capacity(n);
        let mut ap = Vec::with_capacity(n);
        for t in 0..n {
            rp.push(rec.predict_topk_from_embedding(&flat[t * d..(t + 1) * d], 5));
            ap.push(rec.predict_topk_from_embedding(&adapted[t * d..(t + 1) * d], 5));
        }
        raw_preds_all.push(rp);
        adp_preds_all.push(ap);
    }

    let s_raw = eval_predictions(&items, &raw_preds_all, false);
    let s_heur = eval_predictions(&items, &raw_preds_all, true);
    let s_adp = eval_predictions(&items, &adp_preds_all, false);
    let s_both = eval_predictions(&items, &adp_preds_all, true);

    println!("\n=== {label} ({} imgs, {} chars) ===", items.len(), s_raw.total);
    println!(
        "  {:<14} top1={:>6.2}% ({}/{}) | top5={:>6.2}% | delta_vs_raw={:>+6.2}% | delta_vs_heur={:>+6.2}%",
        "raw",
        EvalStats::pct(s_raw.top1, s_raw.total),
        s_raw.top1,
        s_raw.total,
        EvalStats::pct(s_raw.top5, s_raw.total),
        0.0,
        EvalStats::pct(s_raw.top1, s_raw.total) - EvalStats::pct(s_heur.top1, s_heur.total),
    );
    println!(
        "  {:<14} top1={:>6.2}% ({}/{}) | top5={:>6.2}% | delta_vs_raw={:>+6.2}% | delta_vs_heur={:>+6.2}%",
        "heuristics",
        EvalStats::pct(s_heur.top1, s_heur.total),
        s_heur.top1,
        s_heur.total,
        EvalStats::pct(s_heur.top5, s_heur.total),
        EvalStats::pct(s_heur.top1, s_heur.total) - EvalStats::pct(s_raw.top1, s_raw.total),
        0.0,
    );
    println!(
        "  {:<14} top1={:>6.2}% ({}/{}) | top5={:>6.2}% | delta_vs_raw={:>+6.2}% | delta_vs_heur={:>+6.2}%",
        "adapter_65k",
        EvalStats::pct(s_adp.top1, s_adp.total),
        s_adp.top1,
        s_adp.total,
        EvalStats::pct(s_adp.top5, s_adp.total),
        EvalStats::pct(s_adp.top1, s_adp.total) - EvalStats::pct(s_raw.top1, s_raw.total),
        EvalStats::pct(s_adp.top1, s_adp.total) - EvalStats::pct(s_heur.top1, s_heur.total),
    );
    println!(
        "  {:<14} top1={:>6.2}% ({}/{}) | top5={:>6.2}% | delta_vs_raw={:>+6.2}% | delta_vs_heur={:>+6.2}%",
        "adapter+heur",
        EvalStats::pct(s_both.top1, s_both.total),
        s_both.top1,
        s_both.total,
        EvalStats::pct(s_both.top5, s_both.total),
        EvalStats::pct(s_both.top1, s_both.total) - EvalStats::pct(s_raw.top1, s_raw.total),
        EvalStats::pct(s_both.top1, s_both.total) - EvalStats::pct(s_heur.top1, s_heur.total),
    );

    let keys: [&str; 11] = [
        "I/l/1",
        "0/O",
        "ー/一/－",
        "っ/つ",
        "へ/ヘ",
        "「/」/『/』",
        "り/リ",
        "い/ぃ",
        "！/／",
        "，/・",
        "…/・",
    ];
    println!("  Target confusion errors (raw | heur | adp | adp+heur):");
    for k in keys {
        let r = s_raw.focus_counts.get(k).copied().unwrap_or(0);
        let h = s_heur.focus_counts.get(k).copied().unwrap_or(0);
        let a = s_adp.focus_counts.get(k).copied().unwrap_or(0);
        let b = s_both.focus_counts.get(k).copied().unwrap_or(0);
        if r + h + a + b > 0 {
            println!("    {:<12} {:>3} | {:>3} | {:>3} | {:>3}", k, r, h, a, b);
        }
    }
    Ok(())
}

pub fn cmd_context_ab(args: &[String]) -> Result<(), String> {
    let mut locr_path: Option<PathBuf> = None;
    let mut q8pack_path: Option<PathBuf> = None;
    let mut fonts_dir = PathBuf::from("data/fonts");
    let mut bgs_dir: Option<PathBuf> = None;
    let mut train_lines = 4000usize;
    let mut epochs = 6usize;
    let mut batch_lines = 64usize;
    let mut lr = 2e-3f32;
    let mut res_reg = 0.15f32;
    let mut save_path: Option<PathBuf> = None;
    let mut sample_n = 300usize;
    let mut seed = fresh_random_seed();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--locr" => locr_path = Some(PathBuf::from(next_arg(args, &mut i, "--locr")?)),
            "--q8pack" => q8pack_path = Some(PathBuf::from(next_arg(args, &mut i, "--q8pack")?)),
            "--fonts" => fonts_dir = PathBuf::from(next_arg(args, &mut i, "--fonts")?),
            "--bgs" => bgs_dir = Some(PathBuf::from(next_arg(args, &mut i, "--bgs")?)),
            "--train-lines" => {
                train_lines = next_arg(args, &mut i, "--train-lines")?
                    .parse()
                    .map_err(|_| "Invalid --train-lines")?
            }
            "--epochs" => {
                epochs = next_arg(args, &mut i, "--epochs")?
                    .parse()
                    .map_err(|_| "Invalid --epochs")?
            }
            "--batch-lines" => {
                batch_lines = next_arg(args, &mut i, "--batch-lines")?
                    .parse()
                    .map_err(|_| "Invalid --batch-lines")?
            }
            "--lr" => {
                lr = next_arg(args, &mut i, "--lr")?
                    .parse()
                    .map_err(|_| "Invalid --lr")?
            }
            "--res-reg" => {
                res_reg = next_arg(args, &mut i, "--res-reg")?
                    .parse()
                    .map_err(|_| "Invalid --res-reg")?
            }
            "--save" => save_path = Some(PathBuf::from(next_arg(args, &mut i, "--save")?)),
            "--sample" => {
                sample_n = next_arg(args, &mut i, "--sample")?
                    .parse()
                    .map_err(|_| "Invalid --sample")?
            }
            "--seed" => {
                seed = next_arg(args, &mut i, "--seed")?
                    .parse()
                    .map_err(|_| "Invalid --seed")?
            }
            other => return Err(format!("Unknown context-ab flag: {other}")),
        }
        i += 1;
    }

    let locr_path = locr_path.ok_or("Missing --locr <PATH>")?;
    let q8pack_path = q8pack_path.ok_or("Missing --q8pack <PATH>")?;

    let t0 = Instant::now();
    let locr = LocrFile::load(&locr_path).map_err(|e| e.to_string())?;
    let pack = Q8PackFile::load(&q8pack_path).map_err(|e| e.to_string())?;
    let t_model = TrainableModel::from_locr_and_packs(&locr, &[pack.clone()])?;
    let d = t_model.config.embed_dim;
    let nc = t_model.n_classes;
    let cos_scale = t_model.config.cos_scale;
    if d != D {
        return Err(format!("ContextAdapter prototype expects embed_dim={D}, got {d}"));
    }

    // Pre-normalize prototypes once
    let mut proto_norm = t_model.prototypes;
    for c in 0..nc {
        let row = &mut proto_norm[c * d..(c + 1) * d];
        let mut ss = 0.0f32;
        for &v in row.iter() {
            ss += v * v;
        }
        let inv = 1.0 / (ss + 1e-12).sqrt();
        for v in row.iter_mut() {
            *v *= inv;
        }
    }

    let mut rec = StandaloneRecogniser::load(&locr_path, &[&q8pack_path])
        .map_err(|e| format!("Failed to load recogniser: {e}"))?;
    let vb = VocabBuckets::from_pack(&pack);
    let fonts = FontBank::from_dir(&fonts_dir)
        .map_err(|e| format!("Failed to load fonts from {}: {e}", fonts_dir.display()))?;
    let bgs = match bgs_dir {
        Some(dir) => BackgroundBank::from_dir(&dir, BackgroundBank::DEFAULT_MAX_BACKGROUNDS),
        None => BackgroundBank::from_dir(Path::new("__nonexistent_bg_dir__"), 0),
    };
    let aug_cfg = AugmentConfig::vn_heavy();

    let mut adapter = ContextAdapter::new(D, R, NH, seed);
    println!(
        "ContextAdapter: D={D} r={R} nh={NH} bins={N_BINS} | params={} ({:.2} KB FP32) | vocab={nc} | res_reg={res_reg:.3}",
        adapter.param_count(),
        adapter.fp32_bytes() as f64 / 1024.0
    );

    println!(
        "Generating & encoding {train_lines} synthetic zero-leakage lines ({} fonts, {} bgs)...",
        fonts.len(),
        bgs.len()
    );
    let lines = generate_cached_lines(&mut rec, &vb, &fonts, &bgs, &aug_cfg, train_lines, seed);
    let total_chars: usize = lines.iter().map(|l| l.labels.len()).sum();
    println!(
        "Cached {} lines ({total_chars} chars) in {:.1}s",
        lines.len(),
        t0.elapsed().as_secs_f64()
    );

    // Train adapter with AdamW + cosine decay
    let mut opt = AdamWState::new(adapter.param_count());
    let mut order: Vec<usize> = (0..lines.len()).collect();
    let mut rng = SmallRng::seed_from_u64(seed ^ 0xA5A5_5A5A_1234_5678);
    let steps_per_epoch = (lines.len() + batch_lines - 1) / batch_lines;
    let total_steps = epochs * steps_per_epoch;
    let mut step = 0usize;

    for ep in 0..epochs {
        for i in (1..order.len()).rev() {
            let j = rng.gen_range(0..=i);
            order.swap(i, j);
        }
        let mut ep_loss = 0.0f32;
        let mut ep_hits = 0usize;
        let mut ep_toks = 0usize;

        for chunk in order.chunks(batch_lines) {
            let prog = step as f32 / total_steps.max(1) as f32;
            let cur_lr = lr * 0.05 + 0.95 * lr * 0.5 * (1.0 + (std::f32::consts::PI * prog).cos());
            let batch_toks: usize = chunk.iter().map(|&idx| lines[idx].labels.len()).sum();
            let inv_toks = 1.0 / batch_toks.max(1) as f32;

            let (g_sum, l_sum, c_sum) = chunk
                .par_iter()
                .fold(
                    || (AdapterGrads::zeros(D, R, NH), 0.0f32, 0usize, AdapterCache::new()),
                    |(mut gs, mut ls, mut cs, mut cache), &idx| {
                        let line = &lines[idx];
                        let (l, c) = adapter.fwd_bwd_line(
                            &line.embs,
                            &line.labels,
                            &proto_norm,
                            nc,
                            cos_scale,
                            inv_toks,
                            res_reg,
                            &mut cache,
                            &mut gs,
                        );
                        ls += l;
                        cs += c;
                        (gs, ls, cs, cache)
                    },
                )
                .map(|(g, l, c, _)| (g, l, c))
                .reduce(
                    || (AdapterGrads::zeros(D, R, NH), 0.0f32, 0usize),
                    |(mut g1, l1, c1), (g2, l2, c2)| {
                        g1.add_assign(&g2);
                        (g1, l1 + l2, c1 + c2)
                    },
                );

            opt.step(&mut adapter, &g_sum, cur_lr, 1e-2);
            ep_loss += l_sum;
            ep_hits += c_sum;
            ep_toks += batch_toks;
            step += 1;
        }
        println!(
            "  epoch {}/{epochs} | loss={:.4} | train_acc={:.2}%",
            ep + 1,
            ep_loss / ep_toks.max(1) as f32,
            100.0 * ep_hits as f64 / ep_toks.max(1) as f64
        );
    }

    if let Some(ref p) = save_path {
        adapter.save_bin(p)?;
        println!("Saved adapter -> {} ({:.2} KB)", p.display(), adapter.fp32_bytes() as f64 / 1024.0);
    }

    // Evaluate A/B on vn_benchmark_v2 (832) and 3 paired draws of mixed_benchmark_pool (300)
    eval_suite(
        "vn_benchmark_v2",
        &mut rec,
        &adapter,
        Path::new("runs/vn_benchmark_v2/manifest.json"),
        0,
        42,
    )?;
    for s in [101u64, 202, 303] {
        eval_suite(
            &format!("mixed_benchmark_pool (seed={s})"),
            &mut rec,
            &adapter,
            Path::new("runs/mixed_benchmark_pool/manifest.json"),
            sample_n,
            s,
        )?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn context_adapter_finite_diff_grad_check() {
        let d = 16;
        let r = 8;
        let nh = 2;
        let nc = 6;
        let len = 4;
        let cos_scale = 8.0;

        let mut adp = ContextAdapter::new(d, r, nh, 123);
        // Non-zero wo so all upstream grads are active
        let mut rng = SmallRng::seed_from_u64(456);
        for v in &mut adp.wo {
            *v = rng.gen_range(-0.1..=0.1);
        }
        for v in &mut adp.rel_bias {
            *v = rng.gen_range(-0.1..=0.1);
        }
        let x: Vec<f32> = (0..len * d).map(|_| rng.gen_range(-0.5..=0.5)).collect();
        let mut proto: Vec<f32> = (0..nc * d).map(|_| rng.gen_range(-0.5..=0.5)).collect();
        for c in 0..nc {
            let row = &mut proto[c * d..(c + 1) * d];
            let inv = 1.0 / row.iter().map(|v| v * v).sum::<f32>().sqrt();
            for v in row {
                *v *= inv;
            }
        }
        let labels = vec![0usize, 2, 5, 1];
        let inv_toks = 1.0 / len as f32;

        let mut cache = AdapterCache::new();
        let mut grads = AdapterGrads::zeros(d, r, nh);
        let res_reg = 0.2f32;
        let _ = adp.fwd_bwd_line(&x, &labels, &proto, nc, cos_scale, inv_toks, res_reg, &mut cache, &mut grads);

        let loss_only = |a: &ContextAdapter| -> f32 {
            let mut c = AdapterCache::new();
            let mut g = AdapterGrads::zeros(d, r, nh);
            a.fwd_bwd_line(&x, &labels, &proto, nc, cos_scale, inv_toks, res_reg, &mut c, &mut g).0 * inv_toks
        };

        let eps = 1e-3f32;
        let mut max_diff = 0.0f32;
        let checks: Vec<(usize, usize)> = vec![
            (0, 0), (0, 5), (1, 0), (1, 17), (2, 3), (2, 29),
            (3, 7), (3, 41), (4, 2), (4, 19), (5, 1), (5, 9),
        ];
        for (group, idx) in checks {
            let mut a_p = adp.clone();
            let mut a_m = adp.clone();
            let ana = match group {
                0 => { a_p.norm_g[idx] += eps; a_m.norm_g[idx] -= eps; grads.norm_g[idx] }
                1 => { a_p.wq[idx] += eps; a_m.wq[idx] -= eps; grads.wq[idx] }
                2 => { a_p.wk[idx] += eps; a_m.wk[idx] -= eps; grads.wk[idx] }
                3 => { a_p.wv[idx] += eps; a_m.wv[idx] -= eps; grads.wv[idx] }
                4 => { a_p.wo[idx] += eps; a_m.wo[idx] -= eps; grads.wo[idx] }
                _ => { a_p.rel_bias[idx] += eps; a_m.rel_bias[idx] -= eps; grads.rel_bias[idx] }
            };
            let num = (loss_only(&a_p) - loss_only(&a_m)) / (2.0 * eps);
            let diff = (ana - num).abs();
            if diff > max_diff {
                max_diff = diff;
            }
        }
        assert!(max_diff < 2e-3, "ContextAdapter grad mismatch: max_diff={max_diff}");
    }
}
