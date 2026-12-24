use crate::config::CtcConfig;
use crate::ctc::{ctc_greedy_decode, ctc_loss_and_grad_single};
use crate::ops::{
    avgpool2x1_nhwc_bwd, avgpool2x1_nhwc_fwd, conv3x3_bwd, conv3x3_fwd, dot_f32, dwconv3x3_bwd,
    dwconv3x3_fwd, l2_norm_bwd, l2_norm_fwd, matmul_nn, matmul_nn_add, matmul_nn_cached,
    matmul_nt, matmul_nt_cached, matmul_tn_add, nchw_to_nhwc, nhwc_to_nchw, rmsnorm_bwd,
    rmsnorm_fwd, silu, silu_grad,
};
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use std::time::Instant;

fn kaiming_init(rng: &mut SmallRng, len: usize, fan_in: usize) -> Vec<f32> {
    let bound = (6.0f64 / fan_in.max(1) as f64).sqrt() as f32;
    (0..len).map(|_| rng.gen_range(-bound..bound)).collect()
}

fn normal_init(rng: &mut SmallRng, len: usize, std: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(len);
    while out.len() < len {
        let u1: f32 = rng.gen_range(1e-6f32..1.0);
        let u2: f32 = rng.gen_range(0.0f32..1.0);
        let r = (-2.0 * u1.ln()).sqrt() * std;
        let th = std::f32::consts::TAU * u2;
        out.push(r * th.cos());
        if out.len() < len {
            out.push(r * th.sin());
        }
    }
    out
}

#[derive(Debug, Clone)]
pub struct TransformerLayer {
    pub norm1: Vec<f32>,
    pub wq: Vec<f32>,
    pub wk: Vec<f32>,
    pub wv: Vec<f32>,
    pub wo: Vec<f32>,
    pub rel_bias: Vec<f32>, // [n_heads, 2 * max_rel_pos + 1]
    pub norm2: Vec<f32>,
    pub w_gate: Vec<f32>,
    pub w_up: Vec<f32>,
    pub w_down: Vec<f32>,
}

impl TransformerLayer {
    pub fn new(cfg: &CtcConfig, rng: &mut SmallRng) -> Self {
        let h = cfg.hidden;
        let ffn = cfg.ffn;
        let attn_std = (1.0 / h as f32).sqrt() * 0.5;
        let proj_std = attn_std / (2.0 * cfg.n_layers as f32).sqrt();
        Self {
            norm1: vec![1.0; h],
            wq: normal_init(rng, h * h, attn_std),
            wk: normal_init(rng, h * h, attn_std),
            wv: normal_init(rng, h * h, attn_std),
            wo: normal_init(rng, h * h, proj_std),
            rel_bias: vec![0.0; cfg.n_heads * cfg.rel_bias_len()],
            norm2: vec![1.0; h],
            w_gate: normal_init(rng, ffn * h, attn_std),
            w_up: normal_init(rng, ffn * h, attn_std),
            w_down: normal_init(rng, h * ffn, proj_std),
        }
    }

    pub fn zero_like(&self) -> Self {
        Self {
            norm1: vec![0.0; self.norm1.len()],
            wq: vec![0.0; self.wq.len()],
            wk: vec![0.0; self.wk.len()],
            wv: vec![0.0; self.wv.len()],
            wo: vec![0.0; self.wo.len()],
            rel_bias: vec![0.0; self.rel_bias.len()],
            norm2: vec![0.0; self.norm2.len()],
            w_gate: vec![0.0; self.w_gate.len()],
            w_up: vec![0.0; self.w_up.len()],
            w_down: vec![0.0; self.w_down.len()],
        }
    }
}

/// Complete trainable V6 CTC line recogniser (encoder + learned blank vector/bias).
/// Prototypes `[V, D]` are held externally (loaded from `.q8pack`) and kept frozen.
#[derive(Debug, Clone)]
pub struct CtcModel {
    pub cfg: CtcConfig,
    // Conv-Stem
    pub conv0_w: Vec<f32>,
    pub conv0_b: Vec<f32>,
    pub norm0: Vec<f32>,

    pub dw1_w: Vec<f32>,
    pub dw1_b: Vec<f32>,
    pub pw1_w: Vec<f32>,
    pub pw1_b: Vec<f32>,
    pub norm1: Vec<f32>,

    pub dw2_w: Vec<f32>,
    pub dw2_b: Vec<f32>,
    pub pw2_w: Vec<f32>,
    pub pw2_b: Vec<f32>,
    pub norm2: Vec<f32>,

    pub dw3_w: Vec<f32>,
    pub dw3_b: Vec<f32>,
    pub pw3_w: Vec<f32>,
    pub pw3_b: Vec<f32>,
    pub norm3: Vec<f32>,

    pub dw4_w: Vec<f32>,
    pub dw4_b: Vec<f32>,
    pub pw4_w: Vec<f32>,
    pub pw4_b: Vec<f32>,
    pub norm4: Vec<f32>,

    // Transformer encoder
    pub layers: Vec<TransformerLayer>,

    // Output projection
    pub norm_f: Vec<f32>,
    pub proj_w: Vec<f32>, // [embed_dim, hidden]

    // CTC blank class parameters
    pub blank_vec: Vec<f32>, // [embed_dim]
    pub blank_bias: f32,
}

/// One parameter group reference for AdamW (flags whether weight decay applies).
pub struct ParamRef<'a> {
    pub name: &'static str,
    pub data: &'a mut [f32],
    pub decay: bool,
}

pub struct GradRef<'a> {
    pub data: &'a mut [f32],
}

impl CtcModel {
    pub fn new(cfg: CtcConfig, seed: u64) -> Self {
        cfg.validate().expect("invalid CtcConfig");
        let mut rng = SmallRng::seed_from_u64(seed);
        let c0 = cfg.stem_c0;
        let c1 = cfg.stem_c1;
        let c2 = cfg.stem_c2;
        let h = cfg.hidden;
        let d = cfg.embed_dim;

        let layers = (0..cfg.n_layers)
            .map(|_| TransformerLayer::new(&cfg, &mut rng))
            .collect();

        let mut blank_vec = normal_init(&mut rng, d, 1.0 / (d as f32).sqrt());
        let bnorm = blank_vec.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
        for v in &mut blank_vec {
            *v /= bnorm;
        }

        let (dw4_w, dw4_b, pw4_w, pw4_b, norm4) = if cfg.stem_res_block {
            (
                kaiming_init(&mut rng, h * 9, 9),
                vec![0.0; h],
                kaiming_init(&mut rng, h * h, h),
                vec![0.0; h],
                vec![1.0; h],
            )
        } else {
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new())
        };

        Self {
            cfg,
            conv0_w: kaiming_init(&mut rng, c0 * 9, 9),
            conv0_b: vec![0.0; c0],
            norm0: vec![1.0; c0],

            dw1_w: kaiming_init(&mut rng, c0 * 9, 9),
            dw1_b: vec![0.0; c0],
            pw1_w: kaiming_init(&mut rng, c1 * c0, c0),
            pw1_b: vec![0.0; c1],
            norm1: vec![1.0; c1],

            dw2_w: kaiming_init(&mut rng, c1 * 9, 9),
            dw2_b: vec![0.0; c1],
            pw2_w: kaiming_init(&mut rng, c2 * c1, c1),
            pw2_b: vec![0.0; c2],
            norm2: vec![1.0; c2],

            dw3_w: kaiming_init(&mut rng, c2 * 9, 9),
            dw3_b: vec![0.0; c2],
            pw3_w: kaiming_init(&mut rng, h * c2, c2),
            pw3_b: vec![0.0; h],
            norm3: vec![1.0; h],

            dw4_w,
            dw4_b,
            pw4_w,
            pw4_b,
            norm4,

            layers,
            norm_f: vec![1.0; h],
            proj_w: normal_init(&mut rng, d * h, (1.0 / h as f32).sqrt()),
            blank_vec,
            blank_bias: 0.0,
        }
    }

    pub fn zero_grads(&self) -> Self {
        Self {
            cfg: self.cfg.clone(),
            conv0_w: vec![0.0; self.conv0_w.len()],
            conv0_b: vec![0.0; self.conv0_b.len()],
            norm0: vec![0.0; self.norm0.len()],
            dw1_w: vec![0.0; self.dw1_w.len()],
            dw1_b: vec![0.0; self.dw1_b.len()],
            pw1_w: vec![0.0; self.pw1_w.len()],
            pw1_b: vec![0.0; self.pw1_b.len()],
            norm1: vec![0.0; self.norm1.len()],
            dw2_w: vec![0.0; self.dw2_w.len()],
            dw2_b: vec![0.0; self.dw2_b.len()],
            pw2_w: vec![0.0; self.pw2_w.len()],
            pw2_b: vec![0.0; self.pw2_b.len()],
            norm2: vec![0.0; self.norm2.len()],
            dw3_w: vec![0.0; self.dw3_w.len()],
            dw3_b: vec![0.0; self.dw3_b.len()],
            pw3_w: vec![0.0; self.pw3_w.len()],
            pw3_b: vec![0.0; self.pw3_b.len()],
            norm3: vec![0.0; self.norm3.len()],
            dw4_w: vec![0.0; self.dw4_w.len()],
            dw4_b: vec![0.0; self.dw4_b.len()],
            pw4_w: vec![0.0; self.pw4_w.len()],
            pw4_b: vec![0.0; self.pw4_b.len()],
            norm4: vec![0.0; self.norm4.len()],
            layers: self.layers.iter().map(|l| l.zero_like()).collect(),
            norm_f: vec![0.0; self.norm_f.len()],
            proj_w: vec![0.0; self.proj_w.len()],
            blank_vec: vec![0.0; self.blank_vec.len()],
            blank_bias: 0.0,
        }
    }

    pub fn zero_all(&mut self) {
        self.conv0_w.fill(0.0);
        self.conv0_b.fill(0.0);
        self.norm0.fill(0.0);
        self.dw1_w.fill(0.0);
        self.dw1_b.fill(0.0);
        self.pw1_w.fill(0.0);
        self.pw1_b.fill(0.0);
        self.norm1.fill(0.0);
        self.dw2_w.fill(0.0);
        self.dw2_b.fill(0.0);
        self.pw2_w.fill(0.0);
        self.pw2_b.fill(0.0);
        self.norm2.fill(0.0);
        self.dw3_w.fill(0.0);
        self.dw3_b.fill(0.0);
        self.pw3_w.fill(0.0);
        self.pw3_b.fill(0.0);
        self.norm3.fill(0.0);
        self.dw4_w.fill(0.0);
        self.dw4_b.fill(0.0);
        self.pw4_w.fill(0.0);
        self.pw4_b.fill(0.0);
        self.norm4.fill(0.0);
        for l in &mut self.layers {
            l.norm1.fill(0.0);
            l.wq.fill(0.0);
            l.wk.fill(0.0);
            l.wv.fill(0.0);
            l.wo.fill(0.0);
            l.rel_bias.fill(0.0);
            l.norm2.fill(0.0);
            l.w_gate.fill(0.0);
            l.w_up.fill(0.0);
            l.w_down.fill(0.0);
        }
        self.norm_f.fill(0.0);
        self.proj_w.fill(0.0);
        self.blank_vec.fill(0.0);
        self.blank_bias = 0.0;
    }

    pub fn encoder_param_count(&self) -> usize {
        let mut n = self.conv0_w.len()
            + self.conv0_b.len()
            + self.norm0.len()
            + self.dw1_w.len()
            + self.dw1_b.len()
            + self.pw1_w.len()
            + self.pw1_b.len()
            + self.norm1.len()
            + self.dw2_w.len()
            + self.dw2_b.len()
            + self.pw2_w.len()
            + self.pw2_b.len()
            + self.norm2.len()
            + self.dw3_w.len()
            + self.dw3_b.len()
            + self.pw3_w.len()
            + self.pw3_b.len()
            + self.norm3.len()
            + self.dw4_w.len()
            + self.dw4_b.len()
            + self.pw4_w.len()
            + self.pw4_b.len()
            + self.norm4.len()
            + self.norm_f.len()
            + self.proj_w.len()
            + self.blank_vec.len()
            + 1;
        for l in &self.layers {
            n += l.norm1.len()
                + l.wq.len()
                + l.wk.len()
                + l.wv.len()
                + l.wo.len()
                + l.rel_bias.len()
                + l.norm2.len()
                + l.w_gate.len()
                + l.w_up.len()
                + l.w_down.len();
        }
        n
    }

    /// Flat mutable parameter references for AdamW.
    pub fn params_mut(&mut self) -> Vec<ParamRef<'_>> {
        let mut v = Vec::new();
        v.push(ParamRef { name: "conv0_w", data: &mut self.conv0_w, decay: true });
        v.push(ParamRef { name: "conv0_b", data: &mut self.conv0_b, decay: false });
        v.push(ParamRef { name: "norm0", data: &mut self.norm0, decay: false });
        v.push(ParamRef { name: "dw1_w", data: &mut self.dw1_w, decay: true });
        v.push(ParamRef { name: "dw1_b", data: &mut self.dw1_b, decay: false });
        v.push(ParamRef { name: "pw1_w", data: &mut self.pw1_w, decay: true });
        v.push(ParamRef { name: "pw1_b", data: &mut self.pw1_b, decay: false });
        v.push(ParamRef { name: "norm1", data: &mut self.norm1, decay: false });
        v.push(ParamRef { name: "dw2_w", data: &mut self.dw2_w, decay: true });
        v.push(ParamRef { name: "dw2_b", data: &mut self.dw2_b, decay: false });
        v.push(ParamRef { name: "pw2_w", data: &mut self.pw2_w, decay: true });
        v.push(ParamRef { name: "pw2_b", data: &mut self.pw2_b, decay: false });
        v.push(ParamRef { name: "norm2", data: &mut self.norm2, decay: false });
        v.push(ParamRef { name: "dw3_w", data: &mut self.dw3_w, decay: true });
        v.push(ParamRef { name: "dw3_b", data: &mut self.dw3_b, decay: false });
        v.push(ParamRef { name: "pw3_w", data: &mut self.pw3_w, decay: true });
        v.push(ParamRef { name: "pw3_b", data: &mut self.pw3_b, decay: false });
        v.push(ParamRef { name: "norm3", data: &mut self.norm3, decay: false });
        if self.cfg.stem_res_block {
            v.push(ParamRef { name: "dw4_w", data: &mut self.dw4_w, decay: true });
            v.push(ParamRef { name: "dw4_b", data: &mut self.dw4_b, decay: false });
            v.push(ParamRef { name: "pw4_w", data: &mut self.pw4_w, decay: true });
            v.push(ParamRef { name: "pw4_b", data: &mut self.pw4_b, decay: false });
            v.push(ParamRef { name: "norm4", data: &mut self.norm4, decay: false });
        }
        for l in &mut self.layers {
            v.push(ParamRef { name: "layer.norm1", data: &mut l.norm1, decay: false });
            v.push(ParamRef { name: "layer.wq", data: &mut l.wq, decay: true });
            v.push(ParamRef { name: "layer.wk", data: &mut l.wk, decay: true });
            v.push(ParamRef { name: "layer.wv", data: &mut l.wv, decay: true });
            v.push(ParamRef { name: "layer.wo", data: &mut l.wo, decay: true });
            v.push(ParamRef { name: "layer.rel_bias", data: &mut l.rel_bias, decay: false });
            v.push(ParamRef { name: "layer.norm2", data: &mut l.norm2, decay: false });
            v.push(ParamRef { name: "layer.w_gate", data: &mut l.w_gate, decay: true });
            v.push(ParamRef { name: "layer.w_up", data: &mut l.w_up, decay: true });
            v.push(ParamRef { name: "layer.w_down", data: &mut l.w_down, decay: true });
        }
        v.push(ParamRef { name: "norm_f", data: &mut self.norm_f, decay: false });
        v.push(ParamRef { name: "proj_w", data: &mut self.proj_w, decay: true });
        v.push(ParamRef { name: "blank_vec", data: &mut self.blank_vec, decay: false });
        v.push(ParamRef {
            name: "blank_bias",
            data: std::slice::from_mut(&mut self.blank_bias),
            decay: false,
        });
        v
    }

    pub fn grads_mut(&mut self) -> Vec<GradRef<'_>> {
        self.params_mut()
            .into_iter()
            .map(|p| GradRef { data: p.data })
            .collect()
    }

    /// Forward pass returning embeddings `z[B*T, D]` and full training cache.
    /// `input`: `[B, 1, 32, W]` where `W % 4 == 0`.
    pub fn forward_encoder(&self, input: &[f32], b: usize, w: usize, valid_t: &[usize]) -> (Vec<f32>, CtcCache) {
        assert_eq!(w % 4, 0, "input width must be a multiple of 4, got {w}");
        assert_eq!(input.len(), b * 32 * w);
        assert_eq!(valid_t.len(), b);
        let cfg = &self.cfg;
        let c0 = cfg.stem_c0;
        let c1 = cfg.stem_c1;
        let c2 = cfg.stem_c2;
        let h = cfg.hidden;
        let d = cfg.embed_dim;
        let eps = cfg.eps;
        let w2 = w / 2;
        let t = w / 4;

        // Stage 0: conv3x3(1 -> c0, stride 2x2) + rmsnorm + silu -> [B, c0, 16, w2]
        let mut s0_conv_nchw = vec![0.0; b * c0 * 16 * w2];
        conv3x3_fwd(input, &self.conv0_w, &self.conv0_b, b, 1, c0, 32, w, 2, 2, &mut s0_conv_nchw);
        let m0 = b * 16 * w2;
        let mut s0_nhwc = vec![0.0; m0 * c0];
        nchw_to_nhwc(&s0_conv_nchw, b, c0, 16 * w2, &mut s0_nhwc);
        let mut s0_norm = vec![0.0; m0 * c0];
        let mut s0_rstd = vec![0.0; m0];
        rmsnorm_fwd(&s0_nhwc, &self.norm0, m0, c0, eps, &mut s0_norm, &mut s0_rstd);
        let s0_act_nhwc: Vec<f32> = s0_norm.iter().map(|&v| silu(v)).collect();
        let mut s0_act_nchw = vec![0.0; m0 * c0];
        nhwc_to_nchw(&s0_act_nhwc, b, c0, 16 * w2, &mut s0_act_nchw);

        // Stage 1: dw(c0, 2x2) + pw(c0 -> c1) + rmsnorm + silu -> [B, c1, 8, t]
        let mut s1_dw_nchw = vec![0.0; b * c0 * 8 * t];
        dwconv3x3_fwd(&s0_act_nchw, &self.dw1_w, &self.dw1_b, b, c0, 16, w2, 2, 2, &mut s1_dw_nchw);
        let m1 = b * 8 * t;
        let mut s1_dw_nhwc = vec![0.0; m1 * c0];
        nchw_to_nhwc(&s1_dw_nchw, b, c0, 8 * t, &mut s1_dw_nhwc);
        let mut s1_pw = vec![0.0; m1 * c1];
        matmul_nt(&s1_dw_nhwc, &self.pw1_w, &mut s1_pw, m1, c1, c0);
        add_bias_rows(&mut s1_pw, &self.pw1_b, m1, c1);
        let mut s1_norm = vec![0.0; m1 * c1];
        let mut s1_rstd = vec![0.0; m1];
        rmsnorm_fwd(&s1_pw, &self.norm1, m1, c1, eps, &mut s1_norm, &mut s1_rstd);
        let s1_act_nhwc: Vec<f32> = s1_norm.iter().map(|&v| silu(v)).collect();
        let mut s1_act_nchw = vec![0.0; m1 * c1];
        nhwc_to_nchw(&s1_act_nhwc, b, c1, 8 * t, &mut s1_act_nchw);

        // Stage 2: dw(c1, 2x1) + pw(c1 -> c2) + rmsnorm + silu -> [B, c2, 4, t]
        let mut s2_dw_nchw = vec![0.0; b * c1 * 4 * t];
        dwconv3x3_fwd(&s1_act_nchw, &self.dw2_w, &self.dw2_b, b, c1, 8, t, 2, 1, &mut s2_dw_nchw);
        let m2 = b * 4 * t;
        let mut s2_dw_nhwc = vec![0.0; m2 * c1];
        nchw_to_nhwc(&s2_dw_nchw, b, c1, 4 * t, &mut s2_dw_nhwc);
        let mut s2_pw = vec![0.0; m2 * c2];
        matmul_nt(&s2_dw_nhwc, &self.pw2_w, &mut s2_pw, m2, c2, c1);
        add_bias_rows(&mut s2_pw, &self.pw2_b, m2, c2);
        let mut s2_norm = vec![0.0; m2 * c2];
        let mut s2_rstd = vec![0.0; m2];
        rmsnorm_fwd(&s2_pw, &self.norm2, m2, c2, eps, &mut s2_norm, &mut s2_rstd);
        let s2_act_nhwc: Vec<f32> = s2_norm.iter().map(|&v| silu(v)).collect();
        let mut s2_act_nchw = vec![0.0; m2 * c2];
        nhwc_to_nchw(&s2_act_nhwc, b, c2, 4 * t, &mut s2_act_nchw);

        // Stage 3: dw(c2, 2x1) + pw(c2 -> h) + rmsnorm + silu -> [B, h, 2, t]
        let mut s3_dw_nchw = vec![0.0; b * c2 * 2 * t];
        dwconv3x3_fwd(&s2_act_nchw, &self.dw3_w, &self.dw3_b, b, c2, 4, t, 2, 1, &mut s3_dw_nchw);
        let m3 = b * 2 * t;
        let mut s3_dw_nhwc = vec![0.0; m3 * c2];
        nchw_to_nhwc(&s3_dw_nchw, b, c2, 2 * t, &mut s3_dw_nhwc);
        let mut s3_pw = vec![0.0; m3 * h];
        matmul_nt(&s3_dw_nhwc, &self.pw3_w, &mut s3_pw, m3, h, c2);
        add_bias_rows(&mut s3_pw, &self.pw3_b, m3, h);
        let mut s3_norm = vec![0.0; m3 * h];
        let mut s3_rstd = vec![0.0; m3];
        rmsnorm_fwd(&s3_pw, &self.norm3, m3, h, eps, &mut s3_norm, &mut s3_rstd);
        let s3_act_nhwc: Vec<f32> = s3_norm.iter().map(|&v| silu(v)).collect();

        // Optional Stage 4 residual depthwise-separable block at [B, h, 2, t].
        let (stem_out_nhwc, s4_cache) = if cfg.stem_res_block {
            let mut s3_act_nchw = vec![0.0; m3 * h];
            nhwc_to_nchw(&s3_act_nhwc, b, h, 2 * t, &mut s3_act_nchw);
            let mut s4_dw_nchw = vec![0.0; b * h * 2 * t];
            dwconv3x3_fwd(&s3_act_nchw, &self.dw4_w, &self.dw4_b, b, h, 2, t, 1, 1, &mut s4_dw_nchw);
            let mut s4_dw_nhwc = vec![0.0; m3 * h];
            nchw_to_nhwc(&s4_dw_nchw, b, h, 2 * t, &mut s4_dw_nhwc);
            let mut s4_pw = vec![0.0; m3 * h];
            matmul_nt(&s4_dw_nhwc, &self.pw4_w, &mut s4_pw, m3, h, h);
            add_bias_rows(&mut s4_pw, &self.pw4_b, m3, h);
            let mut s4_norm = vec![0.0; m3 * h];
            let mut s4_rstd = vec![0.0; m3];
            rmsnorm_fwd(&s4_pw, &self.norm4, m3, h, eps, &mut s4_norm, &mut s4_rstd);
            let mut out = vec![0.0; m3 * h];
            for i in 0..out.len() {
                out[i] = s3_act_nhwc[i] + silu(s4_norm[i]);
            }
            (
                out,
                Some(ResBlockCache {
                    in_nchw: s3_act_nchw,
                    dw_nhwc: s4_dw_nhwc,
                    pw: s4_pw,
                    norm: s4_norm,
                    rstd: s4_rstd,
                }),
            )
        } else {
            (s3_act_nhwc.clone(), None)
        };

        // AvgPool 2x1 over height -> [B, T, H]
        let bt = b * t;
        let mut x = vec![0.0; bt * h];
        avgpool2x1_nhwc_fwd(&stem_out_nhwc, b, t, h, &mut x);

        // Transformer layers
        let n_heads = cfg.n_heads;
        let head_dim = cfg.head_dim();
        let max_rel = cfg.max_rel_pos as isize;
        let rel_len = cfg.rel_bias_len();
        let attn_scale = 1.0 / (head_dim as f32).sqrt();
        let ffn = cfg.ffn;

        let mut layer_caches = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            let x_in = x.clone();
            let mut n1_out = vec![0.0; bt * h];
            let mut n1_rstd = vec![0.0; bt];
            rmsnorm_fwd(&x_in, &layer.norm1, bt, h, eps, &mut n1_out, &mut n1_rstd);

            let mut q = vec![0.0; bt * h];
            let mut k = vec![0.0; bt * h];
            let mut v = vec![0.0; bt * h];
            matmul_nt(&n1_out, &layer.wq, &mut q, bt, h, h);
            matmul_nt(&n1_out, &layer.wk, &mut k, bt, h, h);
            matmul_nt(&n1_out, &layer.wv, &mut v, bt, h, h);

            let mut probs = vec![0.0; b * n_heads * t * t];
            let mut ctx = vec![0.0; bt * h];

            probs
                .par_chunks_exact_mut(n_heads * t * t)
                .zip(ctx.par_chunks_exact_mut(t * h))
                .enumerate()
                .for_each(|(bi, (p_b, c_b))| {
                    let vt = valid_t[bi].min(t);
                    let qb = &q[bi * t * h..(bi + 1) * t * h];
                    let kb = &k[bi * t * h..(bi + 1) * t * h];
                    let vb = &v[bi * t * h..(bi + 1) * t * h];
                    for hd in 0..n_heads {
                        let hd_off = hd * head_dim;
                        let rb = &layer.rel_bias[hd * rel_len..(hd + 1) * rel_len];
                        let p_h = &mut p_b[hd * t * t..(hd + 1) * t * t];
                        for i in 0..t {
                            let p_row = &mut p_h[i * t..(i + 1) * t];
                            if vt == 0 {
                                p_row.fill(0.0);
                                continue;
                            }
                            let qi = &qb[i * h + hd_off..i * h + hd_off + head_dim];
                            let mut max_s = f32::NEG_INFINITY;
                            for j in 0..vt {
                                let kj = &kb[j * h + hd_off..j * h + hd_off + head_dim];
                                let rel = ((j as isize - i as isize).clamp(-max_rel, max_rel) + max_rel) as usize;
                                let s = dot_f32(qi, kj) * attn_scale + rb[rel];
                                p_row[j] = s;
                                if s > max_s {
                                    max_s = s;
                                }
                            }
                            let mut sum_e = 0.0f32;
                            for j in 0..vt {
                                let e = (p_row[j] - max_s).exp();
                                p_row[j] = e;
                                sum_e += e;
                            }
                            let inv = 1.0 / sum_e.max(1e-12);
                            for j in 0..vt {
                                p_row[j] *= inv;
                            }
                            for j in vt..t {
                                p_row[j] = 0.0;
                            }
                            let ci = &mut c_b[i * h + hd_off..i * h + hd_off + head_dim];
                            ci.fill(0.0);
                            for j in 0..vt {
                                let pv = p_row[j];
                                let vj = &vb[j * h + hd_off..j * h + hd_off + head_dim];
                                for u in 0..head_dim {
                                    ci[u] += pv * vj[u];
                                }
                            }
                        }
                    }
                });

            let mut attn_out = vec![0.0; bt * h];
            matmul_nt(&ctx, &layer.wo, &mut attn_out, bt, h, h);
            let mut x_mid = vec![0.0; bt * h];
            for i in 0..bt * h {
                x_mid[i] = x_in[i] + attn_out[i];
            }

            let mut n2_out = vec![0.0; bt * h];
            let mut n2_rstd = vec![0.0; bt];
            rmsnorm_fwd(&x_mid, &layer.norm2, bt, h, eps, &mut n2_out, &mut n2_rstd);

            let mut gate = vec![0.0; bt * ffn];
            let mut up = vec![0.0; bt * ffn];
            matmul_nt(&n2_out, &layer.w_gate, &mut gate, bt, ffn, h);
            matmul_nt(&n2_out, &layer.w_up, &mut up, bt, ffn, h);
            let mut ffn_mid = vec![0.0; bt * ffn];
            for i in 0..bt * ffn {
                ffn_mid[i] = silu(gate[i]) * up[i];
            }
            let mut ffn_out = vec![0.0; bt * h];
            matmul_nt(&ffn_mid, &layer.w_down, &mut ffn_out, bt, h, ffn);
            for i in 0..bt * h {
                x[i] = x_mid[i] + ffn_out[i];
            }

            layer_caches.push(LayerCache {
                x_in,
                n1_out,
                n1_rstd,
                q,
                k,
                v,
                probs,
                ctx,
                x_mid,
                n2_out,
                n2_rstd,
                gate,
                up,
                ffn_mid,
            });
        }

        // Final norm + proj + L2 normalize
        let x_pre_norm_f = x;
        let mut nf_out = vec![0.0; bt * h];
        let mut nf_rstd = vec![0.0; bt];
        rmsnorm_fwd(&x_pre_norm_f, &self.norm_f, bt, h, eps, &mut nf_out, &mut nf_rstd);
        let mut proj_u = vec![0.0; bt * d];
        matmul_nt(&nf_out, &self.proj_w, &mut proj_u, bt, d, h);
        let mut z = vec![0.0; bt * d];
        let mut z_inv_norms = vec![0.0; bt];
        l2_norm_fwd(&proj_u, bt, d, 1e-6, &mut z, &mut z_inv_norms);

        let cache = CtcCache {
            input: input.to_vec(),
            b,
            w,
            t,
            valid_t: valid_t.to_vec(),
            s0_nhwc,
            s0_rstd,
            s0_norm,
            s0_act_nchw,
            s1_dw_nhwc,
            s1_pw,
            s1_rstd,
            s1_norm,
            s1_act_nchw,
            s2_dw_nhwc,
            s2_pw,
            s2_rstd,
            s2_norm,
            s2_act_nchw,
            s3_dw_nhwc,
            s3_pw,
            s3_rstd,
            s3_norm,
            s4_cache,
            layers: layer_caches,
            x_pre_norm_f,
            nf_out,
            nf_rstd,
            z: z.clone(),
            z_inv_norms,
        };
        (z, cache)
    }

    /// Compute full CTC logits `[B*T, V+1]` from normalized embeddings `z[B*T, D]` and prototypes `P[V, D]`.
    pub fn forward_head(
        &self,
        z: &[f32],
        protos: &[f32],
        proto_vk_slot: Option<usize>,
        bt: usize,
    ) -> (Vec<f32>, Vec<f32>, f32) {
        let v = self.cfg.vocab_size;
        let d = self.cfg.embed_dim;
        let n_cls = v + 1;
        let scale = self.cfg.cos_scale;

        let mut logits_v = vec![0.0; bt * v];
        matmul_nt_cached(z, protos, proto_vk_slot, &mut logits_v, bt, v, d);

        let bnorm = self.blank_vec.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
        let inv_bnorm = 1.0 / bnorm;
        let blank_unit: Vec<f32> = self.blank_vec.iter().map(|x| x * inv_bnorm).collect();

        let mut logits = vec![0.0; bt * n_cls];
        logits
            .par_chunks_exact_mut(n_cls)
            .enumerate()
            .for_each(|(i, row)| {
                let lv = &logits_v[i * v..(i + 1) * v];
                for c in 0..v {
                    row[c] = lv[c] * scale;
                }
                row[v] = dot_f32(&z[i * d..(i + 1) * d], &blank_unit) * scale + self.blank_bias;
            });

        (logits, blank_unit, inv_bnorm)
    }

    /// One full forward+loss+backward step (accumulates into `grads`).
    /// Returns `(mean_loss, n_valid_samples)`.
    pub fn forward_backward_step(
        &self,
        input: &[f32],
        b: usize,
        w: usize,
        valid_t: &[usize],
        targets: &[Vec<usize>],
        protos: &[f32],
        proto_vk_slot: Option<usize>,
        grads: &mut CtcModel,
    ) -> (f32, usize) {
        let (ctc_loss, _, valid) = self.forward_backward_step_aux(
            input,
            b,
            w,
            valid_t,
            targets,
            protos,
            proto_vk_slot,
            None,
            0.0,
            grads,
        );
        (ctc_loss, valid)
    }

    /// One full forward+loss+backward step with optional training-only center-frame CE warm-start.
    /// Returns `(mean_ctc_loss, mean_aux_ce_loss, n_valid_samples)`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_backward_step_aux(
        &self,
        input: &[f32],
        b: usize,
        w: usize,
        valid_t: &[usize],
        targets: &[Vec<usize>],
        protos: &[f32],
        proto_vk_slot: Option<usize>,
        aux_frames: Option<&[Vec<usize>]>,
        aux_weight: f32,
        grads: &mut CtcModel,
    ) -> (f32, f32, usize) {
        self.forward_backward_with_protos(
            input,
            b,
            w,
            valid_t,
            targets,
            protos,
            proto_vk_slot,
            aux_frames,
            aux_weight,
            grads,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_backward_with_protos(
        &self,
        input: &[f32],
        b: usize,
        w: usize,
        valid_t: &[usize],
        targets: &[Vec<usize>],
        protos: &[f32],
        proto_vk_slot: Option<usize>,
        aux_frames: Option<&[Vec<usize>]>,
        aux_weight: f32,
        grads: &mut CtcModel,
        proto_grad: Option<&mut [f32]>,
    ) -> (f32, f32, usize) {
        let t0 = Instant::now();
        let (z, cache) = self.forward_encoder(input, b, w, valid_t);
        let t1 = Instant::now();
        let t = cache.t;
        let bt = b * t;
        let v = self.cfg.vocab_size;
        let d = self.cfg.embed_dim;
        let n_cls = v + 1;
        let blank_id = v;
        let scale = self.cfg.cos_scale;

        let (logits, blank_unit, inv_bnorm) = self.forward_head(&z, protos, proto_vk_slot, bt);
        let t2 = Instant::now();

        // Compute per-sample CTC loss + exact dlogits in parallel across batch.
        let mut dlogits = vec![0.0; bt * n_cls];
        let per_sample: Vec<Option<f32>> = dlogits
            .par_chunks_exact_mut(t * n_cls)
            .enumerate()
            .map(|(bi, dl_b)| {
                let tgt = &targets[bi];
                let vt = valid_t[bi].min(t);
                let l_b = &logits[bi * t * n_cls..(bi + 1) * t * n_cls];
                let mut lp_scratch = Vec::new();
                // Scale both loss and dlogits by 1 / target.len() (mean NLL per character).
                let inv_l = 1.0 / tgt.len().max(1) as f32;
                ctc_loss_and_grad_single(l_b, vt, n_cls, blank_id, tgt, inv_l, dl_b, &mut lp_scratch)
                    .map(|nll| nll * inv_l)
            })
            .collect();

        let t3 = Instant::now();
        let valid_count = per_sample.iter().filter(|x| x.is_some()).count();
        if valid_count == 0 {
            return (0.0, 0.0, 0);
        }
        let inv_b = 1.0 / valid_count as f32;
        let mean_loss: f32 = per_sample.iter().filter_map(|x| *x).sum::<f32>() * inv_b;

        // Optional training-only center-frame CE alignment warm-start (breaks 10k-class CTC saddle).
        let mut aux_loss_sum = 0.0f32;
        if let Some(frames_batch) = aux_frames {
            if aux_weight > 0.0 {
                let mut lp = vec![0.0f32; n_cls];
                for bi in 0..b {
                    if per_sample[bi].is_none() {
                        continue;
                    }
                    let tgt = &targets[bi];
                    let cf = &frames_batch[bi];
                    let vt = valid_t[bi].min(t);
                    let n_ch = tgt.len().min(cf.len());
                    if n_ch == 0 {
                        continue;
                    }
                    let inv_l = 1.0 / n_ch as f32;
                    let mut sample_ce = 0.0f32;
                    for k in 0..n_ch {
                        let fk = cf[k];
                        if fk >= vt {
                            continue;
                        }
                        let off = (bi * t + fk) * n_cls;
                        crate::ctc::log_softmax_row(&logits[off..off + n_cls], &mut lp);
                        let y = tgt[k];
                        sample_ce -= lp[y];
                        let w_grad = aux_weight * inv_l;
                        let dl_row = &mut dlogits[off..off + n_cls];
                        for c in 0..n_cls {
                            dl_row[c] += lp[c].exp() * w_grad;
                        }
                        dl_row[y] -= w_grad;
                    }
                    aux_loss_sum += sample_ce * inv_l;
                }
            }
        }
        let mean_aux = aux_loss_sum * inv_b;

        // Gather scaled dlogits_v [bt, v] and blank gradients in parallel across frames.
        let mut dlogits_v = vec![0.0; bt * v];
        let mut dz = vec![0.0; bt * d];
        let (d_blank_unit, d_blank_bias) = dlogits_v
            .par_chunks_exact_mut(v)
            .zip(dz.par_chunks_exact_mut(d))
            .enumerate()
            .fold(
                || (vec![0.0f32; d], 0.0f32),
                |(mut dbu, mut dbb), (i, (dv_row, dzi))| {
                    let dl_row = &dlogits[i * n_cls..(i + 1) * n_cls];
                    let s = scale * inv_b;
                    for c in 0..v {
                        dv_row[c] = dl_row[c] * s;
                    }
                    let gb_unscaled = dl_row[v] * inv_b;
                    dbb += gb_unscaled;
                    let gb = gb_unscaled * scale;
                    let zi = &z[i * d..(i + 1) * d];
                    for k in 0..d {
                        dbu[k] += gb * zi[k];
                        dzi[k] = gb * blank_unit[k];
                    }
                    (dbu, dbb)
                },
            )
            .reduce(
                || (vec![0.0f32; d], 0.0f32),
                |(mut u1, b1), (u2, b2)| {
                    for k in 0..d {
                        u1[k] += u2[k];
                    }
                    (u1, b1 + b2)
                },
            );
        grads.blank_bias += d_blank_bias;
        let mut d_blank_vec = vec![0.0; d];
        l2_norm_bwd(&blank_unit, &[inv_bnorm], &d_blank_unit, 1, d, &mut d_blank_vec);
        for k in 0..d {
            grads.blank_vec[k] += d_blank_vec[k];
        }

        let t4 = Instant::now();
        if let Some(dp) = proto_grad {
            assert_eq!(dp.len(), v * d);
            let on_gpu = proto_vk_slot.is_some()
                && ocr_ffi::VkGemm::global()
                    .is_some_and(|vk| vk.matmul_tn(&dlogits_v, &z, dp, v, d, bt).is_ok());
            if !on_gpu {
                dp.fill(0.0);
                matmul_tn_add(&dlogits_v, &z, dp, v, d, bt);
            }
            for (g, p) in dp.chunks_exact_mut(d).zip(protos.chunks_exact(d)) {
                let radial = dot_f32(g, p);
                for (x, &u) in g.iter_mut().zip(p) {
                    *x -= radial * u;
                }
            }
        }
        let mut dz_v = vec![0.0; bt * d];
        matmul_nn_cached(&dlogits_v, protos, proto_vk_slot, &mut dz_v, bt, d, v);
        for i in 0..bt * d {
            dz[i] += dz_v[i];
        }
        let t5 = Instant::now();
        self.backward_encoder(&cache, &dz, grads);
        let t6 = Instant::now();
        if std::env::var_os("CTC_PROF").is_some() {
            eprintln!(
                "[prof w={w} t={t} bt={bt}] enc_f={:.1}ms head={:.1}ms ctc={:.1}ms gath+aux={:.1}ms dz_vk={:.1}ms enc_b={:.1}ms",
                (t1 - t0).as_secs_f64() * 1000.0,
                (t2 - t1).as_secs_f64() * 1000.0,
                (t3 - t2).as_secs_f64() * 1000.0,
                (t4 - t3).as_secs_f64() * 1000.0,
                (t5 - t4).as_secs_f64() * 1000.0,
                (t6 - t5).as_secs_f64() * 1000.0,
            );
        }
        (mean_loss, mean_aux, valid_count)
    }

    pub fn backward_encoder(&self, cache: &CtcCache, dz: &[f32], grads: &mut CtcModel) {
        let cfg = &self.cfg;
        let b = cache.b;
        let w = cache.w;
        let w2 = w / 2;
        let t = cache.t;
        let bt = b * t;
        let c0 = cfg.stem_c0;
        let c1 = cfg.stem_c1;
        let c2 = cfg.stem_c2;
        let h = cfg.hidden;
        let d = cfg.embed_dim;
        let ffn = cfg.ffn;
        let n_heads = cfg.n_heads;
        let head_dim = cfg.head_dim();
        let max_rel = cfg.max_rel_pos as isize;
        let rel_len = cfg.rel_bias_len();
        let attn_scale = 1.0 / (head_dim as f32).sqrt();

        // L2 norm + proj + norm_f backward
        let mut du = vec![0.0; bt * d];
        l2_norm_bwd(&cache.z, &cache.z_inv_norms, dz, bt, d, &mut du);
        let mut dnf = vec![0.0; bt * h];
        matmul_nn(&du, &self.proj_w, &mut dnf, bt, h, d);
        matmul_tn_add(&du, &cache.nf_out, &mut grads.proj_w, d, h, bt);
        let mut dx = vec![0.0; bt * h];
        rmsnorm_bwd(&cache.x_pre_norm_f, &self.norm_f, &cache.nf_rstd, &dnf, bt, h, &mut dx, &mut grads.norm_f, false);

        // Transformer layers backward
        for li in (0..self.layers.len()).rev() {
            let layer = &self.layers[li];
            let lg = &mut grads.layers[li];
            let lc = &cache.layers[li];

            // FFN backward
            let mut dffn_mid = vec![0.0; bt * ffn];
            matmul_nn(&dx, &layer.w_down, &mut dffn_mid, bt, ffn, h);
            matmul_tn_add(&dx, &lc.ffn_mid, &mut lg.w_down, h, ffn, bt);

            let mut dgate = vec![0.0; bt * ffn];
            let mut dup = vec![0.0; bt * ffn];
            for i in 0..bt * ffn {
                let sg = silu(lc.gate[i]);
                dup[i] = dffn_mid[i] * sg;
                dgate[i] = silu_grad(lc.gate[i], dffn_mid[i] * lc.up[i]);
            }
            let mut dn2 = vec![0.0; bt * h];
            matmul_nn(&dgate, &layer.w_gate, &mut dn2, bt, h, ffn);
            matmul_tn_add(&dgate, &lc.n2_out, &mut lg.w_gate, ffn, h, bt);
            matmul_nn_add(&dup, &layer.w_up, &mut dn2, bt, h, ffn);
            matmul_tn_add(&dup, &lc.n2_out, &mut lg.w_up, ffn, h, bt);

            let mut dx_mid = dx.clone(); // residual path
            rmsnorm_bwd(&lc.x_mid, &layer.norm2, &lc.n2_rstd, &dn2, bt, h, &mut dx_mid, &mut lg.norm2, true);

            // Attention backward
            let mut dctx = vec![0.0; bt * h];
            matmul_nn(&dx_mid, &layer.wo, &mut dctx, bt, h, h);
            matmul_tn_add(&dx_mid, &lc.ctx, &mut lg.wo, h, h, bt);

            let mut dq = vec![0.0; bt * h];
            let mut dk = vec![0.0; bt * h];
            let mut dv = vec![0.0; bt * h];

            let d_rel_bias = dq
                .par_chunks_exact_mut(t * h)
                .zip(dk.par_chunks_exact_mut(t * h))
                .zip(dv.par_chunks_exact_mut(t * h))
                .enumerate()
                .fold(
                    || vec![0.0f32; n_heads * rel_len],
                    |mut d_rb_loc, (bi, ((dqb, dkb), dvb))| {
                        let vt = cache.valid_t[bi].min(t);
                        if vt == 0 {
                            return d_rb_loc;
                        }
                        let qb = &lc.q[bi * t * h..(bi + 1) * t * h];
                        let kb = &lc.k[bi * t * h..(bi + 1) * t * h];
                        let vb = &lc.v[bi * t * h..(bi + 1) * t * h];
                        let pb = &lc.probs[bi * n_heads * t * t..(bi + 1) * n_heads * t * t];
                        let dcb = &dctx[bi * t * h..(bi + 1) * t * h];
                        let mut dp_row = vec![0.0f32; vt];
                        for hd in 0..n_heads {
                            let hd_off = hd * head_dim;
                            let ph = &pb[hd * t * t..(hd + 1) * t * t];
                            let drb = &mut d_rb_loc[hd * rel_len..(hd + 1) * rel_len];
                            for i in 0..vt {
                                let dci = &dcb[i * h + hd_off..i * h + hd_off + head_dim];
                                let pr = &ph[i * t..i * t + vt];
                                let mut dot_p_dp = 0.0f32;
                                for j in 0..vt {
                                    let vj = &vb[j * h + hd_off..j * h + hd_off + head_dim];
                                    let d = dot_f32(dci, vj);
                                    dp_row[j] = d;
                                    dot_p_dp += pr[j] * d;
                                    let pv = pr[j];
                                    let dvj = &mut dvb[j * h + hd_off..j * h + hd_off + head_dim];
                                    for u in 0..head_dim {
                                        dvj[u] += pv * dci[u];
                                    }
                                }
                                let qi = &qb[i * h + hd_off..i * h + hd_off + head_dim];
                                let dqi = &mut dqb[i * h + hd_off..i * h + hd_off + head_dim];
                                for j in 0..vt {
                                    let ds = pr[j] * (dp_row[j] - dot_p_dp);
                                    let rel = ((j as isize - i as isize).clamp(-max_rel, max_rel) + max_rel) as usize;
                                    drb[rel] += ds;
                                    let ds_s = ds * attn_scale;
                                    let kj = &kb[j * h + hd_off..j * h + hd_off + head_dim];
                                    let dkj = &mut dkb[j * h + hd_off..j * h + hd_off + head_dim];
                                    for u in 0..head_dim {
                                        dqi[u] += ds_s * kj[u];
                                        dkj[u] += ds_s * qi[u];
                                    }
                                }
                            }
                        }
                        d_rb_loc
                    },
                )
                .reduce(
                    || vec![0.0f32; n_heads * rel_len],
                    |mut r1, r2| {
                        for i in 0..r1.len() {
                            r1[i] += r2[i];
                        }
                        r1
                    },
                );
            for i in 0..d_rel_bias.len() {
                lg.rel_bias[i] += d_rel_bias[i];
            }

            let mut dn1 = vec![0.0; bt * h];
            matmul_nn(&dq, &layer.wq, &mut dn1, bt, h, h);
            matmul_tn_add(&dq, &lc.n1_out, &mut lg.wq, h, h, bt);
            matmul_nn_add(&dk, &layer.wk, &mut dn1, bt, h, h);
            matmul_tn_add(&dk, &lc.n1_out, &mut lg.wk, h, h, bt);
            matmul_nn_add(&dv, &layer.wv, &mut dn1, bt, h, h);
            matmul_tn_add(&dv, &lc.n1_out, &mut lg.wv, h, h, bt);

            dx = dx_mid; // residual path
            rmsnorm_bwd(&lc.x_in, &layer.norm1, &lc.n1_rstd, &dn1, bt, h, &mut dx, &mut lg.norm1, true);
        }

        // AvgPool 2x1 backward -> [B, 2, t, h]
        let m3 = b * 2 * t;
        let mut d_stem_out = vec![0.0; m3 * h];
        avgpool2x1_nhwc_bwd(&dx, b, t, h, &mut d_stem_out);

        // Optional residual Stage 4 backward
        let d_s3_act_nhwc = if let Some(rc) = &cache.s4_cache {
            let mut d_s4_norm = vec![0.0; m3 * h];
            for i in 0..m3 * h {
                d_s4_norm[i] = silu_grad(rc.norm[i], d_stem_out[i]);
            }
            let mut d_s4_pw = vec![0.0; m3 * h];
            rmsnorm_bwd(&rc.pw, &self.norm4, &rc.rstd, &d_s4_norm, m3, h, &mut d_s4_pw, &mut grads.norm4, false);
            add_bias_bwd(&d_s4_pw, &mut grads.pw4_b, m3, h);
            let mut d_s4_dw_nhwc = vec![0.0; m3 * h];
            matmul_nn(&d_s4_pw, &self.pw4_w, &mut d_s4_dw_nhwc, m3, h, h);
            matmul_tn_add(&d_s4_pw, &rc.dw_nhwc, &mut grads.pw4_w, h, h, m3);
            let mut d_s4_dw_nchw = vec![0.0; m3 * h];
            nhwc_to_nchw(&d_s4_dw_nhwc, b, h, 2 * t, &mut d_s4_dw_nchw);
            let mut d_s3_nchw = vec![0.0; m3 * h];
            dwconv3x3_bwd(
                &rc.in_nchw,
                &self.dw4_w,
                &d_s4_dw_nchw,
                b,
                h,
                2,
                t,
                1,
                1,
                &mut d_s3_nchw,
                &mut grads.dw4_w,
                &mut grads.dw4_b,
            );
            let mut d_res_nhwc = vec![0.0; m3 * h];
            nchw_to_nhwc(&d_s3_nchw, b, h, 2 * t, &mut d_res_nhwc);
            for i in 0..m3 * h {
                d_res_nhwc[i] += d_stem_out[i];
            }
            d_res_nhwc
        } else {
            d_stem_out
        };

        // Stage 3 backward
        let mut d_s3_norm = vec![0.0; m3 * h];
        for i in 0..m3 * h {
            d_s3_norm[i] = silu_grad(cache.s3_norm[i], d_s3_act_nhwc[i]);
        }
        let mut d_s3_pw = vec![0.0; m3 * h];
        rmsnorm_bwd(&cache.s3_pw, &self.norm3, &cache.s3_rstd, &d_s3_norm, m3, h, &mut d_s3_pw, &mut grads.norm3, false);
        add_bias_bwd(&d_s3_pw, &mut grads.pw3_b, m3, h);
        let mut d_s3_dw_nhwc = vec![0.0; m3 * c2];
        matmul_nn(&d_s3_pw, &self.pw3_w, &mut d_s3_dw_nhwc, m3, c2, h);
        matmul_tn_add(&d_s3_pw, &cache.s3_dw_nhwc, &mut grads.pw3_w, h, c2, m3);
        let mut d_s3_dw_nchw = vec![0.0; m3 * c2];
        nhwc_to_nchw(&d_s3_dw_nhwc, b, c2, 2 * t, &mut d_s3_dw_nchw);
        let mut d_s2_act_nchw = vec![0.0; b * c2 * 4 * t];
        dwconv3x3_bwd(
            &cache.s2_act_nchw,
            &self.dw3_w,
            &d_s3_dw_nchw,
            b,
            c2,
            4,
            t,
            2,
            1,
            &mut d_s2_act_nchw,
            &mut grads.dw3_w,
            &mut grads.dw3_b,
        );

        // Stage 2 backward
        let m2 = b * 4 * t;
        let mut d_s2_act_nhwc = vec![0.0; m2 * c2];
        nchw_to_nhwc(&d_s2_act_nchw, b, c2, 4 * t, &mut d_s2_act_nhwc);
        let mut d_s2_norm = vec![0.0; m2 * c2];
        for i in 0..m2 * c2 {
            d_s2_norm[i] = silu_grad(cache.s2_norm[i], d_s2_act_nhwc[i]);
        }
        let mut d_s2_pw = vec![0.0; m2 * c2];
        rmsnorm_bwd(&cache.s2_pw, &self.norm2, &cache.s2_rstd, &d_s2_norm, m2, c2, &mut d_s2_pw, &mut grads.norm2, false);
        add_bias_bwd(&d_s2_pw, &mut grads.pw2_b, m2, c2);
        let mut d_s2_dw_nhwc = vec![0.0; m2 * c1];
        matmul_nn(&d_s2_pw, &self.pw2_w, &mut d_s2_dw_nhwc, m2, c1, c2);
        matmul_tn_add(&d_s2_pw, &cache.s2_dw_nhwc, &mut grads.pw2_w, c2, c1, m2);
        let mut d_s2_dw_nchw = vec![0.0; m2 * c1];
        nhwc_to_nchw(&d_s2_dw_nhwc, b, c1, 4 * t, &mut d_s2_dw_nchw);
        let mut d_s1_act_nchw = vec![0.0; b * c1 * 8 * t];
        dwconv3x3_bwd(
            &cache.s1_act_nchw,
            &self.dw2_w,
            &d_s2_dw_nchw,
            b,
            c1,
            8,
            t,
            2,
            1,
            &mut d_s1_act_nchw,
            &mut grads.dw2_w,
            &mut grads.dw2_b,
        );

        // Stage 1 backward
        let m1 = b * 8 * t;
        let mut d_s1_act_nhwc = vec![0.0; m1 * c1];
        nchw_to_nhwc(&d_s1_act_nchw, b, c1, 8 * t, &mut d_s1_act_nhwc);
        let mut d_s1_norm = vec![0.0; m1 * c1];
        for i in 0..m1 * c1 {
            d_s1_norm[i] = silu_grad(cache.s1_norm[i], d_s1_act_nhwc[i]);
        }
        let mut d_s1_pw = vec![0.0; m1 * c1];
        rmsnorm_bwd(&cache.s1_pw, &self.norm1, &cache.s1_rstd, &d_s1_norm, m1, c1, &mut d_s1_pw, &mut grads.norm1, false);
        add_bias_bwd(&d_s1_pw, &mut grads.pw1_b, m1, c1);
        let mut d_s1_dw_nhwc = vec![0.0; m1 * c0];
        matmul_nn(&d_s1_pw, &self.pw1_w, &mut d_s1_dw_nhwc, m1, c0, c1);
        matmul_tn_add(&d_s1_pw, &cache.s1_dw_nhwc, &mut grads.pw1_w, c1, c0, m1);
        let mut d_s1_dw_nchw = vec![0.0; m1 * c0];
        nhwc_to_nchw(&d_s1_dw_nhwc, b, c0, 8 * t, &mut d_s1_dw_nchw);
        let mut d_s0_act_nchw = vec![0.0; b * c0 * 16 * w2];
        dwconv3x3_bwd(
            &cache.s0_act_nchw,
            &self.dw1_w,
            &d_s1_dw_nchw,
            b,
            c0,
            16,
            w2,
            2,
            2,
            &mut d_s0_act_nchw,
            &mut grads.dw1_w,
            &mut grads.dw1_b,
        );

        // Stage 0 backward
        let m0 = b * 16 * w2;
        let mut d_s0_act_nhwc = vec![0.0; m0 * c0];
        nchw_to_nhwc(&d_s0_act_nchw, b, c0, 16 * w2, &mut d_s0_act_nhwc);
        let mut d_s0_norm = vec![0.0; m0 * c0];
        for i in 0..m0 * c0 {
            d_s0_norm[i] = silu_grad(cache.s0_norm[i], d_s0_act_nhwc[i]);
        }
        let mut d_s0_conv_nhwc = vec![0.0; m0 * c0];
        rmsnorm_bwd(&cache.s0_nhwc, &self.norm0, &cache.s0_rstd, &d_s0_norm, m0, c0, &mut d_s0_conv_nhwc, &mut grads.norm0, false);
        let mut d_s0_conv_nchw = vec![0.0; m0 * c0];
        nhwc_to_nchw(&d_s0_conv_nhwc, b, c0, 16 * w2, &mut d_s0_conv_nchw);
        conv3x3_bwd(
            &cache.input,
            &self.conv0_w,
            &d_s0_conv_nchw,
            b,
            1,
            c0,
            32,
            w,
            2,
            2,
            None,
            &mut grads.conv0_w,
            &mut grads.conv0_b,
        );
    }

    /// Greedy CTC decode for a single normalized `[1, 32, W]` line using FP32 prototypes.
    pub fn decode_line_fp32(&self, input: &[f32], w: usize, valid_t: usize, protos: &[f32]) -> Vec<usize> {
        let t = w / 4;
        let vt = valid_t.min(t);
        let (z, _) = self.forward_encoder(input, 1, w, &[vt]);
        let (logits, _, _) = self.forward_head(&z, protos, None, t);
        ctc_greedy_decode(&logits, vt, self.cfg.n_classes(), self.cfg.blank_id())
    }
}

#[inline]
fn add_bias_rows(x: &mut [f32], bias: &[f32], rows: usize, dim: usize) {
    for r in 0..rows {
        let row = &mut x[r * dim..(r + 1) * dim];
        for i in 0..dim {
            row[i] += bias[i];
        }
    }
}

#[inline]
fn add_bias_bwd(dy: &[f32], db: &mut [f32], rows: usize, dim: usize) {
    for r in 0..rows {
        let row = &dy[r * dim..(r + 1) * dim];
        for i in 0..dim {
            db[i] += row[i];
        }
    }
}

pub struct ResBlockCache {
    pub in_nchw: Vec<f32>,
    pub dw_nhwc: Vec<f32>,
    pub pw: Vec<f32>,
    pub norm: Vec<f32>,
    pub rstd: Vec<f32>,
}

pub struct LayerCache {
    pub x_in: Vec<f32>,
    pub n1_out: Vec<f32>,
    pub n1_rstd: Vec<f32>,
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub probs: Vec<f32>,
    pub ctx: Vec<f32>,
    pub x_mid: Vec<f32>,
    pub n2_out: Vec<f32>,
    pub n2_rstd: Vec<f32>,
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    pub ffn_mid: Vec<f32>,
}

pub struct CtcCache {
    pub input: Vec<f32>,
    pub b: usize,
    pub w: usize,
    pub t: usize,
    pub valid_t: Vec<usize>,
    pub s0_nhwc: Vec<f32>,
    pub s0_rstd: Vec<f32>,
    pub s0_norm: Vec<f32>,
    pub s0_act_nchw: Vec<f32>,
    pub s1_dw_nhwc: Vec<f32>,
    pub s1_pw: Vec<f32>,
    pub s1_rstd: Vec<f32>,
    pub s1_norm: Vec<f32>,
    pub s1_act_nchw: Vec<f32>,
    pub s2_dw_nhwc: Vec<f32>,
    pub s2_pw: Vec<f32>,
    pub s2_rstd: Vec<f32>,
    pub s2_norm: Vec<f32>,
    pub s2_act_nchw: Vec<f32>,
    pub s3_dw_nhwc: Vec<f32>,
    pub s3_pw: Vec<f32>,
    pub s3_rstd: Vec<f32>,
    pub s3_norm: Vec<f32>,
    pub s4_cache: Option<ResBlockCache>,
    pub layers: Vec<LayerCache>,
    pub x_pre_norm_f: Vec<f32>,
    pub nf_out: Vec<f32>,
    pub nf_rstd: Vec<f32>,
    pub z: Vec<f32>,
    pub z_inv_norms: Vec<f32>,
}
