//! Fast CPU (little_gemm AVX2 + Rayon) and optional Vulkan GEMM ops for CTC train & inference.

use half::f16;
use ocr_ffi::{LittleGemm, VkGemm};
use ocr_formats::{BLOCK_Q8, QMAX};
use rayon::prelude::*;
use std::cell::RefCell;

struct GemmScratch {
    wp: Vec<f32>,
    tmp: Vec<f32>,
}

thread_local! {
    static GEMM_SCRATCH: RefCell<GemmScratch> = const { RefCell::new(GemmScratch { wp: Vec::new(), tmp: Vec::new() }) };
}

#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut sum0 = 0.0f32;
    let mut sum1 = 0.0f32;
    let mut sum2 = 0.0f32;
    let mut sum3 = 0.0f32;
    let mut i = 0usize;
    let n = a.len();
    while i + 4 <= n {
        sum0 += a[i] * b[i];
        sum1 += a[i + 1] * b[i + 1];
        sum2 += a[i + 2] * b[i + 2];
        sum3 += a[i + 3] * b[i + 3];
        i += 4;
    }
    let mut s = (sum0 + sum1) + (sum2 + sum3);
    while i < n {
        s += a[i] * b[i];
        i += 1;
    }
    s
}

#[inline]
fn gemm_threads(gemm: &LittleGemm, ops: usize) -> i32 {
    if ops < 262_144 {
        1
    } else {
        let max_t = gemm.max_threads().max(1) as usize;
        let rayon_t = rayon::current_num_threads().max(1);
        rayon_t.min(max_t) as i32
    }
}

/// Row-major `out[m, n] = a[m, k] @ b[n, k]^T`.
pub fn matmul_nt(a: &[f32], b: &[f32], out: &mut [f32], m: usize, n: usize, k: usize) {
    debug_assert_eq!(a.len(), m * k);
    debug_assert_eq!(b.len(), n * k);
    debug_assert_eq!(out.len(), m * n);
    let ops = m * n * k;
    if ops >= 16_384 {
        if let Some(gemm) = LittleGemm::global() {
            let threads = gemm_threads(gemm, ops);
            let packed_len = gemm.f32_packed_floats(n, k);
            let ok = GEMM_SCRATCH.with(|cell| {
                let mut sc = cell.borrow_mut();
                if sc.wp.len() < packed_len {
                    sc.wp.resize(packed_len, 0.0);
                }
                gemm.f32_pack_mt(b, n, k, &mut sc.wp[..packed_len], threads);
                gemm.f32_gemm(a, m, &sc.wp[..packed_len], n, k, out, threads).is_ok()
            });
            if ok {
                return;
            }
        }
    }
    if ops >= 65_536 && m >= 4 {
        out.par_chunks_exact_mut(n).enumerate().for_each(|(i, row)| {
            let ar = &a[i * k..(i + 1) * k];
            for j in 0..n {
                row[j] = dot_f32(ar, &b[j * k..(j + 1) * k]);
            }
        });
    } else {
        for i in 0..m {
            let ar = &a[i * k..(i + 1) * k];
            let row = &mut out[i * n..(i + 1) * n];
            for j in 0..n {
                row[j] = dot_f32(ar, &b[j * k..(j + 1) * k]);
            }
        }
    }
}

/// Row-major `out[m, n] = a[m, k] @ b[n, k]^T` with optional GPU-cached `b`.
pub fn matmul_nt_cached(
    a: &[f32],
    b: &[f32],
    b_vk_slot: Option<usize>,
    out: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
) {
    let ops = m * n * k;
    if let Some(slot) = b_vk_slot {
        if ops >= 8_388_608 && k % 4 == 0 {
            if let Some(vk) = VkGemm::global() {
                if vk.matmul_nt_cached_b(a, slot, out, m, n, k).is_ok() {
                    return;
                }
            }
        }
    }
    matmul_nt(a, b, out, m, n, k);
}

/// Row-major `out[m, n] = a[m, k] @ b[k, n]` with optional GPU-cached `b`.
pub fn matmul_nn_cached(
    a: &[f32],
    b: &[f32],
    b_vk_slot: Option<usize>,
    out: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
) {
    let ops = m * n * k;
    if let Some(slot) = b_vk_slot {
        if ops >= 8_388_608 && k % 4 == 0 && n % 4 == 0 {
            if let Some(vk) = VkGemm::global() {
                if vk.matmul_nn_cached_b(a, slot, out, m, n, k).is_ok() {
                    return;
                }
            }
        }
    }
    matmul_nn(a, b, out, m, n, k);
}

/// Row-major `out[m, n] = a[m, k] @ b[k, n]`.
pub fn matmul_nn(a: &[f32], b: &[f32], out: &mut [f32], m: usize, n: usize, k: usize) {
    debug_assert_eq!(a.len(), m * k);
    debug_assert_eq!(b.len(), k * n);
    debug_assert_eq!(out.len(), m * n);
    let ops = m * n * k;
    if ops >= 16_384 {
        if let Some(gemm) = LittleGemm::global() {
            let threads = gemm_threads(gemm, ops);
            let packed_len = gemm.f32_packed_floats(n, k);
            let ok = GEMM_SCRATCH.with(|cell| {
                let mut sc = cell.borrow_mut();
                if sc.wp.len() < packed_len {
                    sc.wp.resize(packed_len, 0.0);
                }
                gemm.f32_pack_t(b, k, n, &mut sc.wp[..packed_len], threads);
                gemm.f32_gemm(a, m, &sc.wp[..packed_len], n, k, out, threads).is_ok()
            });
            if ok {
                return;
            }
        }
    }
    out.fill(0.0);
    matmul_nn_add(a, b, out, m, n, k);
}

/// Row-major `out[m, n] += a[m, k] @ b[k, n]`.
pub fn matmul_nn_add(a: &[f32], b: &[f32], out: &mut [f32], m: usize, n: usize, k: usize) {
    let ops = m * n * k;
    if ops >= 32_768 {
        if let Some(gemm) = LittleGemm::global() {
            let threads = gemm_threads(gemm, ops);
            let packed_len = gemm.f32_packed_floats(n, k);
            let mn = m * n;
            let ok = GEMM_SCRATCH.with(|cell| {
                let sc = &mut *cell.borrow_mut();
                if sc.wp.len() < packed_len {
                    sc.wp.resize(packed_len, 0.0);
                }
                if sc.tmp.len() < mn {
                    sc.tmp.resize(mn, 0.0);
                }
                gemm.f32_pack_t(b, k, n, &mut sc.wp[..packed_len], threads);
                if gemm.f32_gemm(a, m, &sc.wp[..packed_len], n, k, &mut sc.tmp[..mn], threads).is_ok() {
                    for i in 0..mn {
                        out[i] += sc.tmp[i];
                    }
                    true
                } else {
                    false
                }
            });
            if ok {
                return;
            }
        }
    }
    for i in 0..m {
        let ar = &a[i * k..(i + 1) * k];
        let orow = &mut out[i * n..(i + 1) * n];
        for p in 0..k {
            let av = ar[p];
            if av == 0.0 {
                continue;
            }
            let br = &b[p * n..(p + 1) * n];
            for j in 0..n {
                orow[j] += av * br[j];
            }
        }
    }
}

/// Row-major `out[m, n] += a[k, m]^T @ b[k, n]`.
pub fn matmul_tn_add(a: &[f32], b: &[f32], out: &mut [f32], m: usize, n: usize, k: usize) {
    debug_assert_eq!(a.len(), k * m);
    debug_assert_eq!(b.len(), k * n);
    debug_assert_eq!(out.len(), m * n);
    let ops = m * n * k;
    if ops >= 32_768 {
        if let Some(gemm) = LittleGemm::global() {
            let threads = gemm_threads(gemm, ops);
            let packed_len = gemm.f32_packed_floats(n, k);
            let mn = m * n;
            let ok = GEMM_SCRATCH.with(|cell| {
                let sc = &mut *cell.borrow_mut();
                if sc.wp.len() < packed_len {
                    sc.wp.resize(packed_len, 0.0);
                }
                if sc.tmp.len() < mn + k * m {
                    sc.tmp.resize(mn + k * m, 0.0);
                }
                let (a_t, c_tmp) = sc.tmp.split_at_mut(k * m);
                gemm.f32_transpose(a, k, m, a_t, threads);
                gemm.f32_pack_t(b, k, n, &mut sc.wp[..packed_len], threads);
                if gemm.f32_gemm(a_t, m, &sc.wp[..packed_len], n, k, &mut c_tmp[..mn], threads).is_ok() {
                    for i in 0..mn {
                        out[i] += c_tmp[i];
                    }
                    true
                } else {
                    false
                }
            });
            if ok {
                return;
            }
        }
    }
    for p in 0..k {
        let ar = &a[p * m..(p + 1) * m];
        let br = &b[p * n..(p + 1) * n];
        for i in 0..m {
            let av = ar[i];
            if av == 0.0 {
                continue;
            }
            let orow = &mut out[i * n..(i + 1) * n];
            for j in 0..n {
                orow[j] += av * br[j];
            }
        }
    }
}

/// Quantize a weight matrix `[out_features, in_features]` to block-32 Q8 (matching `ocr-formats`).
pub fn quantize_q8_matrix(w: &[f32], out_features: usize, in_features: usize) -> (Vec<i8>, Vec<u16>) {
    debug_assert_eq!(w.len(), out_features * in_features);
    let n_blocks = in_features.div_ceil(BLOCK_Q8);
    let mut wq = vec![0i8; out_features * in_features];
    let mut ws = vec![0u16; out_features * n_blocks];
    for r in 0..out_features {
        let src = &w[r * in_features..(r + 1) * in_features];
        let dst = &mut wq[r * in_features..(r + 1) * in_features];
        let sc = &mut ws[r * n_blocks..(r + 1) * n_blocks];
        for b in 0..n_blocks {
            let s0 = b * BLOCK_Q8;
            let s1 = (s0 + BLOCK_Q8).min(in_features);
            let mut max_abs = 0.0f32;
            for &v in &src[s0..s1] {
                let av = v.abs();
                if av > max_abs {
                    max_abs = av;
                }
            }
            let scale = if max_abs > 0.0 { max_abs / QMAX } else { 0.0 };
            let scale_f16 = f16::from_f32(scale);
            sc[b] = scale_f16.to_bits();
            let eff_scale = scale_f16.to_f32();
            if eff_scale > 0.0 {
                let inv = 1.0 / eff_scale;
                for (d, &v) in dst[s0..s1].iter_mut().zip(src[s0..s1].iter()) {
                    *d = (v * inv).round().clamp(-127.0, 127.0) as i8;
                }
            }
        }
    }
    (wq, ws)
}

/// Low-RAM Q8 matrix multiply `out[m, n] = x[m, k] @ wq[n, k]^T` (dequantized on the fly).
pub fn q8_matmul_nt(
    x: &[f32],
    m: usize,
    wq: &[i8],
    ws: &[u16],
    n: usize,
    k: usize,
    out: &mut [f32],
) {
    debug_assert_eq!(x.len(), m * k);
    debug_assert_eq!(out.len(), m * n);
    let nb = k.div_ceil(BLOCK_Q8);
    if let Some(gemm) = LittleGemm::global() {
        let threads = gemm_threads(gemm, m * n * k);
        if m == 1 {
            if gemm.q8_gemv(x, wq, ws, n, k, out, threads).is_ok() {
                return;
            }
        } else if gemm.q8_gemm(x, m, wq, ws, n, k, out, threads).is_ok() {
            return;
        }
    }
    for i in 0..m {
        let xr = &x[i * k..(i + 1) * k];
        let orow = &mut out[i * n..(i + 1) * n];
        for j in 0..n {
            let wr = &wq[j * k..(j + 1) * k];
            let sr = &ws[j * nb..(j + 1) * nb];
            let mut acc = 0.0f32;
            for b in 0..nb {
                let s0 = b * BLOCK_Q8;
                let s1 = (s0 + BLOCK_Q8).min(k);
                let scale = f16::from_bits(sr[b]).to_f32();
                let mut bacc = 0.0f32;
                for p in s0..s1 {
                    bacc += xr[p] * (wr[p] as f32);
                }
                acc += bacc * scale;
            }
            orow[j] = acc;
        }
    }
}

/// RMSNorm forward: `x[rows, dim]`, `w[dim]` -> `out[rows, dim]`, returns `rstd[rows]`.
pub fn rmsnorm_fwd(x: &[f32], w: &[f32], rows: usize, dim: usize, eps: f32, out: &mut [f32], rstd: &mut [f32]) {
    if rows >= 256 && rows * dim >= 65_536 {
        let inv_dim = 1.0 / dim as f32;
        out.par_chunks_exact_mut(dim)
            .zip(rstd.par_iter_mut())
            .enumerate()
            .for_each(|(r, (orow, rstd_r))| {
                let xr = &x[r * dim..(r + 1) * dim];
                let mut ss = 0.0f32;
                for &v in xr {
                    ss += v * v;
                }
                let inv = 1.0 / (ss * inv_dim + eps).sqrt();
                *rstd_r = inv;
                for i in 0..dim {
                    orow[i] = xr[i] * inv * w[i];
                }
            });
        return;
    }
    for r in 0..rows {
        let xr = &x[r * dim..(r + 1) * dim];
        let orow = &mut out[r * dim..(r + 1) * dim];
        let mut ss = 0.0f32;
        for &v in xr {
            ss += v * v;
        }
        let inv = 1.0 / (ss / dim as f32 + eps).sqrt();
        rstd[r] = inv;
        for i in 0..dim {
            orow[i] = xr[i] * inv * w[i];
        }
    }
}

/// RMSNorm backward: accumulates `dw[dim]` and writes/adds `dx[rows, dim]`.
pub fn rmsnorm_bwd(
    x: &[f32],
    w: &[f32],
    rstd: &[f32],
    dy: &[f32],
    rows: usize,
    dim: usize,
    dx: &mut [f32],
    dw: &mut [f32],
    add_dx: bool,
) {
    let inv_dim = 1.0 / dim as f32;
    if rows >= 256 && rows * dim >= 65_536 {
        let dw_sum = dx
            .par_chunks_exact_mut(dim)
            .enumerate()
            .fold(
                || vec![0.0f32; dim],
                |mut dw_loc, (r, dxr)| {
                    let xr = &x[r * dim..(r + 1) * dim];
                    let dyr = &dy[r * dim..(r + 1) * dim];
                    let inv = rstd[r];
                    let mut dot = 0.0f32;
                    for i in 0..dim {
                        let xhat = xr[i] * inv;
                        dw_loc[i] += dyr[i] * xhat;
                        dot += dyr[i] * w[i] * xhat;
                    }
                    let coeff = dot * inv_dim;
                    if add_dx {
                        for i in 0..dim {
                            let xhat = xr[i] * inv;
                            dxr[i] += (dyr[i] * w[i] - xhat * coeff) * inv;
                        }
                    } else {
                        for i in 0..dim {
                            let xhat = xr[i] * inv;
                            dxr[i] = (dyr[i] * w[i] - xhat * coeff) * inv;
                        }
                    }
                    dw_loc
                },
            )
            .reduce(
                || vec![0.0f32; dim],
                |mut a, b| {
                    for i in 0..dim {
                        a[i] += b[i];
                    }
                    a
                },
            );
        for i in 0..dim {
            dw[i] += dw_sum[i];
        }
        return;
    }
    for r in 0..rows {
        let xr = &x[r * dim..(r + 1) * dim];
        let dyr = &dy[r * dim..(r + 1) * dim];
        let dxr = &mut dx[r * dim..(r + 1) * dim];
        let inv = rstd[r];
        let mut dot = 0.0f32;
        for i in 0..dim {
            let xhat = xr[i] * inv;
            dw[i] += dyr[i] * xhat;
            dot += dyr[i] * w[i] * xhat;
        }
        let coeff = dot * inv_dim;
        if add_dx {
            for i in 0..dim {
                let xhat = xr[i] * inv;
                dxr[i] += (dyr[i] * w[i] - xhat * coeff) * inv;
            }
        } else {
            for i in 0..dim {
                let xhat = xr[i] * inv;
                dxr[i] = (dyr[i] * w[i] - xhat * coeff) * inv;
            }
        }
    }
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
pub fn silu_grad(x: f32, dy: f32) -> f32 {
    let s = 1.0 / (1.0 + (-x).exp());
    dy * s * (1.0 + x * (1.0 - s))
}

/// Row-wise L2 norm forward: `u[rows, dim]` -> `z[rows, dim]`, returns `inv_norms[rows]`.
pub fn l2_norm_fwd(u: &[f32], rows: usize, dim: usize, eps: f32, z: &mut [f32], inv_norms: &mut [f32]) {
    for r in 0..rows {
        let ur = &u[r * dim..(r + 1) * dim];
        let zr = &mut z[r * dim..(r + 1) * dim];
        let mut ss = 0.0f32;
        for &v in ur {
            ss += v * v;
        }
        let inv = 1.0 / (ss.sqrt().max(eps));
        inv_norms[r] = inv;
        for i in 0..dim {
            zr[i] = ur[i] * inv;
        }
    }
}

/// Row-wise L2 norm backward: `dz[rows, dim]` -> `du[rows, dim]`.
pub fn l2_norm_bwd(z: &[f32], inv_norms: &[f32], dz: &[f32], rows: usize, dim: usize, du: &mut [f32]) {
    for r in 0..rows {
        let zr = &z[r * dim..(r + 1) * dim];
        let dzr = &dz[r * dim..(r + 1) * dim];
        let dur = &mut du[r * dim..(r + 1) * dim];
        let dot = dot_f32(dzr, zr);
        let inv = inv_norms[r];
        for i in 0..dim {
            dur[i] = (dzr[i] - dot * zr[i]) * inv;
        }
    }
}

/// Standard 3x3 conv (stride `(sh, sw)`, pad `(1, 1)`) for NCHW `x[b, cin, h, w]` -> `y[b, cout, oh, ow]`.
#[allow(clippy::too_many_arguments)]
pub fn conv3x3_fwd(
    x: &[f32],
    weight: &[f32],
    bias: &[f32],
    b: usize,
    cin: usize,
    cout: usize,
    h: usize,
    w: usize,
    sh: usize,
    sw: usize,
    y: &mut [f32],
) {
    let oh = h.div_ceil(sh);
    let ow = w.div_ceil(sw);
    debug_assert_eq!(y.len(), b * cout * oh * ow);
    y.par_chunks_exact_mut(cout * oh * ow)
        .enumerate()
        .for_each(|(bi, yb)| {
            let xb = &x[bi * cin * h * w..(bi + 1) * cin * h * w];
            for co in 0..cout {
                let bv = bias[co];
                let yo = &mut yb[co * oh * ow..(co + 1) * oh * ow];
                let wco = &weight[co * cin * 9..(co + 1) * cin * 9];
                for oy in 0..oh {
                    let iy0 = (oy * sh) as isize - 1;
                    for ox in 0..ow {
                        let ix0 = (ox * sw) as isize - 1;
                        let mut acc = bv;
                        for ci in 0..cin {
                            let xci = &xb[ci * h * w..(ci + 1) * h * w];
                            let wci = &wco[ci * 9..(ci + 1) * 9];
                            for ky in 0..3isize {
                                let iy = iy0 + ky;
                                if iy < 0 || iy >= h as isize {
                                    continue;
                                }
                                let row = iy as usize * w;
                                for kx in 0..3isize {
                                    let ix = ix0 + kx;
                                    if ix < 0 || ix >= w as isize {
                                        continue;
                                    }
                                    acc += xci[row + ix as usize] * wci[(ky * 3 + kx) as usize];
                                }
                            }
                        }
                        yo[oy * ow + ox] = acc;
                    }
                }
            }
        });
}

/// Backward for `conv3x3_fwd` (accumulates `dw`, `db`; writes `dx` if `dx.is_some()`).
#[allow(clippy::too_many_arguments)]
pub fn conv3x3_bwd(
    x: &[f32],
    weight: &[f32],
    dy: &[f32],
    b: usize,
    cin: usize,
    cout: usize,
    h: usize,
    w: usize,
    sh: usize,
    sw: usize,
    mut dx: Option<&mut [f32]>,
    dw: &mut [f32],
    db: &mut [f32],
) {
    let oh = h.div_ceil(sh);
    let ow = w.div_ceil(sw);
    if let Some(dx_buf) = dx.as_mut() {
        dx_buf.fill(0.0);
        for bi in 0..b {
            let xb = &x[bi * cin * h * w..(bi + 1) * cin * h * w];
            let dyb = &dy[bi * cout * oh * ow..(bi + 1) * cout * oh * ow];
            for co in 0..cout {
                let dyo = &dyb[co * oh * ow..(co + 1) * oh * ow];
                let dwco = &mut dw[co * cin * 9..(co + 1) * cin * 9];
                let wco = &weight[co * cin * 9..(co + 1) * cin * 9];
                let mut db_acc = 0.0f32;
                for oy in 0..oh {
                    let iy0 = (oy * sh) as isize - 1;
                    for ox in 0..ow {
                        let g = dyo[oy * ow + ox];
                        if g == 0.0 {
                            continue;
                        }
                        db_acc += g;
                        let ix0 = (ox * sw) as isize - 1;
                        for ci in 0..cin {
                            let xci = &xb[ci * h * w..(ci + 1) * h * w];
                            let dwci = &mut dwco[ci * 9..(ci + 1) * 9];
                            let wci = &wco[ci * 9..(ci + 1) * 9];
                            for ky in 0..3isize {
                                let iy = iy0 + ky;
                                if iy < 0 || iy >= h as isize {
                                    continue;
                                }
                                let row = iy as usize * w;
                                for kx in 0..3isize {
                                    let ix = ix0 + kx;
                                    if ix < 0 || ix >= w as isize {
                                        continue;
                                    }
                                    let ki = (ky * 3 + kx) as usize;
                                    let idx = row + ix as usize;
                                    dwci[ki] += g * xci[idx];
                                    dx_buf[bi * cin * h * w + ci * h * w + idx] += g * wci[ki];
                                }
                            }
                        }
                    }
                }
                db[co] += db_acc;
            }
        }
        return;
    }
    // dx is None: parallelize cleanly across output channels (disjoint dw/db slices).
    dw.par_chunks_exact_mut(cin * 9)
        .zip(db.par_iter_mut())
        .enumerate()
        .for_each(|(co, (dwco, db_co))| {
            let mut db_acc = 0.0f32;
            for bi in 0..b {
                let xb = &x[bi * cin * h * w..(bi + 1) * cin * h * w];
                let dyo = &dy[bi * cout * oh * ow + co * oh * ow..bi * cout * oh * ow + (co + 1) * oh * ow];
                for oy in 0..oh {
                    let iy0 = (oy * sh) as isize - 1;
                    for ox in 0..ow {
                        let g = dyo[oy * ow + ox];
                        if g == 0.0 {
                            continue;
                        }
                        db_acc += g;
                        let ix0 = (ox * sw) as isize - 1;
                        for ci in 0..cin {
                            let xci = &xb[ci * h * w..(ci + 1) * h * w];
                            let dwci = &mut dwco[ci * 9..(ci + 1) * 9];
                            for ky in 0..3isize {
                                let iy = iy0 + ky;
                                if iy < 0 || iy >= h as isize {
                                    continue;
                                }
                                let row = iy as usize * w;
                                for kx in 0..3isize {
                                    let ix = ix0 + kx;
                                    if ix < 0 || ix >= w as isize {
                                        continue;
                                    }
                                    dwci[(ky * 3 + kx) as usize] += g * xci[row + ix as usize];
                                }
                            }
                        }
                    }
                }
            }
            *db_co += db_acc;
        });
}

/// Depthwise 3x3 conv (stride `(sh, sw)`, pad `(1, 1)`) for NCHW `x[b, c, h, w]`.
#[allow(clippy::too_many_arguments)]
pub fn dwconv3x3_fwd(
    x: &[f32],
    weight: &[f32],
    bias: &[f32],
    b: usize,
    c: usize,
    h: usize,
    w: usize,
    sh: usize,
    sw: usize,
    y: &mut [f32],
) {
    let oh = h.div_ceil(sh);
    let ow = w.div_ceil(sw);
    debug_assert_eq!(y.len(), b * c * oh * ow);
    y.par_chunks_exact_mut(c * oh * ow)
        .enumerate()
        .for_each(|(bi, yb)| {
            let xb = &x[bi * c * h * w..(bi + 1) * c * h * w];
            for ch in 0..c {
                let bv = bias[ch];
                let xc = &xb[ch * h * w..(ch + 1) * h * w];
                let yc = &mut yb[ch * oh * ow..(ch + 1) * oh * ow];
                let wc = &weight[ch * 9..(ch + 1) * 9];
                for oy in 0..oh {
                    let iy0 = (oy * sh) as isize - 1;
                    for ox in 0..ow {
                        let ix0 = (ox * sw) as isize - 1;
                        let mut acc = bv;
                        for ky in 0..3isize {
                            let iy = iy0 + ky;
                            if iy < 0 || iy >= h as isize {
                                continue;
                            }
                            let row = iy as usize * w;
                            for kx in 0..3isize {
                                let ix = ix0 + kx;
                                if ix < 0 || ix >= w as isize {
                                    continue;
                                }
                                acc += xc[row + ix as usize] * wc[(ky * 3 + kx) as usize];
                            }
                        }
                        yc[oy * ow + ox] = acc;
                    }
                }
            }
        });
}

/// Backward for `dwconv3x3_fwd` (parallelized across batch with thread-local dw/db reduction).
#[allow(clippy::too_many_arguments)]
pub fn dwconv3x3_bwd(
    x: &[f32],
    weight: &[f32],
    dy: &[f32],
    _b: usize,
    c: usize,
    h: usize,
    w: usize,
    sh: usize,
    sw: usize,
    dx: &mut [f32],
    dw: &mut [f32],
    db: &mut [f32],
) {
    let oh = h.div_ceil(sh);
    let ow = w.div_ceil(sw);
    let (dw_sum, db_sum) = dx
        .par_chunks_exact_mut(c * h * w)
        .enumerate()
        .fold(
            || (vec![0.0f32; c * 9], vec![0.0f32; c]),
            |(mut dw_loc, mut db_loc), (bi, dxb)| {
                dxb.fill(0.0);
                let xb = &x[bi * c * h * w..(bi + 1) * c * h * w];
                let dyb = &dy[bi * c * oh * ow..(bi + 1) * c * oh * ow];
                for ch in 0..c {
                    let xc = &xb[ch * h * w..(ch + 1) * h * w];
                    let dyc = &dyb[ch * oh * ow..(ch + 1) * oh * ow];
                    let dxc = &mut dxb[ch * h * w..(ch + 1) * h * w];
                    let wc = &weight[ch * 9..(ch + 1) * 9];
                    let dwc = &mut dw_loc[ch * 9..(ch + 1) * 9];
                    let mut db_acc = 0.0f32;
                    for oy in 0..oh {
                        let iy0 = (oy * sh) as isize - 1;
                        for ox in 0..ow {
                            let g = dyc[oy * ow + ox];
                            if g == 0.0 {
                                continue;
                            }
                            db_acc += g;
                            let ix0 = (ox * sw) as isize - 1;
                            for ky in 0..3isize {
                                let iy = iy0 + ky;
                                if iy < 0 || iy >= h as isize {
                                    continue;
                                }
                                let row = iy as usize * w;
                                for kx in 0..3isize {
                                    let ix = ix0 + kx;
                                    if ix < 0 || ix >= w as isize {
                                        continue;
                                    }
                                    let ki = (ky * 3 + kx) as usize;
                                    let idx = row + ix as usize;
                                    dwc[ki] += g * xc[idx];
                                    dxc[idx] += g * wc[ki];
                                }
                            }
                        }
                    }
                    db_loc[ch] += db_acc;
                }
                (dw_loc, db_loc)
            },
        )
        .reduce(
            || (vec![0.0f32; c * 9], vec![0.0f32; c]),
            |(mut w1, mut b1), (w2, b2)| {
                for i in 0..w1.len() {
                    w1[i] += w2[i];
                }
                for i in 0..b1.len() {
                    b1[i] += b2[i];
                }
                (w1, b1)
            },
        );
    for i in 0..dw.len() {
        dw[i] += dw_sum[i];
    }
    for i in 0..db.len() {
        db[i] += db_sum[i];
    }
}

/// Pointwise 1x1 conv + channel-wise RMSNorm + SiLU fused helper over NCHW `[b, cin, h, w]`.
/// Uses transposed `[b*h*w, cin]` representation so `pw` is a single fast GEMM.
pub fn nchw_to_nhwc(src: &[f32], b: usize, c: usize, hw: usize, dst: &mut [f32]) {
    if b >= 2 && b * c * hw >= 65_536 {
        dst.par_chunks_exact_mut(hw * c)
            .enumerate()
            .for_each(|(bi, db)| {
                let sb = &src[bi * c * hw..(bi + 1) * c * hw];
                for ch in 0..c {
                    let sc = &sb[ch * hw..(ch + 1) * hw];
                    for p in 0..hw {
                        db[p * c + ch] = sc[p];
                    }
                }
            });
        return;
    }
    for bi in 0..b {
        let sb = &src[bi * c * hw..(bi + 1) * c * hw];
        let db = &mut dst[bi * hw * c..(bi + 1) * hw * c];
        for ch in 0..c {
            let sc = &sb[ch * hw..(ch + 1) * hw];
            for p in 0..hw {
                db[p * c + ch] = sc[p];
            }
        }
    }
}

pub fn nhwc_to_nchw(src: &[f32], b: usize, c: usize, hw: usize, dst: &mut [f32]) {
    if b >= 2 && b * c * hw >= 65_536 {
        dst.par_chunks_exact_mut(c * hw)
            .enumerate()
            .for_each(|(bi, db)| {
                let sb = &src[bi * hw * c..(bi + 1) * hw * c];
                for ch in 0..c {
                    let dc = &mut db[ch * hw..(ch + 1) * hw];
                    for p in 0..hw {
                        dc[p] = sb[p * c + ch];
                    }
                }
            });
        return;
    }
    for bi in 0..b {
        let sb = &src[bi * hw * c..(bi + 1) * hw * c];
        let db = &mut dst[bi * c * hw..(bi + 1) * c * hw];
        for ch in 0..c {
            let dc = &mut db[ch * hw..(ch + 1) * hw];
            for p in 0..hw {
                dc[p] = sb[p * c + ch];
            }
        }
    }
}

/// Average pool 2x1 over height on NHWC `[b, 2, w, c]` -> `[b, w, c]`.
pub fn avgpool2x1_nhwc_fwd(x: &[f32], b: usize, w: usize, c: usize, out: &mut [f32]) {
    for bi in 0..b {
        let xb = &x[bi * 2 * w * c..(bi + 1) * 2 * w * c];
        let ob = &mut out[bi * w * c..(bi + 1) * w * c];
        let row0 = &xb[..w * c];
        let row1 = &xb[w * c..2 * w * c];
        for i in 0..w * c {
            ob[i] = 0.5 * (row0[i] + row1[i]);
        }
    }
}

pub fn avgpool2x1_nhwc_bwd(dout: &[f32], b: usize, w: usize, c: usize, dx: &mut [f32]) {
    for bi in 0..b {
        let db = &dout[bi * w * c..(bi + 1) * w * c];
        let xb = &mut dx[bi * 2 * w * c..(bi + 1) * 2 * w * c];
        let (row0, row1) = xb.split_at_mut(w * c);
        for i in 0..w * c {
            let g = 0.5 * db[i];
            row0[i] = g;
            row1[i] = g;
        }
    }
}
