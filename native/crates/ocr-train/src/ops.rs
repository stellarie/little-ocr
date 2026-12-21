use crate::config::QuantMode;
use half::f16;
use ocr_ffi::{LittleGemm, VkGemm};
use ocr_formats::{BLOCK_Q8, BLOCK_T2, QMAX};
use rayon::prelude::*;
use std::cell::RefCell;
use std::sync::atomic::{AtomicU8, Ordering};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComputeDevice {
    Auto = 0,
    Vk = 1,
    Cpu = 2,
}

impl ComputeDevice {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "vk" | "vulkan" | "gpu" => Ok(Self::Vk),
            "cpu" => Ok(Self::Cpu),
            other => Err(format!("Invalid --device '{other}' (expected auto|vk|cpu)")),
        }
    }

    fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Vk,
            2 => Self::Cpu,
            _ => Self::Auto,
        }
    }
}

static COMPUTE_DEVICE: AtomicU8 = AtomicU8::new(ComputeDevice::Auto as u8);

pub fn set_compute_device(dev: ComputeDevice) {
    COMPUTE_DEVICE.store(dev as u8, Ordering::Relaxed);
}

pub fn compute_device() -> ComputeDevice {
    ComputeDevice::from_u8(COMPUTE_DEVICE.load(Ordering::Relaxed))
}

pub fn active_vk_device_name() -> Option<String> {
    if compute_device() == ComputeDevice::Cpu {
        return None;
    }
    VkGemm::global().map(|vk| vk.device_info().device_name())
}

#[inline]
fn use_vk_for_ops(ops: usize) -> bool {
    match compute_device() {
        ComputeDevice::Cpu => false,
        ComputeDevice::Vk => ops >= 16_777_216,
        ComputeDevice::Auto => ops >= 16_777_216,
    }
}

struct GemmScratch {
    wp: Vec<f32>,
    a_t: Vec<f32>,
    tmp: Vec<f32>,
}

impl GemmScratch {
    fn new() -> Self {
        Self {
            wp: Vec::new(),
            a_t: Vec::new(),
            tmp: Vec::new(),
        }
    }
}

thread_local! {
    static GEMM_SCRATCH: RefCell<GemmScratch> = RefCell::new(GemmScratch::new());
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

/// Row-major C[M, N] = A[M, K] @ B[N, K]^T, using a GPU-resident `B` slot when available.
pub fn matmul_nt_cached(
    a: &[f32],
    b: &[f32],
    b_vk_slot: Option<usize>,
    out: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
) {
    debug_assert_eq!(a.len(), m * k);
    debug_assert_eq!(b.len(), n * k);
    debug_assert_eq!(out.len(), m * n);

    let ops = m * n * k;
    if let Some(slot) = b_vk_slot {
        if use_vk_for_ops(ops) && k % 4 == 0 {
            if let Some(vk) = VkGemm::global() {
                if vk.matmul_nt_cached_b(a, slot, out, m, n, k).is_ok() {
                    return;
                }
            }
        }
    }
    matmul_nt(a, b, out, m, n, k);
}

/// Row-major C[M, N] = A[M, K] @ B[K, N], using a GPU-resident `B` slot when available.
pub fn matmul_nn_cached(
    a: &[f32],
    b: &[f32],
    b_vk_slot: Option<usize>,
    out: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
) {
    debug_assert_eq!(a.len(), m * k);
    debug_assert_eq!(b.len(), k * n);
    debug_assert_eq!(out.len(), m * n);

    let ops = m * n * k;
    if let Some(slot) = b_vk_slot {
        if use_vk_for_ops(ops) && k % 4 == 0 && n % 4 == 0 {
            if let Some(vk) = VkGemm::global() {
                if vk.matmul_nn_cached_b(a, slot, out, m, n, k).is_ok() {
                    return;
                }
            }
        }
    }
    matmul_nn(a, b, out, m, n, k);
}

/// Fused linear backward:
///   `dx_out[m, n_in] = dy[m, n_out] @ w[n_out, n_in]`
///   `dw_acc[n_out, n_in] += dy[m, n_out]^T @ x[m, n_in]`
/// Uses a single Vulkan command buffer submit when `w_vk_slot` is resident.
#[allow(clippy::too_many_arguments)]
pub fn linear_backward_cached(
    dy: &[f32],
    w: &[f32],
    w_vk_slot: Option<usize>,
    x: &[f32],
    dx_out: &mut [f32],
    dw_acc: &mut [f32],
    m: usize,
    n_in: usize,
    n_out: usize,
) {
    debug_assert_eq!(dy.len(), m * n_out);
    debug_assert_eq!(w.len(), n_out * n_in);
    debug_assert_eq!(x.len(), m * n_in);
    debug_assert_eq!(dx_out.len(), m * n_in);
    debug_assert_eq!(dw_acc.len(), n_out * n_in);

    let ops = m * n_in * n_out;
    if let Some(slot) = w_vk_slot {
        if use_vk_for_ops(ops) && n_in % 4 == 0 && n_out % 4 == 0 {
            if let Some(vk) = VkGemm::global() {
                let dw_len = n_out * n_in;
                let ok = GEMM_SCRATCH.with(|cell| {
                    let mut sc = cell.borrow_mut();
                    if sc.tmp.len() < dw_len {
                        sc.tmp.resize(dw_len, 0.0);
                    }
                    if vk
                        .matmul_nn_and_tn_cached_b(
                            dy,
                            slot,
                            x,
                            dx_out,
                            &mut sc.tmp[..dw_len],
                            m,
                            n_in,
                            n_out,
                        )
                        .is_ok()
                    {
                        for i in 0..dw_len {
                            dw_acc[i] += sc.tmp[i];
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
    }
    matmul_nn_cached(dy, w, w_vk_slot, dx_out, m, n_in, n_out);
    matmul_tn_add(dy, x, dw_acc, n_out, n_in, m);
}

/// Row-major C[M, N] = A[M, K] @ B[N, K]^T.
pub fn matmul_nt(a: &[f32], b: &[f32], out: &mut [f32], m: usize, n: usize, k: usize) {
    debug_assert_eq!(a.len(), m * k);
    debug_assert_eq!(b.len(), n * k);
    debug_assert_eq!(out.len(), m * n);

    let ops = m * n * k;
    if use_vk_for_ops(ops) && k % 4 == 0 {
        if let Some(vk) = VkGemm::global() {
            if vk.matmul_nt(a, b, out, m, n, k).is_ok() {
                return;
            }
        }
    }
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
        out.par_chunks_exact_mut(n).enumerate().for_each(|(i, out_row)| {
            let a_row = &a[i * k..(i + 1) * k];
            for j in 0..n {
                let b_row = &b[j * k..(j + 1) * k];
                out_row[j] = dot_f32(a_row, b_row);
            }
        });
    } else {
        for i in 0..m {
            let a_row = &a[i * k..(i + 1) * k];
            let out_row = &mut out[i * n..(i + 1) * n];
            for j in 0..n {
                let b_row = &b[j * k..(j + 1) * k];
                out_row[j] = dot_f32(a_row, b_row);
            }
        }
    }
}

/// Row-major C[M, N] = A[M, K] @ B[K, N].
pub fn matmul_nn(a: &[f32], b: &[f32], out: &mut [f32], m: usize, n: usize, k: usize) {
    debug_assert_eq!(a.len(), m * k);
    debug_assert_eq!(b.len(), k * n);
    debug_assert_eq!(out.len(), m * n);

    let ops = m * n * k;
    if use_vk_for_ops(ops) && k % 4 == 0 && n % 4 == 0 {
        if let Some(vk) = VkGemm::global() {
            if vk.matmul_nn(a, b, out, m, n, k).is_ok() {
                return;
            }
        }
    }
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

/// Row-major C[M, N] += A[M, K] @ B[K, N].
pub fn matmul_nn_add(a: &[f32], b: &[f32], out: &mut [f32], m: usize, n: usize, k: usize) {
    debug_assert_eq!(a.len(), m * k);
    debug_assert_eq!(b.len(), k * n);
    debug_assert_eq!(out.len(), m * n);

    let ops = m * n * k;
    if use_vk_for_ops(ops) && k % 4 == 0 && n % 4 == 0 {
        if let Some(vk) = VkGemm::global() {
            let mn = m * n;
            let ok = GEMM_SCRATCH.with(|cell| {
                let mut sc = cell.borrow_mut();
                if sc.tmp.len() < mn {
                    sc.tmp.resize(mn, 0.0);
                }
                if vk.matmul_nn(a, b, &mut sc.tmp[..mn], m, n, k).is_ok() {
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
    if ops >= 32_768 {
        if let Some(gemm) = LittleGemm::global() {
            let threads = gemm_threads(gemm, ops);
            let packed_len = gemm.f32_packed_floats(n, k);
            let mn = m * n;
            let ok = GEMM_SCRATCH.with(|cell| {
                let mut sc = cell.borrow_mut();
                if sc.wp.len() < packed_len {
                    sc.wp.resize(packed_len, 0.0);
                }
                if sc.tmp.len() < mn {
                    sc.tmp.resize(mn, 0.0);
                }
                let GemmScratch { wp, tmp, .. } = &mut *sc;
                gemm.f32_pack_t(b, k, n, &mut wp[..packed_len], threads);
                if gemm
                    .f32_gemm(a, m, &wp[..packed_len], n, k, &mut tmp[..mn], threads)
                    .is_ok()
                {
                    for i in 0..mn {
                        out[i] += tmp[i];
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

    if ops >= 65_536 && m >= 4 {
        out.par_chunks_exact_mut(n).enumerate().for_each(|(i, out_row)| {
            let a_row = &a[i * k..(i + 1) * k];
            for p in 0..k {
                let aval = a_row[p];
                if aval == 0.0 {
                    continue;
                }
                let b_row = &b[p * n..(p + 1) * n];
                for j in 0..n {
                    out_row[j] += aval * b_row[j];
                }
            }
        });
    } else {
        for i in 0..m {
            let a_row = &a[i * k..(i + 1) * k];
            let out_row = &mut out[i * n..(i + 1) * n];
            for p in 0..k {
                let aval = a_row[p];
                if aval == 0.0 {
                    continue;
                }
                let b_row = &b[p * n..(p + 1) * n];
                for j in 0..n {
                    out_row[j] += aval * b_row[j];
                }
            }
        }
    }
}

/// Row-major C[M, N] += A[K, M]^T @ B[K, N].
/// Typically used for weight gradients: dW[out, in] += dY[rows, out]^T @ X[rows, in].
pub fn matmul_tn_add(a: &[f32], b: &[f32], out: &mut [f32], m: usize, n: usize, k: usize) {
    debug_assert_eq!(a.len(), k * m);
    debug_assert_eq!(b.len(), k * n);
    debug_assert_eq!(out.len(), m * n);

    let ops = m * n * k;
    if use_vk_for_ops(ops) && m % 4 == 0 && n % 4 == 0 {
        if let Some(vk) = VkGemm::global() {
            let mn = m * n;
            let ok = GEMM_SCRATCH.with(|cell| {
                let mut sc = cell.borrow_mut();
                if sc.tmp.len() < mn {
                    sc.tmp.resize(mn, 0.0);
                }
                if vk.matmul_tn(a, b, &mut sc.tmp[..mn], m, n, k).is_ok() {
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
    if ops >= 32_768 {
        if let Some(gemm) = LittleGemm::global() {
            let threads = gemm_threads(gemm, ops);
            let packed_len = gemm.f32_packed_floats(n, k);
            let km = k * m;
            let mn = m * n;
            let ok = GEMM_SCRATCH.with(|cell| {
                let mut sc = cell.borrow_mut();
                if sc.a_t.len() < km {
                    sc.a_t.resize(km, 0.0);
                }
                if sc.wp.len() < packed_len {
                    sc.wp.resize(packed_len, 0.0);
                }
                if sc.tmp.len() < mn {
                    sc.tmp.resize(mn, 0.0);
                }
                let GemmScratch { wp, a_t, tmp } = &mut *sc;
                gemm.f32_transpose(a, k, m, &mut a_t[..km], threads);
                gemm.f32_pack_t(b, k, n, &mut wp[..packed_len], threads);
                if gemm
                    .f32_gemm(&a_t[..km], m, &wp[..packed_len], n, k, &mut tmp[..mn], threads)
                    .is_ok()
                {
                    for i in 0..mn {
                        out[i] += tmp[i];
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

    if ops >= 65_536 && m >= 4 {
        out.par_chunks_exact_mut(n).enumerate().for_each(|(i, out_row)| {
            for p in 0..k {
                let aval = a[p * m + i];
                if aval == 0.0 {
                    continue;
                }
                let b_row = &b[p * n..(p + 1) * n];
                for j in 0..n {
                    out_row[j] += aval * b_row[j];
                }
            }
        });
    } else {
        for p in 0..k {
            let a_row = &a[p * m..(p + 1) * m];
            let b_row = &b[p * n..(p + 1) * n];
            for i in 0..m {
                let aval = a_row[i];
                if aval == 0.0 {
                    continue;
                }
                let out_row = &mut out[i * n..(i + 1) * n];
                for j in 0..n {
                    out_row[j] += aval * b_row[j];
                }
            }
        }
    }
}

#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut i = 0;
    while i + 4 <= n {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
        i += 4;
    }
    let mut s = (s0 + s1) + (s2 + s3);
    while i < n {
        s += a[i] * b[i];
        i += 1;
    }
    s
}

/// Quantize-dequantize weight matrix `w[out_features, in_features]` into `wq_buf`
/// for Straight-Through Estimator (STE) forward/backward.
pub fn quantize_dequantize_ste(
    w: &[f32],
    out_features: usize,
    in_features: usize,
    mode: QuantMode,
    wq_buf: &mut [f32],
) {
    let total = out_features * in_features;
    debug_assert!(wq_buf.len() >= total);
    let dst = &mut wq_buf[..total];
    match mode {
        QuantMode::Fp32 => {
            dst.copy_from_slice(w);
        }
        QuantMode::Q8 => {
            for row in 0..out_features {
                let src_row = &w[row * in_features..(row + 1) * in_features];
                let dst_row = &mut dst[row * in_features..(row + 1) * in_features];
                let mut start = 0;
                while start < in_features {
                    let end = (start + BLOCK_Q8).min(in_features);
                    let mut amax = 0.0f32;
                    for j in start..end {
                        amax = amax.max(src_row[j].abs());
                    }
                    let scale = f16::from_f32(amax / QMAX).to_f32();
                    if scale > 0.0 {
                        let inv = 1.0 / scale;
                        for j in start..end {
                            let q = (src_row[j] * inv).round_ties_even().clamp(-QMAX, QMAX);
                            dst_row[j] = q * scale;
                        }
                    } else {
                        for j in start..end {
                            dst_row[j] = 0.0;
                        }
                    }
                    start = end;
                }
            }
        }
        QuantMode::T2 => {
            for row in 0..out_features {
                let src_row = &w[row * in_features..(row + 1) * in_features];
                let dst_row = &mut dst[row * in_features..(row + 1) * in_features];
                let mut start = 0;
                while start < in_features {
                    let end = (start + BLOCK_T2).min(in_features);
                    let count = end - start;
                    let mut sum = 0.0f64;
                    for j in start..end {
                        sum += (src_row[j] as f64).abs();
                    }
                    let scale = f16::from_f32((sum / count as f64) as f32).to_f32();
                    if scale > 0.0 {
                        let inv = 1.0 / scale;
                        for j in start..end {
                            let q = (src_row[j] * inv).round_ties_even().clamp(-1.0, 1.0);
                            dst_row[j] = q * scale;
                        }
                    } else {
                        for j in start..end {
                            dst_row[j] = 0.0;
                        }
                    }
                    start = end;
                }
            }
        }
    }
}

/// RMSNorm forward over `rows` rows of width `dim`.
pub fn rmsnorm_forward(
    x: &[f32],
    w: &[f32],
    eps: f32,
    rows: usize,
    dim: usize,
    out: &mut [f32],
    inv_rms_out: &mut [f32],
) {
    let inv_dim = 1.0 / dim as f32;
    if rows >= 64 {
        out.par_chunks_exact_mut(dim)
            .zip(inv_rms_out.par_iter_mut())
            .enumerate()
            .for_each(|(r, (yr, inv_r))| {
                let xr = &x[r * dim..(r + 1) * dim];
                let mut ss = 0.0f32;
                for &v in xr {
                    ss += v * v;
                }
                let inv_rms = 1.0 / (ss * inv_dim + eps).sqrt();
                *inv_r = inv_rms;
                for j in 0..dim {
                    yr[j] = xr[j] * inv_rms * w[j];
                }
            });
        return;
    }
    for r in 0..rows {
        let xr = &x[r * dim..(r + 1) * dim];
        let yr = &mut out[r * dim..(r + 1) * dim];
        let mut ss = 0.0f32;
        for &v in xr {
            ss += v * v;
        }
        let inv_rms = 1.0 / (ss * inv_dim + eps).sqrt();
        inv_rms_out[r] = inv_rms;
        for j in 0..dim {
            yr[j] = xr[j] * inv_rms * w[j];
        }
    }
}

/// RMSNorm backward: accumulates into `dx` and `dw`.
pub fn rmsnorm_backward_add(
    dy: &[f32],
    x: &[f32],
    w: &[f32],
    inv_rms: &[f32],
    rows: usize,
    dim: usize,
    dx: &mut [f32],
    dw: &mut [f32],
) {
    let inv_dim = 1.0 / dim as f32;
    for r in 0..rows {
        let dyr = &dy[r * dim..(r + 1) * dim];
        let xr = &x[r * dim..(r + 1) * dim];
        let dxr = &mut dx[r * dim..(r + 1) * dim];
        let ir = inv_rms[r];
        let mut dot = 0.0f32;
        for j in 0..dim {
            let u = dyr[j] * w[j];
            dot += u * xr[j];
            dw[j] += dyr[j] * xr[j] * ir;
        }
        let coeff = ir * ir * inv_dim * dot;
        for j in 0..dim {
            let u = dyr[j] * w[j];
            dxr[j] += ir * (u - xr[j] * coeff);
        }
    }
}

/// SwiGLU forward: `gate_up` is `[rows, 2 * ffn]`, `out` is `[rows, ffn]`.
pub fn swiglu_forward(gate_up: &[f32], rows: usize, ffn: usize, out: &mut [f32]) {
    if rows >= 64 {
        out.par_chunks_exact_mut(ffn).enumerate().for_each(|(r, y)| {
            let gu = &gate_up[r * 2 * ffn..(r + 1) * 2 * ffn];
            for j in 0..ffn {
                let g = gu[j];
                let u = gu[ffn + j];
                let s = 1.0 / (1.0 + (-g).exp());
                y[j] = g * s * u;
            }
        });
        return;
    }
    for r in 0..rows {
        let gu = &gate_up[r * 2 * ffn..(r + 1) * 2 * ffn];
        let y = &mut out[r * ffn..(r + 1) * ffn];
        for j in 0..ffn {
            let g = gu[j];
            let u = gu[ffn + j];
            let s = 1.0 / (1.0 + (-g).exp());
            y[j] = g * s * u;
        }
    }
}

/// SwiGLU backward: writes `d_gate_up` `[rows, 2 * ffn]` from `dout` `[rows, ffn]`.
pub fn swiglu_backward(
    dout: &[f32],
    gate_up: &[f32],
    rows: usize,
    ffn: usize,
    d_gate_up: &mut [f32],
) {
    if rows >= 64 {
        d_gate_up
            .par_chunks_exact_mut(2 * ffn)
            .enumerate()
            .for_each(|(r, dgu)| {
                let dy = &dout[r * ffn..(r + 1) * ffn];
                let gu = &gate_up[r * 2 * ffn..(r + 1) * 2 * ffn];
                for j in 0..ffn {
                    let g = gu[j];
                    let u = gu[ffn + j];
                    let s = 1.0 / (1.0 + (-g).exp());
                    let silu = g * s;
                    let d = dy[j];
                    dgu[j] = d * u * s * (1.0 + g * (1.0 - s));
                    dgu[ffn + j] = d * silu;
                }
            });
        return;
    }
    for r in 0..rows {
        let dy = &dout[r * ffn..(r + 1) * ffn];
        let gu = &gate_up[r * 2 * ffn..(r + 1) * 2 * ffn];
        let dgu = &mut d_gate_up[r * 2 * ffn..(r + 1) * 2 * ffn];
        for j in 0..ffn {
            let g = gu[j];
            let u = gu[ffn + j];
            let s = 1.0 / (1.0 + (-g).exp());
            let silu = g * s;
            let d = dy[j];
            dgu[j] = d * u * s * (1.0 + g * (1.0 - s));
            dgu[ffn + j] = d * silu;
        }
    }
}

/// L2-normalize each row of `x[rows, dim]` into `y[rows, dim]`, saving `inv_norm[rows]`.
pub fn l2_norm_forward(
    x: &[f32],
    rows: usize,
    dim: usize,
    y: &mut [f32],
    inv_norm: &mut [f32],
) {
    for r in 0..rows {
        let xr = &x[r * dim..(r + 1) * dim];
        let yr = &mut y[r * dim..(r + 1) * dim];
        let mut ss = 0.0f32;
        for &v in xr {
            ss += v * v;
        }
        let inv = 1.0 / ss.sqrt().max(1e-12);
        inv_norm[r] = inv;
        for j in 0..dim {
            yr[j] = xr[j] * inv;
        }
    }
}

/// L2-normalize backward: writes `dx[rows, dim]` (or accumulates if `accumulate`).
pub fn l2_norm_backward(
    dy: &[f32],
    y: &[f32],
    inv_norm: &[f32],
    rows: usize,
    dim: usize,
    dx: &mut [f32],
    accumulate: bool,
) {
    for r in 0..rows {
        let dyr = &dy[r * dim..(r + 1) * dim];
        let yr = &y[r * dim..(r + 1) * dim];
        let dxr = &mut dx[r * dim..(r + 1) * dim];
        let inv = inv_norm[r];
        let mut dot = 0.0f32;
        for j in 0..dim {
            dot += dyr[j] * yr[j];
        }
        if accumulate {
            for j in 0..dim {
                dxr[j] += inv * (dyr[j] - yr[j] * dot);
            }
        } else {
            for j in 0..dim {
                dxr[j] = inv * (dyr[j] - yr[j] * dot);
            }
        }
    }
}

/// Extract overlapping patches from a batch of `f32` images `[B, img_size * img_size]`
/// into `patches[B, n_patches, ps * ps]`.
pub fn patchify_batch(
    images: &[f32],
    batch: usize,
    img_size: usize,
    patch_size: usize,
    stride: usize,
    padding: usize,
    patches_out: &mut [f32],
) {
    let gs = (img_size + 2 * padding - patch_size) / stride + 1;
    let n_patches = gs * gs;
    let patch_dim = patch_size * patch_size;
    let img_area = img_size * img_size;

    for b in 0..batch {
        let img = &images[b * img_area..(b + 1) * img_area];
        let p_batch = &mut patches_out[b * n_patches * patch_dim..(b + 1) * n_patches * patch_dim];
        for gr in 0..gs {
            for gc in 0..gs {
                let p_idx = gr * gs + gc;
                let dst = &mut p_batch[p_idx * patch_dim..(p_idx + 1) * patch_dim];
                let r0 = (gr * stride) as isize - padding as isize;
                let c0 = (gc * stride) as isize - padding as isize;
                for pr in 0..patch_size {
                    let r = r0 + pr as isize;
                    for pc in 0..patch_size {
                        let c = c0 + pc as isize;
                        dst[pr * patch_size + pc] = if r >= 0
                            && (r as usize) < img_size
                            && c >= 0
                            && (c as usize) < img_size
                        {
                            img[r as usize * img_size + c as usize]
                        } else {
                            0.0
                        };
                    }
                }
            }
        }
    }
}
