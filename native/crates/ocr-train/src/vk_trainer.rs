//! 100% device-resident Vulkan training step for RecogniserV2 backed by `little-vk`.
//!
//! Keeps all model weights, EMA shadow, STE-quantized weights, activations, gradients,
//! and AdamW moments resident in GPU VRAM. Per step, only `[mb, n_patches, pad16(patch_dim)]`
//! patches + `[mb]` labels + `[mb]` use_kl flags are uploaded, and only `[mb]` scalar losses
//! + `[mb]` argmax predictions are read back.

use crate::config::{QuantMode, TrainConfig};
use crate::model::TrainableModel;
use crate::ops::patchify_batch;
use little_vk::host::{VkBuf, VkCmd, VkCtx};
use little_vk::ops::{
    ceil_div, record_attn_mha_bidir_bw_relpos, record_attn_mha_bidir_fwd_relpos,
    record_attn_mha_cls_bw, record_attn_mha_cls_fwd, record_attn_mha_relpos_reduce, record_axpy, record_cosface_kl_fwbw, record_ema_update,
    record_gemm_f32, record_l2norm_bw, record_l2norm_fwd, record_q8_ste_quant, record_swiglu,
    record_swiglu_bw, record_t2_qat_quant, CosFaceKlPush, GemmBwPush, RmsNormPush,
};
use little_vk::optim::{DeviceAdamW, ParamSpec};
use little_vk::shaders::ShaderLib;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

struct SyncVkCtx(VkCtx);
unsafe impl Send for SyncVkCtx {}
unsafe impl Sync for SyncVkCtx {}

static VK_CTX: OnceLock<Result<SyncVkCtx, String>> = OnceLock::new();

pub fn global_vk_ctx() -> Option<&'static VkCtx> {
    VK_CTX
        .get_or_init(|| VkCtx::new(0, 0, true).map(SyncVkCtx))
        .as_ref()
        .ok()
        .map(|s| &s.0)
}

fn find_vk_root() -> Result<PathBuf, String> {
    if let Ok(dir) = std::env::var("LITTLE_VK_DIR") {
        let p = PathBuf::from(dir);
        if p.join("shaders").join("variants.txt").exists() {
            return Ok(p);
        }
    }
    let manifest_rel = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../../little-infer/vulkan");
    if manifest_rel.join("shaders").join("variants.txt").exists() {
        return Ok(manifest_rel);
    }
    if let Ok(cwd) = std::env::current_dir() {
        for rel in [
            "../little-infer/vulkan",
            "../../little-infer/vulkan",
            "little-infer/vulkan",
        ] {
            let p = cwd.join(rel);
            if p.join("shaders").join("variants.txt").exists() {
                return Ok(p);
            }
        }
    }
    Err("Could not locate little-infer/vulkan shader directory (set LITTLE_VK_DIR)".into())
}

#[inline]
fn pad16(x: usize) -> usize {
    (x + 15) & !15
}

#[repr(C)]
#[derive(Clone, Copy)]
struct OcrTokPush {
    b: u32,
    s: u32,
    h: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RmsNormBwDxPush {
    kq: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RmsNormBwDgPush {
    m: u32,
    k: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ArgmaxBatchPush {
    v: u32,
}

fn record_rmsnorm_fwd(
    cmd: &VkCmd<'_>,
    shaders: &mut ShaderLib<'_>,
    x: &VkBuf<'_>,
    g: &VkBuf<'_>,
    o: &VkBuf<'_>,
    dummy: &VkBuf<'_>,
    rows: u32,
    k: u32,
    eps: f32,
) -> Result<(), String> {
    let pipe = shaders.get("rmsnorm")?;
    let kq = k / 4;
    let push = RmsNormPush {
        kq,
        eps,
        kpq: kq,
        pad: 0,
    };
    cmd.dispatch(pipe, &[x, g, o, dummy, dummy, dummy], None, Some(&push), rows, 1, 1)
}

fn record_rmsnorm_bw(
    cmd: &VkCmd<'_>,
    shaders: &mut ShaderLib<'_>,
    x: &VkBuf<'_>,
    g: &VkBuf<'_>,
    dy: &VkBuf<'_>,
    dx: &VkBuf<'_>,
    rinv: &VkBuf<'_>,
    dg_tmp: &VkBuf<'_>,
    dg_accum: &VkBuf<'_>,
    rows: u32,
    k: u32,
    eps: f32,
) -> Result<(), String> {
    let dx_pipe = shaders.get("rmsnorm_bw_dx")?;
    let dx_push = RmsNormBwDxPush { kq: k / 4, eps };
    cmd.dispatch(dx_pipe, &[x, g, dy, dx, rinv], None, Some(&dx_push), rows, 1, 1)?;
    cmd.barrier()?;
    let dg_pipe = shaders.get("rmsnorm_bw_dg")?;
    let dg_push = RmsNormBwDgPush { m: rows, k };
    cmd.dispatch(dg_pipe, &[x, dy, rinv, dg_tmp], None, Some(&dg_push), ceil_div(k, 32), 1, 1)?;
    cmd.barrier()?;
    record_axpy(cmd, shaders, dg_tmp, dg_accum, k, 1.0)
}

fn record_gemm_bw_dx_any(
    cmd: &VkCmd<'_>,
    shaders: &mut ShaderLib<'_>,
    dy: &VkBuf<'_>,
    w: &VkBuf<'_>,
    dx: &VkBuf<'_>,
    m: u32,
    n: u32,
    k: u32,
) -> Result<(), String> {
    let pipe = shaders.get("gemm_bw_dx_b64x64_t8")?;
    let push = GemmBwPush {
        r: m,
        c: k,
        l: n,
        kloop: ceil_div(n, 16),
        lda4: n / 4,
        ldb4: k / 4,
        ldo: k,
        pad_or_scale: 0,
    };
    cmd.dispatch(pipe, &[dy, w, dx], None, Some(&push), ceil_div(k, 64), ceil_div(m, 64), 1)
}

fn record_gemm_bw_dw_any(
    cmd: &VkCmd<'_>,
    shaders: &mut ShaderLib<'_>,
    dy: &VkBuf<'_>,
    x: &VkBuf<'_>,
    dw: &VkBuf<'_>,
    m: u32,
    n: u32,
    k: u32,
    accum: bool,
) -> Result<(), String> {
    let name = if accum {
        "gemm_bw_dw_accum_b64x64_t8"
    } else {
        "gemm_bw_dw_b64x64_t8"
    };
    let pipe = shaders.get(name)?;
    let push = GemmBwPush {
        r: n,
        c: k,
        l: m,
        kloop: ceil_div(m, 16),
        lda4: n / 4,
        ldb4: k / 4,
        ldo: k,
        pad_or_scale: 0,
    };
    cmd.dispatch(pipe, &[dy, x, dw], None, Some(&push), ceil_div(k, 64), ceil_div(n, 64), 1)
}

fn record_ocr_tok_fwd(
    cmd: &VkCmd<'_>,
    shaders: &mut ShaderLib<'_>,
    emb: &VkBuf<'_>,
    cls_tok: &VkBuf<'_>,
    pos_emb: &VkBuf<'_>,
    x0: &VkBuf<'_>,
    b: u32,
    s: u32,
    h: u32,
) -> Result<(), String> {
    let pipe = shaders.get("ocr_tok_fwd")?;
    let push = OcrTokPush { b, s, h, pad: 0 };
    cmd.dispatch(pipe, &[emb, cls_tok, pos_emb, x0], None, Some(&push), ceil_div(b * s * h, 256), 1, 1)
}

fn record_ocr_tok_bw(
    cmd: &VkCmd<'_>,
    shaders: &mut ShaderLib<'_>,
    dx0: &VkBuf<'_>,
    demb: &VkBuf<'_>,
    dpos: &VkBuf<'_>,
    dcls: &VkBuf<'_>,
    b: u32,
    s: u32,
    h: u32,
) -> Result<(), String> {
    let p_emb = shaders.get("ocr_tok_bw_emb")?;
    let push = OcrTokPush { b, s, h, pad: 0 };
    cmd.dispatch(
        p_emb,
        &[dx0, demb],
        None,
        Some(&push),
        ceil_div(b * (s - 1) * h, 256),
        1,
        1,
    )?;
    let p_pos = shaders.get("ocr_tok_bw_pos")?;
    cmd.dispatch(p_pos, &[dx0, dpos, dcls], None, Some(&push), ceil_div(s * h, 256), 1, 1)
}

fn record_cls_extract(
    cmd: &VkCmd<'_>,
    shaders: &mut ShaderLib<'_>,
    src: &VkBuf<'_>,
    dst: &VkBuf<'_>,
    b: u32,
    s: u32,
    h: u32,
) -> Result<(), String> {
    let pipe = shaders.get("ocr_cls_extract")?;
    let push = OcrTokPush { b, s, h, pad: 0 };
    cmd.dispatch(pipe, &[src, dst], None, Some(&push), ceil_div(b * h, 256), 1, 1)
}

fn record_cls_scatter_add(
    cmd: &VkCmd<'_>,
    shaders: &mut ShaderLib<'_>,
    src: &VkBuf<'_>,
    dst: &VkBuf<'_>,
    b: u32,
    s: u32,
    h: u32,
) -> Result<(), String> {
    let pipe = shaders.get("ocr_cls_scatter_add")?;
    let push = OcrTokPush { b, s, h, pad: 0 };
    cmd.dispatch(pipe, &[src, dst], None, Some(&push), ceil_div(b * h, 256), 1, 1)
}

fn record_ste_quant(
    cmd: &VkCmd<'_>,
    shaders: &mut ShaderLib<'_>,
    w: &VkBuf<'_>,
    w_q: &VkBuf<'_>,
    rows: u32,
    cols: u32,
    mode: QuantMode,
) -> Result<(), String> {
    match mode {
        QuantMode::Fp32 => Ok(()),
        QuantMode::Q8 => record_q8_ste_quant(cmd, shaders, w, w_q, rows, cols),
        QuantMode::T2 => record_t2_qat_quant(cmd, shaders, w, w_q, rows, cols),
    }
}

struct VkLayerWeights {
    n1: VkBuf<'static>,
    n2: VkBuf<'static>,
    wq: VkBuf<'static>,
    wk: VkBuf<'static>,
    wv: VkBuf<'static>,
    wout: VkBuf<'static>,
    wgu: VkBuf<'static>,
    wdown: VkBuf<'static>,
    rel_pos_h: VkBuf<'static>,
    rel_pos_w: VkBuf<'static>,
}

struct VkLayerQuant {
    wq: VkBuf<'static>,
    wk: VkBuf<'static>,
    wv: VkBuf<'static>,
    wout: VkBuf<'static>,
    wgu: VkBuf<'static>,
    wdown: VkBuf<'static>,
}

struct VkLayerActs {
    cls_only: bool,
    x_in: VkBuf<'static>,
    xn1: VkBuf<'static>,
    q: VkBuf<'static>,
    k: VkBuf<'static>,
    v: VkBuf<'static>,
    attn_p: VkBuf<'static>,
    attn_ctx: VkBuf<'static>,
    x_mid: VkBuf<'static>,
    xn2: VkBuf<'static>,
    gu: VkBuf<'static>,
    act: VkBuf<'static>,
}

struct VkTeacherActs {
    x_a: VkBuf<'static>,
    x_b: VkBuf<'static>,
    xn: VkBuf<'static>,
    q: VkBuf<'static>,
    k: VkBuf<'static>,
    v: VkBuf<'static>,
    attn_p: VkBuf<'static>,
    attn_ctx: VkBuf<'static>,
    gu: VkBuf<'static>,
    act: VkBuf<'static>,
    x_final_cls: VkBuf<'static>,
    cls_norm: VkBuf<'static>,
    emb: VkBuf<'static>,
    emb_norm: VkBuf<'static>,
    emb_inv_norm: VkBuf<'static>,
    tmp_cls: VkBuf<'static>,
}

struct VkTeacher {
    h: usize,
    nh: usize,
    hd: usize,
    ffn: usize,
    d: usize,
    seq_len: usize,
    n_patches: usize,
    patch_dim_pad: usize,
    grid_size: usize,
    n_layers: usize,
    n_classes: usize,
    eps: f32,
    cos_scale: f32,
    final_cls_only: bool,

    patch_embed_w: VkBuf<'static>,
    cls_tok: VkBuf<'static>,
    pos_emb: VkBuf<'static>,
    layers: Vec<VkLayerWeights>,
    norm_w: VkBuf<'static>,
    embed_proj_w: Option<VkBuf<'static>>,
    proto_norm: VkBuf<'static>,

    acts: VkTeacherActs,
}

#[allow(clippy::too_many_arguments)]
fn record_teacher_fwd(
    cmd: &VkCmd<'_>,
    shaders: &mut ShaderLib<'_>,
    t: &VkTeacher,
    dummy: &VkBuf<'_>,
    patches_pad: &VkBuf<'_>,
    teacher_logits: &VkBuf<'_>,
    mb: u32,
) -> Result<(), String> {
    let h = t.h as u32;
    let ffn = t.ffn as u32;
    let d = t.d as u32;
    let seq = t.seq_len as u32;
    let nh = t.nh as u32;
    let hd = t.hd as u32;
    let nc = t.n_classes as u32;
    let pdim_pad = t.patch_dim_pad as u32;
    let m_seq = mb * seq;
    let n_rows = mb * t.n_patches as u32;
    let attn_scale = 1.0 / (t.hd as f32).sqrt();

    // Reuse x_b as emb_patches scratch (mb_cap * seq * h >= mb_cap * n_patches * h).
    record_gemm_f32(
        cmd,
        shaders,
        &t.patch_embed_w,
        patches_pad,
        &t.acts.x_b,
        dummy,
        n_rows,
        h,
        pdim_pad,
    )?;
    cmd.barrier()?;
    record_ocr_tok_fwd(
        cmd,
        shaders,
        &t.acts.x_b,
        &t.cls_tok,
        &t.pos_emb,
        &t.acts.x_a,
        mb,
        seq,
        h,
    )?;
    cmd.barrier()?;

    for li in 0..t.n_layers {
        let cls_only = t.final_cls_only && li + 1 == t.n_layers;
        let m_out = if cls_only { mb } else { m_seq };
        let lw = &t.layers[li];

        record_rmsnorm_fwd(cmd, shaders, &t.acts.x_a, &lw.n1, &t.acts.xn, dummy, m_seq, h, t.eps)?;
        cmd.barrier()?;

        if cls_only {
            record_cls_extract(cmd, shaders, &t.acts.xn, &t.acts.tmp_cls, mb, seq, h)?;
            cmd.barrier()?;
            record_gemm_f32(cmd, shaders, &lw.wq, &t.acts.tmp_cls, &t.acts.q, dummy, mb, h, h)?;
        } else {
            record_gemm_f32(cmd, shaders, &lw.wq, &t.acts.xn, &t.acts.q, dummy, m_seq, h, h)?;
        }
        record_gemm_f32(cmd, shaders, &lw.wk, &t.acts.xn, &t.acts.k, dummy, m_seq, h, h)?;
        record_gemm_f32(cmd, shaders, &lw.wv, &t.acts.xn, &t.acts.v, dummy, m_seq, h, h)?;
        cmd.barrier()?;

        if cls_only {
            record_attn_mha_cls_fwd(
                cmd,
                shaders,
                &t.acts.q,
                &t.acts.k,
                &t.acts.v,
                &t.acts.attn_ctx,
                &t.acts.attn_p,
                mb,
                seq,
                nh,
                hd,
                attn_scale,
            )?;
        } else {
            record_attn_mha_bidir_fwd_relpos(
                cmd,
                shaders,
                &t.acts.q,
                &t.acts.k,
                &t.acts.v,
                &t.acts.attn_ctx,
                &t.acts.attn_p,
                &lw.rel_pos_h,
                &lw.rel_pos_w,
                mb,
                seq,
                nh,
                hd,
                attn_scale,
                t.grid_size as u32,
            )?;
        }
        cmd.barrier()?;

        record_gemm_f32(cmd, shaders, &lw.wout, &t.acts.attn_ctx, &t.acts.x_b, dummy, m_out, h, h)?;
        cmd.barrier()?;
        if cls_only {
            record_cls_extract(cmd, shaders, &t.acts.x_a, &t.acts.tmp_cls, mb, seq, h)?;
            cmd.barrier()?;
            record_axpy(cmd, shaders, &t.acts.tmp_cls, &t.acts.x_b, mb * h, 1.0)?;
        } else {
            record_axpy(cmd, shaders, &t.acts.x_a, &t.acts.x_b, m_seq * h, 1.0)?;
        }
        cmd.barrier()?;

        record_rmsnorm_fwd(cmd, shaders, &t.acts.x_b, &lw.n2, &t.acts.xn, dummy, m_out, h, t.eps)?;
        cmd.barrier()?;
        record_gemm_f32(cmd, shaders, &lw.wgu, &t.acts.xn, &t.acts.gu, dummy, m_out, 2 * ffn, h)?;
        cmd.barrier()?;
        record_swiglu(cmd, shaders, &t.acts.gu, &t.acts.act, m_out, ffn)?;
        cmd.barrier()?;

        if li + 1 < t.n_layers {
            record_gemm_f32(cmd, shaders, &lw.wdown, &t.acts.act, &t.acts.x_a, dummy, m_seq, h, ffn)?;
            cmd.barrier()?;
            record_axpy(cmd, shaders, &t.acts.x_b, &t.acts.x_a, m_seq * h, 1.0)?;
            cmd.barrier()?;
        } else if cls_only {
            record_gemm_f32(cmd, shaders, &lw.wdown, &t.acts.act, &t.acts.x_final_cls, dummy, mb, h, ffn)?;
            cmd.barrier()?;
            record_axpy(cmd, shaders, &t.acts.x_b, &t.acts.x_final_cls, mb * h, 1.0)?;
            cmd.barrier()?;
        } else {
            record_gemm_f32(cmd, shaders, &lw.wdown, &t.acts.act, &t.acts.x_a, dummy, m_seq, h, ffn)?;
            cmd.barrier()?;
            record_axpy(cmd, shaders, &t.acts.x_b, &t.acts.x_a, m_seq * h, 1.0)?;
            cmd.barrier()?;
            record_cls_extract(cmd, shaders, &t.acts.x_a, &t.acts.x_final_cls, mb, seq, h)?;
            cmd.barrier()?;
        }
    }

    record_rmsnorm_fwd(
        cmd,
        shaders,
        &t.acts.x_final_cls,
        &t.norm_w,
        &t.acts.cls_norm,
        dummy,
        mb,
        h,
        t.eps,
    )?;
    cmd.barrier()?;

    if let Some(ref ep_w) = t.embed_proj_w {
        record_gemm_f32(cmd, shaders, ep_w, &t.acts.cls_norm, &t.acts.emb, dummy, mb, d, h)?;
        cmd.barrier()?;
        record_l2norm_fwd(
            cmd,
            shaders,
            &t.acts.emb,
            &t.acts.emb_norm,
            &t.acts.emb_inv_norm,
            mb,
            d,
            1e-12,
        )?;
    } else {
        record_l2norm_fwd(
            cmd,
            shaders,
            &t.acts.cls_norm,
            &t.acts.emb_norm,
            &t.acts.emb_inv_norm,
            mb,
            d,
            1e-12,
        )?;
    }
    cmd.barrier()?;

    record_gemm_f32(
        cmd,
        shaders,
        &t.proto_norm,
        &t.acts.emb_norm,
        teacher_logits,
        dummy,
        mb,
        nc,
        d,
    )?;
    cmd.barrier()?;

    let sc_pipe = shaders.get("scale")?;
    let sc_push = little_vk::ops::AxpyPush {
        n: mb * nc,
        a: t.cos_scale,
    };
    cmd.dispatch(
        sc_pipe,
        &[teacher_logits],
        None,
        Some(&sc_push),
        ceil_div(mb * nc, 256),
        1,
        1,
    )
}

pub struct VkResidentTrainer {
    ctx: &'static VkCtx,
    shaders: ShaderLib<'static>,
    dummy: VkBuf<'static>,

    // Architecture dims
    mb_cap: usize,
    img_size: usize,
    patch_size: usize,
    stride: usize,
    padding: usize,
    grid_size: usize,
    rel_len: usize,
    n_patches: usize,
    seq_len: usize,
    patch_dim: usize,
    patch_dim_pad: usize,
    h: usize,
    nh: usize,
    hd: usize,
    ffn: usize,
    d: usize,
    n_layers: usize,
    n_classes: usize,
    eps: f32,
    quant_mode: QuantMode,
    cos_scale: f32,
    label_smoothing: f32,
    kl_alpha: f32,
    kl_temp: f32,
    grad_clip: f32,
    ema_decay: f32,

    // Device-resident parameters
    patch_embed_w: VkBuf<'static>, // [h, patch_dim_pad]
    cls_tok: VkBuf<'static>,       // [h]
    pos_emb: VkBuf<'static>,       // [seq_len, h]
    layers: Vec<VkLayerWeights>,
    norm_w: VkBuf<'static>,        // [h]
    embed_proj_w: Option<VkBuf<'static>>, // [d, h]
    prototypes: VkBuf<'static>,    // [n_classes, d]

    // Device-resident STE-quantized linear weights (when quant_mode != Fp32)
    layers_q: Vec<VkLayerQuant>,
    proto_norm: VkBuf<'static>,     // [n_classes, d]
    proto_inv_norm: VkBuf<'static>, // [n_classes]

    // Device-resident gradients (1-to-1 with parameters)
    d_patch_embed_w: VkBuf<'static>,
    d_cls_tok: VkBuf<'static>,
    d_pos_emb: VkBuf<'static>,
    d_layers: Vec<VkLayerWeights>,
    d_norm_w: VkBuf<'static>,
    d_embed_proj_w: Option<VkBuf<'static>>,
    d_prototypes: VkBuf<'static>,
    d_proto_norm: VkBuf<'static>,

    // Optional EMA shadow (1-to-1 with parameters in flat order)
    ema_shadow: Option<Vec<VkBuf<'static>>>,

    // Device-resident optimizer
    adamw: DeviceAdamW<'static>,

    // Device-resident activations & scratch
    patches_pad: VkBuf<'static>, // [mb_cap * n_patches, patch_dim_pad]
    emb_patches: VkBuf<'static>, // [mb_cap * n_patches, h]
    layer_acts: Vec<VkLayerActs>,
    x_final_cls: VkBuf<'static>, // [mb_cap, h]
    cls_norm: VkBuf<'static>,    // [mb_cap, h]
    emb: VkBuf<'static>,         // [mb_cap, d]
    emb_norm: VkBuf<'static>,    // [mb_cap, d]
    emb_inv_norm: VkBuf<'static>, // [mb_cap]
    cos_sim: VkBuf<'static>,     // [mb_cap, n_classes]
    teacher_logits: VkBuf<'static>, // [mb_cap, n_classes]
    labels: VkBuf<'static>,      // [mb_cap] u32
    use_kl: VkBuf<'static>,      // [mb_cap] u32
    loss_buf: VkBuf<'static>,    // [mb_cap] f32
    pred_buf: VkBuf<'static>,    // [mb_cap] u32

    // Backward scratch
    d_cos: VkBuf<'static>,       // [mb_cap, n_classes]
    d_emb_norm: VkBuf<'static>,  // [mb_cap, d]
    d_emb: VkBuf<'static>,       // [mb_cap, d]
    d_cls_norm: VkBuf<'static>,  // [mb_cap, h]
    d_x_cur: VkBuf<'static>,     // [mb_cap * seq_len, h]
    d_x_tmp: VkBuf<'static>,     // [mb_cap * seq_len, h]
    d_x_tmp2: VkBuf<'static>,    // [mb_cap * seq_len, h]
    d_q: VkBuf<'static>,         // [mb_cap * seq_len, h]
    d_k: VkBuf<'static>,         // [mb_cap * seq_len, h]
    d_v: VkBuf<'static>,         // [mb_cap * seq_len, h]
    d_gu: VkBuf<'static>,        // [mb_cap * seq_len, 2 * ffn]
    d_act: VkBuf<'static>,       // [mb_cap * seq_len, ffn]
    d_emb_patches: VkBuf<'static>, // [mb_cap * n_patches, h]
    rinv_tmp: VkBuf<'static>,    // [mb_cap * seq_len]
    dg_tmp: VkBuf<'static>,      // [h]
    d_rel_h_part: VkBuf<'static>, // [mb_cap, nh, rel_len]
    d_rel_w_part: VkBuf<'static>, // [mb_cap, nh, rel_len]

    // Optional frozen device-resident teacher (forward-only)
    teacher: Option<VkTeacher>,

    // Host staging scratch for patchify
    host_patches_raw: Vec<f32>,
    host_patches_pad: Vec<f32>,
    host_zero_kl: Vec<u32>,
    host_ones_kl: Vec<u32>,
}

impl VkResidentTrainer {
    pub fn try_new(model: &TrainableModel, cfg: &TrainConfig, mb_cap: usize) -> Result<Self, String> {
        let h = model.config.hidden;
        let ffn = model.config.ffn;
        let d = model.config.embed_dim;
        let seq = model.seq_len;
        let hd = model.head_dim;
        let n_classes = model.n_classes;

        if h % 16 != 0 || ffn % 16 != 0 || d % 16 != 0 {
            return Err(format!(
                "VkResidentTrainer requires h ({h}), ffn ({ffn}), d ({d}) multiples of 16"
            ));
        }
        if n_classes % 4 != 0 {
            return Err(format!(
                "VkResidentTrainer requires n_classes ({n_classes}) multiple of 4"
            ));
        }
        if seq > 128 || hd > 64 {
            return Err(format!(
                "VkResidentTrainer requires seq_len ({seq}) <= 128 and head_dim ({hd}) <= 64"
            ));
        }

        let ctx = global_vk_ctx().ok_or_else(|| "Vulkan context unavailable".to_string())?;
        let vk_root = find_vk_root()?;
        let shaders = ShaderLib::load(ctx, &vk_root)?;
        let dummy = ctx.alloc_zeros(64, "ocr.dummy")?;

        let patch_dim = model.patch_dim;
        let patch_dim_pad = pad16(patch_dim);
        let grid_size = model.grid_size;
        let rel_len = 2 * grid_size - 1;
        let rel_pos_len = model.config.n_heads * rel_len;
        let n_patches = model.n_patches;
        let n_layers = model.layers.len();

        // Pad patch_embed_w [h, patch_dim] -> [h, patch_dim_pad]
        let mut pe_pad = vec![0.0f32; h * patch_dim_pad];
        for r in 0..h {
            pe_pad[r * patch_dim_pad..r * patch_dim_pad + patch_dim]
                .copy_from_slice(&model.patch_embed_w[r * patch_dim..(r + 1) * patch_dim]);
        }

        let patch_embed_w = ctx.alloc_slice(&pe_pad, "ocr.patch_embed_w")?;
        let cls_tok = ctx.alloc_slice(&model.cls_tok, "ocr.cls_tok")?;
        let pos_emb = ctx.alloc_slice(&model.pos_emb, "ocr.pos_emb")?;

        let mut layers = Vec::with_capacity(n_layers);
        let mut layers_q = Vec::with_capacity(n_layers);
        let mut d_layers = Vec::with_capacity(n_layers);
        for (li, lw) in model.layers.iter().enumerate() {
            let hh = h * h;
            layers.push(VkLayerWeights {
                n1: ctx.alloc_slice(&lw.n1, &format!("ocr.l{li}.n1"))?,
                n2: ctx.alloc_slice(&lw.n2, &format!("ocr.l{li}.n2"))?,
                wq: ctx.alloc_slice(&lw.qkv[0..hh], &format!("ocr.l{li}.wq"))?,
                wk: ctx.alloc_slice(&lw.qkv[hh..2 * hh], &format!("ocr.l{li}.wk"))?,
                wv: ctx.alloc_slice(&lw.qkv[2 * hh..3 * hh], &format!("ocr.l{li}.wv"))?,
                wout: ctx.alloc_slice(&lw.out, &format!("ocr.l{li}.wout"))?,
                wgu: ctx.alloc_slice(&lw.gate_up, &format!("ocr.l{li}.wgu"))?,
                wdown: ctx.alloc_slice(&lw.down, &format!("ocr.l{li}.wdown"))?,
                rel_pos_h: ctx.alloc_slice(&lw.rel_pos_h, &format!("ocr.l{li}.rel_pos_h"))?,
                rel_pos_w: ctx.alloc_slice(&lw.rel_pos_w, &format!("ocr.l{li}.rel_pos_w"))?,
            });
            layers_q.push(VkLayerQuant {
                wq: ctx.alloc_zeros((hh * 4) as u64, &format!("ocr.l{li}.wq_q"))?,
                wk: ctx.alloc_zeros((hh * 4) as u64, &format!("ocr.l{li}.wk_q"))?,
                wv: ctx.alloc_zeros((hh * 4) as u64, &format!("ocr.l{li}.wv_q"))?,
                wout: ctx.alloc_zeros((hh * 4) as u64, &format!("ocr.l{li}.wout_q"))?,
                wgu: ctx.alloc_zeros((2 * ffn * h * 4) as u64, &format!("ocr.l{li}.wgu_q"))?,
                wdown: ctx.alloc_zeros((h * ffn * 4) as u64, &format!("ocr.l{li}.wdown_q"))?,
            });
            d_layers.push(VkLayerWeights {
                n1: ctx.alloc_zeros((h * 4) as u64, &format!("ocr.l{li}.dn1"))?,
                n2: ctx.alloc_zeros((h * 4) as u64, &format!("ocr.l{li}.dn2"))?,
                wq: ctx.alloc_zeros((hh * 4) as u64, &format!("ocr.l{li}.dwq"))?,
                wk: ctx.alloc_zeros((hh * 4) as u64, &format!("ocr.l{li}.dwk"))?,
                wv: ctx.alloc_zeros((hh * 4) as u64, &format!("ocr.l{li}.dwv"))?,
                wout: ctx.alloc_zeros((hh * 4) as u64, &format!("ocr.l{li}.dwout"))?,
                wgu: ctx.alloc_zeros((2 * ffn * h * 4) as u64, &format!("ocr.l{li}.dwgu"))?,
                wdown: ctx.alloc_zeros((h * ffn * 4) as u64, &format!("ocr.l{li}.dwdown"))?,
                rel_pos_h: ctx.alloc_zeros((rel_pos_len * 4) as u64, &format!("ocr.l{li}.drel_h"))?,
                rel_pos_w: ctx.alloc_zeros((rel_pos_len * 4) as u64, &format!("ocr.l{li}.drel_w"))?,
            });
        }

        let norm_w = ctx.alloc_slice(&model.norm_w, "ocr.norm_w")?;
        let embed_proj_w = match &model.embed_proj_w {
            Some(w) => Some(ctx.alloc_slice(w, "ocr.embed_proj_w")?),
            None => None,
        };
        let prototypes = ctx.alloc_slice(&model.prototypes, "ocr.prototypes")?;
        let proto_norm = ctx.alloc_zeros((n_classes * d * 4) as u64, "ocr.proto_norm")?;
        let proto_inv_norm = ctx.alloc_zeros((n_classes * 4) as u64, "ocr.proto_inv_norm")?;

        let d_patch_embed_w = ctx.alloc_zeros((h * patch_dim_pad * 4) as u64, "ocr.d_pe")?;
        let d_cls_tok = ctx.alloc_zeros((h * 4) as u64, "ocr.d_cls")?;
        let d_pos_emb = ctx.alloc_zeros((seq * h * 4) as u64, "ocr.d_pos")?;
        let d_norm_w = ctx.alloc_zeros((h * 4) as u64, "ocr.d_norm_w")?;
        let d_embed_proj_w = if embed_proj_w.is_some() {
            Some(ctx.alloc_zeros((d * h * 4) as u64, "ocr.d_embed_proj_w")?)
        } else {
            None
        };
        let d_prototypes = ctx.alloc_zeros((n_classes * d * 4) as u64, "ocr.d_prototypes")?;
        let d_proto_norm = ctx.alloc_zeros((n_classes * d * 4) as u64, "ocr.d_proto_norm")?;

        // Build ParamSpec list matching param_bufs() order
        let mut specs = Vec::new();
        specs.push(ParamSpec { name: "patch_embed_w".into(), len: (h * patch_dim_pad) as u32, decay: true });
        specs.push(ParamSpec { name: "cls_tok".into(), len: h as u32, decay: false });
        specs.push(ParamSpec { name: "pos_emb".into(), len: (seq * h) as u32, decay: false });
        for li in 0..n_layers {
            specs.push(ParamSpec { name: format!("l{li}.n1"), len: h as u32, decay: false });
            specs.push(ParamSpec { name: format!("l{li}.n2"), len: h as u32, decay: false });
            specs.push(ParamSpec { name: format!("l{li}.wq"), len: (h * h) as u32, decay: true });
            specs.push(ParamSpec { name: format!("l{li}.wk"), len: (h * h) as u32, decay: true });
            specs.push(ParamSpec { name: format!("l{li}.wv"), len: (h * h) as u32, decay: true });
            specs.push(ParamSpec { name: format!("l{li}.wout"), len: (h * h) as u32, decay: true });
            specs.push(ParamSpec { name: format!("l{li}.wgu"), len: (2 * ffn * h) as u32, decay: true });
            specs.push(ParamSpec { name: format!("l{li}.wdown"), len: (h * ffn) as u32, decay: true });
            specs.push(ParamSpec { name: format!("l{li}.rel_pos_h"), len: rel_pos_len as u32, decay: false });
            specs.push(ParamSpec { name: format!("l{li}.rel_pos_w"), len: rel_pos_len as u32, decay: false });
        }
        specs.push(ParamSpec { name: "norm_w".into(), len: h as u32, decay: false });
        if embed_proj_w.is_some() {
            specs.push(ParamSpec { name: "embed_proj_w".into(), len: (d * h) as u32, decay: true });
        }
        specs.push(ParamSpec { name: "prototypes".into(), len: (n_classes * d) as u32, decay: true });

        let adamw = DeviceAdamW::new(
            ctx,
            specs,
            cfg.weight_decay as f64,
            cfg.beta1 as f64,
            cfg.beta2 as f64,
            cfg.adam_eps as f64,
        )?;

        // Optional EMA shadow on device
        let ema_shadow = if cfg.ema_decay > 0.0 {
            let mut sh = Vec::new();
            sh.push(ctx.alloc_slice(&pe_pad, "ema.pe")?);
            sh.push(ctx.alloc_slice(&model.cls_tok, "ema.cls")?);
            sh.push(ctx.alloc_slice(&model.pos_emb, "ema.pos")?);
            for (li, lw) in model.layers.iter().enumerate() {
                let hh = h * h;
                sh.push(ctx.alloc_slice(&lw.n1, &format!("ema.l{li}.n1"))?);
                sh.push(ctx.alloc_slice(&lw.n2, &format!("ema.l{li}.n2"))?);
                sh.push(ctx.alloc_slice(&lw.qkv[0..hh], &format!("ema.l{li}.wq"))?);
                sh.push(ctx.alloc_slice(&lw.qkv[hh..2 * hh], &format!("ema.l{li}.wk"))?);
                sh.push(ctx.alloc_slice(&lw.qkv[2 * hh..3 * hh], &format!("ema.l{li}.wv"))?);
                sh.push(ctx.alloc_slice(&lw.out, &format!("ema.l{li}.wout"))?);
                sh.push(ctx.alloc_slice(&lw.gate_up, &format!("ema.l{li}.wgu"))?);
                sh.push(ctx.alloc_slice(&lw.down, &format!("ema.l{li}.wdown"))?);
                sh.push(ctx.alloc_slice(&lw.rel_pos_h, &format!("ema.l{li}.rel_pos_h"))?);
                sh.push(ctx.alloc_slice(&lw.rel_pos_w, &format!("ema.l{li}.rel_pos_w"))?);
            }
            sh.push(ctx.alloc_slice(&model.norm_w, "ema.norm_w")?);
            if let Some(w) = &model.embed_proj_w {
                sh.push(ctx.alloc_slice(w, "ema.embed_proj_w")?);
            }
            sh.push(ctx.alloc_slice(&model.prototypes, "ema.prototypes")?);
            Some(sh)
        } else {
            None
        };

        // Activations
        let mut layer_acts = Vec::with_capacity(n_layers);
        for li in 0..n_layers {
            let cls_only = model.config.final_cls_only && li + 1 == n_layers;
            let m_out = if cls_only { mb_cap } else { mb_cap * seq };
            let p_len = if cls_only {
                mb_cap * model.config.n_heads * seq
            } else {
                mb_cap * model.config.n_heads * seq * seq
            };
            layer_acts.push(VkLayerActs {
                cls_only,
                x_in: ctx.alloc_zeros((mb_cap * seq * h * 4) as u64, &format!("act.l{li}.x_in"))?,
                xn1: ctx.alloc_zeros((mb_cap * seq * h * 4) as u64, &format!("act.l{li}.xn1"))?,
                q: ctx.alloc_zeros((m_out * h * 4) as u64, &format!("act.l{li}.q"))?,
                k: ctx.alloc_zeros((mb_cap * seq * h * 4) as u64, &format!("act.l{li}.k"))?,
                v: ctx.alloc_zeros((mb_cap * seq * h * 4) as u64, &format!("act.l{li}.v"))?,
                attn_p: ctx.alloc_zeros((p_len * 4) as u64, &format!("act.l{li}.p"))?,
                attn_ctx: ctx.alloc_zeros((m_out * h * 4) as u64, &format!("act.l{li}.ctx"))?,
                x_mid: ctx.alloc_zeros((m_out * h * 4) as u64, &format!("act.l{li}.x_mid"))?,
                xn2: ctx.alloc_zeros((m_out * h * 4) as u64, &format!("act.l{li}.xn2"))?,
                gu: ctx.alloc_zeros((m_out * 2 * ffn * 4) as u64, &format!("act.l{li}.gu"))?,
                act: ctx.alloc_zeros((m_out * ffn * 4) as u64, &format!("act.l{li}.act"))?,
            });
        }

        let patches_pad = ctx.alloc_zeros((mb_cap * n_patches * patch_dim_pad * 4) as u64, "act.patches_pad")?;
        let emb_patches = ctx.alloc_zeros((mb_cap * n_patches * h * 4) as u64, "act.emb_patches")?;
        let x_final_cls = ctx.alloc_zeros((mb_cap * h * 4) as u64, "act.x_final_cls")?;
        let cls_norm = ctx.alloc_zeros((mb_cap * h * 4) as u64, "act.cls_norm")?;
        let emb = ctx.alloc_zeros((mb_cap * d * 4) as u64, "act.emb")?;
        let emb_norm = ctx.alloc_zeros((mb_cap * d * 4) as u64, "act.emb_norm")?;
        let emb_inv_norm = ctx.alloc_zeros((mb_cap * 4) as u64, "act.emb_inv_norm")?;
        let cos_sim = ctx.alloc_zeros((mb_cap * n_classes * 4) as u64, "act.cos_sim")?;
        let teacher_logits = ctx.alloc_zeros((mb_cap * n_classes * 4) as u64, "act.t_logits")?;
        let labels = ctx.alloc_zeros((mb_cap * 4) as u64, "act.labels")?;
        let use_kl = ctx.alloc_zeros((mb_cap * 4) as u64, "act.use_kl")?;
        let loss_buf = ctx.alloc_zeros((mb_cap * 4) as u64, "act.loss")?;
        let pred_buf = ctx.alloc_zeros((mb_cap * 4) as u64, "act.pred")?;

        let d_cos = ctx.alloc_zeros((mb_cap * n_classes * 4) as u64, "bw.d_cos")?;
        let d_emb_norm = ctx.alloc_zeros((mb_cap * d * 4) as u64, "bw.d_emb_norm")?;
        let d_emb = ctx.alloc_zeros((mb_cap * d * 4) as u64, "bw.d_emb")?;
        let d_cls_norm = ctx.alloc_zeros((mb_cap * h * 4) as u64, "bw.d_cls_norm")?;
        let d_x_cur = ctx.alloc_zeros((mb_cap * seq * h * 4) as u64, "bw.d_x_cur")?;
        let d_x_tmp = ctx.alloc_zeros((mb_cap * seq * h * 4) as u64, "bw.d_x_tmp")?;
        let d_x_tmp2 = ctx.alloc_zeros((mb_cap * seq * h * 4) as u64, "bw.d_x_tmp2")?;
        let d_q = ctx.alloc_zeros((mb_cap * seq * h * 4) as u64, "bw.d_q")?;
        let d_k = ctx.alloc_zeros((mb_cap * seq * h * 4) as u64, "bw.d_k")?;
        let d_v = ctx.alloc_zeros((mb_cap * seq * h * 4) as u64, "bw.d_v")?;
        let d_gu = ctx.alloc_zeros((mb_cap * seq * 2 * ffn * 4) as u64, "bw.d_gu")?;
        let d_act = ctx.alloc_zeros((mb_cap * seq * ffn * 4) as u64, "bw.d_act")?;
        let d_emb_patches = ctx.alloc_zeros((mb_cap * n_patches * h * 4) as u64, "bw.d_emb_patches")?;
        let rinv_tmp = ctx.alloc_zeros((mb_cap * seq * 4) as u64, "bw.rinv_tmp")?;
        let dg_tmp = ctx.alloc_zeros((h * 4) as u64, "bw.dg_tmp")?;
        let d_rel_h_part = ctx.alloc_zeros((mb_cap * rel_pos_len * 4) as u64, "bw.d_rel_h_part")?;
        let d_rel_w_part = ctx.alloc_zeros((mb_cap * rel_pos_len * 4) as u64, "bw.d_rel_w_part")?;

        Ok(Self {
            ctx,
            shaders,
            dummy,
            mb_cap,
            img_size: model.config.img_size,
            patch_size: model.config.patch_size,
            stride: model.config.stride,
            padding: model.config.padding,
            grid_size,
            rel_len,
            n_patches,
            seq_len: seq,
            patch_dim,
            patch_dim_pad,
            h,
            nh: model.config.n_heads,
            hd,
            ffn,
            d,
            n_layers,
            n_classes,
            eps: model.config.eps,
            quant_mode: cfg.quant_mode,
            cos_scale: cfg.cos_scale,
            label_smoothing: cfg.label_smoothing,
            kl_alpha: cfg.kl_alpha,
            kl_temp: cfg.kl_temp,
            grad_clip: cfg.grad_clip,
            ema_decay: cfg.ema_decay,
            patch_embed_w,
            cls_tok,
            pos_emb,
            layers,
            norm_w,
            embed_proj_w,
            prototypes,
            layers_q,
            proto_norm,
            proto_inv_norm,
            d_patch_embed_w,
            d_cls_tok,
            d_pos_emb,
            d_layers,
            d_norm_w,
            d_embed_proj_w,
            d_prototypes,
            d_proto_norm,
            ema_shadow,
            adamw,
            patches_pad,
            emb_patches,
            layer_acts,
            x_final_cls,
            cls_norm,
            emb,
            emb_norm,
            emb_inv_norm,
            cos_sim,
            teacher_logits,
            labels,
            use_kl,
            loss_buf,
            pred_buf,
            d_cos,
            d_emb_norm,
            d_emb,
            d_cls_norm,
            d_x_cur,
            d_x_tmp,
            d_x_tmp2,
            d_q,
            d_k,
            d_v,
            d_gu,
            d_act,
            d_emb_patches,
            rinv_tmp,
            dg_tmp,
            d_rel_h_part,
            d_rel_w_part,
            teacher: None,
            host_patches_raw: vec![0.0; mb_cap * n_patches * patch_dim],
            host_patches_pad: vec![0.0; mb_cap * n_patches * patch_dim_pad],
            host_zero_kl: vec![0u32; mb_cap],
            host_ones_kl: vec![1u32; mb_cap],
        })
    }

    pub fn has_teacher(&self) -> bool {
        self.teacher.is_some()
    }

    /// Attach a frozen FP32 teacher model in GPU VRAM for zero-PCIe-roundtrip KL distillation.
    pub fn attach_teacher(&mut self, model: &TrainableModel) -> Result<(), String> {
        let h = model.config.hidden;
        let ffn = model.config.ffn;
        let d = model.config.embed_dim;
        let seq = model.seq_len;
        let hd = model.head_dim;
        let n_classes = model.n_classes;

        if h % 16 != 0 || ffn % 16 != 0 || d % 16 != 0 {
            return Err(format!(
                "VkTeacher requires h ({h}), ffn ({ffn}), d ({d}) multiples of 16"
            ));
        }
        if model.config.img_size != self.img_size
            || model.config.patch_size != self.patch_size
            || model.config.stride != self.stride
            || model.config.padding != self.padding
        {
            return Err("VkTeacher patchify geometry must match student".into());
        }
        if n_classes != self.n_classes {
            return Err(format!(
                "VkTeacher class count ({n_classes}) != student ({})",
                self.n_classes
            ));
        }
        if seq > 128 || hd > 64 {
            return Err(format!(
                "VkTeacher requires seq_len ({seq}) <= 128 and head_dim ({hd}) <= 64"
            ));
        }

        let ctx = self.ctx;
        let patch_dim = model.patch_dim;
        let patch_dim_pad = pad16(patch_dim);
        let grid_size = model.grid_size;
        let n_patches = model.n_patches;
        let n_layers = model.layers.len();
        let nh = model.config.n_heads;

        let mut pe_pad = vec![0.0f32; h * patch_dim_pad];
        for r in 0..h {
            pe_pad[r * patch_dim_pad..r * patch_dim_pad + patch_dim]
                .copy_from_slice(&model.patch_embed_w[r * patch_dim..(r + 1) * patch_dim]);
        }

        let patch_embed_w = ctx.alloc_slice(&pe_pad, "tchr.patch_embed_w")?;
        let cls_tok = ctx.alloc_slice(&model.cls_tok, "tchr.cls_tok")?;
        let pos_emb = ctx.alloc_slice(&model.pos_emb, "tchr.pos_emb")?;

        let mut layers = Vec::with_capacity(n_layers);
        for (li, lw) in model.layers.iter().enumerate() {
            let hh = h * h;
            layers.push(VkLayerWeights {
                n1: ctx.alloc_slice(&lw.n1, &format!("tchr.l{li}.n1"))?,
                n2: ctx.alloc_slice(&lw.n2, &format!("tchr.l{li}.n2"))?,
                wq: ctx.alloc_slice(&lw.qkv[0..hh], &format!("tchr.l{li}.wq"))?,
                wk: ctx.alloc_slice(&lw.qkv[hh..2 * hh], &format!("tchr.l{li}.wk"))?,
                wv: ctx.alloc_slice(&lw.qkv[2 * hh..3 * hh], &format!("tchr.l{li}.wv"))?,
                wout: ctx.alloc_slice(&lw.out, &format!("tchr.l{li}.wout"))?,
                wgu: ctx.alloc_slice(&lw.gate_up, &format!("tchr.l{li}.wgu"))?,
                wdown: ctx.alloc_slice(&lw.down, &format!("tchr.l{li}.wdown"))?,
                rel_pos_h: ctx.alloc_slice(&lw.rel_pos_h, &format!("tchr.l{li}.rel_pos_h"))?,
                rel_pos_w: ctx.alloc_slice(&lw.rel_pos_w, &format!("tchr.l{li}.rel_pos_w"))?,
            });
        }

        let norm_w = ctx.alloc_slice(&model.norm_w, "tchr.norm_w")?;
        let embed_proj_w = match &model.embed_proj_w {
            Some(w) => Some(ctx.alloc_slice(w, "tchr.embed_proj_w")?),
            None => None,
        };
        let proto_raw = ctx.alloc_slice(&model.prototypes, "tchr.proto_raw")?;
        let proto_norm = ctx.alloc_zeros((n_classes * d * 4) as u64, "tchr.proto_norm")?;
        let proto_inv_norm = ctx.alloc_zeros((n_classes * 4) as u64, "tchr.proto_inv_norm")?;
        {
            let prep = ctx.cmd()?;
            prep.begin(false)?;
            record_l2norm_fwd(
                &prep,
                &mut self.shaders,
                &proto_raw,
                &proto_norm,
                &proto_inv_norm,
                n_classes as u32,
                d as u32,
                1e-12,
            )?;
            prep.end()?;
            prep.submit(true)?;
        }

        let mb_cap = self.mb_cap;
        let has_full_attn = n_layers > 1 || !model.config.final_cls_only;
        let p_len = if has_full_attn {
            mb_cap * nh * seq * seq
        } else {
            mb_cap * nh * seq
        };
        let acts = VkTeacherActs {
            x_a: ctx.alloc_zeros((mb_cap * seq * h * 4) as u64, "tchr.act.x_a")?,
            x_b: ctx.alloc_zeros((mb_cap * seq * h * 4) as u64, "tchr.act.x_b")?,
            xn: ctx.alloc_zeros((mb_cap * seq * h * 4) as u64, "tchr.act.xn")?,
            q: ctx.alloc_zeros((mb_cap * seq * h * 4) as u64, "tchr.act.q")?,
            k: ctx.alloc_zeros((mb_cap * seq * h * 4) as u64, "tchr.act.k")?,
            v: ctx.alloc_zeros((mb_cap * seq * h * 4) as u64, "tchr.act.v")?,
            attn_p: ctx.alloc_zeros((p_len * 4) as u64, "tchr.act.p")?,
            attn_ctx: ctx.alloc_zeros((mb_cap * seq * h * 4) as u64, "tchr.act.ctx")?,
            gu: ctx.alloc_zeros((mb_cap * seq * 2 * ffn * 4) as u64, "tchr.act.gu")?,
            act: ctx.alloc_zeros((mb_cap * seq * ffn * 4) as u64, "tchr.act.act")?,
            x_final_cls: ctx.alloc_zeros((mb_cap * h * 4) as u64, "tchr.act.x_final_cls")?,
            cls_norm: ctx.alloc_zeros((mb_cap * h * 4) as u64, "tchr.act.cls_norm")?,
            emb: ctx.alloc_zeros((mb_cap * d * 4) as u64, "tchr.act.emb")?,
            emb_norm: ctx.alloc_zeros((mb_cap * d * 4) as u64, "tchr.act.emb_norm")?,
            emb_inv_norm: ctx.alloc_zeros((mb_cap * 4) as u64, "tchr.act.emb_inv_norm")?,
            tmp_cls: ctx.alloc_zeros((mb_cap * h * 4) as u64, "tchr.act.tmp_cls")?,
        };

        self.teacher = Some(VkTeacher {
            h,
            nh,
            hd,
            ffn,
            d,
            seq_len: seq,
            n_patches,
            patch_dim_pad,
            grid_size,
            n_layers,
            n_classes,
            eps: model.config.eps,
            cos_scale: model.config.cos_scale,
            final_cls_only: model.config.final_cls_only,
            patch_embed_w,
            cls_tok,
            pos_emb,
            layers,
            norm_w,
            embed_proj_w,
            proto_norm,
            acts,
        });
        Ok(())
    }

    pub fn vram_bytes(&self) -> u64 {
        self.ctx.device_bytes()
    }

    /// Execute one full device-resident training step (micro-batching + AdamW + EMA).
    /// Returns `(total_loss_sum, total_correct)`.
    #[allow(clippy::too_many_arguments)]
    pub fn train_step(
        &mut self,
        images: &[f32],
        labels: &[u32],
        use_kl_flags: Option<&[u32]>,
        teacher_logits_host: Option<&[f32]>,
        lr: f32,
        margin: f32,
        quant_frozen: bool,
    ) -> Result<(f32, usize), String> {
        let total_b = labels.len();
        let img_area = self.img_size * self.img_size;
        let h = self.h as u32;
        let ffn = self.ffn as u32;
        let d = self.d as u32;
        let seq = self.seq_len as u32;
        let nh = self.nh as u32;
        let hd = self.hd as u32;
        let attn_scale = 1.0 / (self.hd as f32).sqrt();
        let nc = self.n_classes as u32;
        let pdim_pad = self.patch_dim_pad as u32;

        // 1. Zero all gradient buffers + prepare STE weights & normalized prototypes ONCE per step
        self.d_patch_embed_w.fill(0)?;
        self.d_cls_tok.fill(0)?;
        self.d_pos_emb.fill(0)?;
        for dl in &self.d_layers {
            dl.n1.fill(0)?;
            dl.n2.fill(0)?;
            dl.wq.fill(0)?;
            dl.wk.fill(0)?;
            dl.wv.fill(0)?;
            dl.wout.fill(0)?;
            dl.wgu.fill(0)?;
            dl.wdown.fill(0)?;
        }
        self.d_norm_w.fill(0)?;
        if let Some(ref dep) = self.d_embed_proj_w {
            dep.fill(0)?;
        }
        self.d_prototypes.fill(0)?;
        self.d_proto_norm.fill(0)?;

        {
            let prep = self.ctx.cmd()?;
            prep.begin(false)?;
            if self.quant_mode != QuantMode::Fp32 {
                for li in 0..self.n_layers {
                    let lw = &self.layers[li];
                    let lq = &self.layers_q[li];
                    record_ste_quant(&prep, &mut self.shaders, &lw.wq, &lq.wq, h, h, self.quant_mode)?;
                    record_ste_quant(&prep, &mut self.shaders, &lw.wk, &lq.wk, h, h, self.quant_mode)?;
                    record_ste_quant(&prep, &mut self.shaders, &lw.wv, &lq.wv, h, h, self.quant_mode)?;
                    record_ste_quant(&prep, &mut self.shaders, &lw.wout, &lq.wout, h, h, self.quant_mode)?;
                    record_ste_quant(&prep, &mut self.shaders, &lw.wgu, &lq.wgu, 2 * ffn, h, self.quant_mode)?;
                    record_ste_quant(&prep, &mut self.shaders, &lw.wdown, &lq.wdown, h, ffn, self.quant_mode)?;
                }
            }
            record_l2norm_fwd(
                &prep,
                &mut self.shaders,
                &self.prototypes,
                &self.proto_norm,
                &self.proto_inv_norm,
                nc,
                d,
                1e-12,
            )?;
            prep.end()?;
            prep.submit(true)?;
        }

        // 2. Micro-batch forward + backward loop
        let mut total_loss = 0.0f32;
        let mut total_correct = 0usize;
        let mut start = 0usize;
        let mut first_mb = true;

        while start < total_b {
            let end = (start + self.mb_cap).min(total_b);
            let cur_mb = end - start;
            let mb = cur_mb as u32;
            let m_seq = mb * seq;

            // Patchify on CPU + pad to patch_dim_pad and upload
            patchify_batch(
                &images[start * img_area..end * img_area],
                cur_mb,
                self.img_size,
                self.patch_size,
                self.stride,
                self.padding,
                &mut self.host_patches_raw[..cur_mb * self.n_patches * self.patch_dim],
            );
            let n_rows = cur_mb * self.n_patches;
            if self.patch_dim == self.patch_dim_pad {
                self.patches_pad.write_slice(0, &self.host_patches_raw[..n_rows * self.patch_dim])?;
            } else {
                for r in 0..n_rows {
                    let src = &self.host_patches_raw[r * self.patch_dim..(r + 1) * self.patch_dim];
                    let dst = &mut self.host_patches_pad[r * self.patch_dim_pad..(r + 1) * self.patch_dim_pad];
                    dst[..self.patch_dim].copy_from_slice(src);
                    dst[self.patch_dim..].fill(0.0);
                }
                self.patches_pad.write_slice(0, &self.host_patches_pad[..n_rows * self.patch_dim_pad])?;
            }

            let use_vk_teacher = self.teacher.is_some() && teacher_logits_host.is_none();
            let kl_active = teacher_logits_host.is_some() || use_vk_teacher;

            self.labels.write_slice(0, &labels[start..end])?;
            if let Some(flags) = use_kl_flags {
                self.use_kl.write_slice(0, &flags[start..end])?;
            } else if kl_active {
                self.use_kl.write_slice(0, &self.host_ones_kl[..cur_mb])?;
            } else {
                self.use_kl.write_slice(0, &self.host_zero_kl[..cur_mb])?;
            }
            if let Some(t_logits) = teacher_logits_host {
                self.teacher_logits
                    .write_slice(0, &t_logits[start * self.n_classes..end * self.n_classes])?;
            }

            let cmd = self.ctx.cmd()?;
            cmd.begin(false)?;

            // --- FORWARD ---
            // Patch embed: [mb * n_patches, patch_dim_pad] @ [h, patch_dim_pad]^T -> emb_patches
            record_gemm_f32(
                &cmd,
                &mut self.shaders,
                &self.patch_embed_w,
                &self.patches_pad,
                &self.emb_patches,
                &self.dummy,
                n_rows as u32,
                h,
                pdim_pad,
            )?;
            cmd.barrier()?;
            record_ocr_tok_fwd(
                &cmd,
                &mut self.shaders,
                &self.emb_patches,
                &self.cls_tok,
                &self.pos_emb,
                &self.layer_acts[0].x_in,
                mb,
                seq,
                h,
            )?;
            cmd.barrier()?;

            // Transformer layers
            for li in 0..self.n_layers {
                let cls_only = self.layer_acts[li].cls_only;
                let m_out = if cls_only { mb } else { m_seq };
                let lw = &self.layers[li];
                let (wq, wk, wv, wout, wgu, wdown) = if self.quant_mode != QuantMode::Fp32 {
                    let lq = &self.layers_q[li];
                    (&lq.wq, &lq.wk, &lq.wv, &lq.wout, &lq.wgu, &lq.wdown)
                } else {
                    (&lw.wq, &lw.wk, &lw.wv, &lw.wout, &lw.wgu, &lw.wdown)
                };

                // RMSNorm 1
                record_rmsnorm_fwd(
                    &cmd,
                    &mut self.shaders,
                    &self.layer_acts[li].x_in,
                    &lw.n1,
                    &self.layer_acts[li].xn1,
                    &self.dummy,
                    m_seq,
                    h,
                    self.eps,
                )?;
                cmd.barrier()?;

                // Q, K, V projections
                if cls_only {
                    record_cls_extract(
                        &cmd,
                        &mut self.shaders,
                        &self.layer_acts[li].xn1,
                        &self.d_x_tmp, // temp buffer for xn1_cls [mb, h]
                        mb,
                        seq,
                        h,
                    )?;
                    cmd.barrier()?;
                    record_gemm_f32(&cmd, &mut self.shaders, wq, &self.d_x_tmp, &self.layer_acts[li].q, &self.dummy, mb, h, h)?;
                } else {
                    record_gemm_f32(&cmd, &mut self.shaders, wq, &self.layer_acts[li].xn1, &self.layer_acts[li].q, &self.dummy, m_seq, h, h)?;
                }
                record_gemm_f32(&cmd, &mut self.shaders, wk, &self.layer_acts[li].xn1, &self.layer_acts[li].k, &self.dummy, m_seq, h, h)?;
                record_gemm_f32(&cmd, &mut self.shaders, wv, &self.layer_acts[li].xn1, &self.layer_acts[li].v, &self.dummy, m_seq, h, h)?;
                cmd.barrier()?;

                // Attention
                if cls_only {
                    record_attn_mha_cls_fwd(
                        &cmd,
                        &mut self.shaders,
                        &self.layer_acts[li].q,
                        &self.layer_acts[li].k,
                        &self.layer_acts[li].v,
                        &self.layer_acts[li].attn_ctx,
                        &self.layer_acts[li].attn_p,
                        mb,
                        seq,
                        nh,
                        hd,
                        attn_scale,
                    )?;
                } else {
                    record_attn_mha_bidir_fwd_relpos(
                        &cmd,
                        &mut self.shaders,
                        &self.layer_acts[li].q,
                        &self.layer_acts[li].k,
                        &self.layer_acts[li].v,
                        &self.layer_acts[li].attn_ctx,
                        &self.layer_acts[li].attn_p,
                        &self.layers[li].rel_pos_h,
                        &self.layers[li].rel_pos_w,
                        mb,
                        seq,
                        nh,
                        hd,
                        attn_scale,
                        self.grid_size as u32,
                    )?;
                }
                cmd.barrier()?;

                // Out projection + residual 1 -> x_mid
                record_gemm_f32(
                    &cmd,
                    &mut self.shaders,
                    wout,
                    &self.layer_acts[li].attn_ctx,
                    &self.layer_acts[li].x_mid,
                    &self.dummy,
                    m_out,
                    h,
                    h,
                )?;
                cmd.barrier()?;
                if cls_only {
                    record_cls_extract(&cmd, &mut self.shaders, &self.layer_acts[li].x_in, &self.d_x_tmp, mb, seq, h)?;
                    cmd.barrier()?;
                    record_axpy(&cmd, &mut self.shaders, &self.d_x_tmp, &self.layer_acts[li].x_mid, mb * h, 1.0)?;
                } else {
                    record_axpy(&cmd, &mut self.shaders, &self.layer_acts[li].x_in, &self.layer_acts[li].x_mid, m_seq * h, 1.0)?;
                }
                cmd.barrier()?;

                // RMSNorm 2
                record_rmsnorm_fwd(
                    &cmd,
                    &mut self.shaders,
                    &self.layer_acts[li].x_mid,
                    &lw.n2,
                    &self.layer_acts[li].xn2,
                    &self.dummy,
                    m_out,
                    h,
                    self.eps,
                )?;
                cmd.barrier()?;

                // FFN (SwiGLU) + residual 2 -> next layer x_in or x_final_cls
                record_gemm_f32(&cmd, &mut self.shaders, wgu, &self.layer_acts[li].xn2, &self.layer_acts[li].gu, &self.dummy, m_out, 2 * ffn, h)?;
                cmd.barrier()?;
                record_swiglu(&cmd, &mut self.shaders, &self.layer_acts[li].gu, &self.layer_acts[li].act, m_out, ffn)?;
                cmd.barrier()?;

                if li + 1 < self.n_layers {
                    record_gemm_f32(&cmd, &mut self.shaders, wdown, &self.layer_acts[li].act, &self.layer_acts[li + 1].x_in, &self.dummy, m_seq, h, ffn)?;
                    cmd.barrier()?;
                    record_axpy(&cmd, &mut self.shaders, &self.layer_acts[li].x_mid, &self.layer_acts[li + 1].x_in, m_seq * h, 1.0)?;
                    cmd.barrier()?;
                } else if cls_only {
                    record_gemm_f32(&cmd, &mut self.shaders, wdown, &self.layer_acts[li].act, &self.x_final_cls, &self.dummy, mb, h, ffn)?;
                    cmd.barrier()?;
                    record_axpy(&cmd, &mut self.shaders, &self.layer_acts[li].x_mid, &self.x_final_cls, mb * h, 1.0)?;
                    cmd.barrier()?;
                } else {
                    record_gemm_f32(&cmd, &mut self.shaders, wdown, &self.layer_acts[li].act, &self.d_x_tmp, &self.dummy, m_seq, h, ffn)?;
                    cmd.barrier()?;
                    record_axpy(&cmd, &mut self.shaders, &self.layer_acts[li].x_mid, &self.d_x_tmp, m_seq * h, 1.0)?;
                    cmd.barrier()?;
                    record_cls_extract(&cmd, &mut self.shaders, &self.d_x_tmp, &self.x_final_cls, mb, seq, h)?;
                    cmd.barrier()?;
                }
            }

            // Final RMSNorm + optional embed_proj + L2Norm
            record_rmsnorm_fwd(
                &cmd,
                &mut self.shaders,
                &self.x_final_cls,
                &self.norm_w,
                &self.cls_norm,
                &self.dummy,
                mb,
                h,
                self.eps,
            )?;
            cmd.barrier()?;

            if let Some(ref ep_w) = self.embed_proj_w {
                record_gemm_f32(&cmd, &mut self.shaders, ep_w, &self.cls_norm, &self.emb, &self.dummy, mb, d, h)?;
                cmd.barrier()?;
                record_l2norm_fwd(&cmd, &mut self.shaders, &self.emb, &self.emb_norm, &self.emb_inv_norm, mb, d, 1e-12)?;
            } else {
                record_l2norm_fwd(&cmd, &mut self.shaders, &self.cls_norm, &self.emb_norm, &self.emb_inv_norm, mb, d, 1e-12)?;
            }
            cmd.barrier()?;

            if use_vk_teacher {
                if let Some(ref teacher) = self.teacher {
                    record_teacher_fwd(
                        &cmd,
                        &mut self.shaders,
                        teacher,
                        &self.dummy,
                        &self.patches_pad,
                        &self.teacher_logits,
                        mb,
                    )?;
                    cmd.barrier()?;
                }
            }

            // CosFace logits + argmax + loss/grad
            record_gemm_f32(&cmd, &mut self.shaders, &self.proto_norm, &self.emb_norm, &self.cos_sim, &self.dummy, mb, nc, d)?;
            cmd.barrier()?;

            {
                let argmax_pipe = self.shaders.get("argmax_batch")?;
                let push = ArgmaxBatchPush { v: nc };
                cmd.dispatch(argmax_pipe, &[&self.cos_sim, &self.pred_buf], None, Some(&push), mb, 1, 1)?;
            }

            let cf_push = CosFaceKlPush {
                b: mb,
                c: nc,
                total_batch: total_b as u32,
                s: self.cos_scale,
                margin,
                smooth: self.label_smoothing,
                kl_alpha: if kl_active { self.kl_alpha } else { 0.0 },
                kl_temp: self.kl_temp,
            };
            record_cosface_kl_fwbw(
                &cmd,
                &mut self.shaders,
                &self.cos_sim,
                &self.teacher_logits,
                &self.labels,
                &self.use_kl,
                &self.d_cos,
                &self.loss_buf,
                cf_push,
            )?;
            cmd.barrier()?;

            // --- BACKWARD ---
            let accum = !first_mb;
            record_gemm_bw_dx_any(&cmd, &mut self.shaders, &self.d_cos, &self.proto_norm, &self.d_emb_norm, mb, nc, d)?;
            record_gemm_bw_dw_any(&cmd, &mut self.shaders, &self.d_cos, &self.emb_norm, &self.d_proto_norm, mb, nc, d, accum)?;
            cmd.barrier()?;

            if let Some(ref ep_w) = self.embed_proj_w {
                record_l2norm_bw(&cmd, &mut self.shaders, &self.d_emb_norm, &self.emb_norm, &self.emb_inv_norm, &self.d_emb, mb, d)?;
                cmd.barrier()?;
                record_gemm_bw_dx_any(&cmd, &mut self.shaders, &self.d_emb, ep_w, &self.d_cls_norm, mb, d, h)?;
                if let Some(ref d_ep) = self.d_embed_proj_w {
                    record_gemm_bw_dw_any(&cmd, &mut self.shaders, &self.d_emb, &self.cls_norm, d_ep, mb, d, h, accum)?;
                }
                cmd.barrier()?;
            } else {
                record_l2norm_bw(&cmd, &mut self.shaders, &self.d_emb_norm, &self.emb_norm, &self.emb_inv_norm, &self.d_cls_norm, mb, d)?;
                cmd.barrier()?;
            }

            // Final RMSNorm backward -> d_x_cur [mb, h] (if last layer cls_only) or scattered to [mb * seq, h]
            let last_cls_only = self.layer_acts[self.n_layers - 1].cls_only;
            if last_cls_only {
                record_rmsnorm_bw(
                    &cmd,
                    &mut self.shaders,
                    &self.x_final_cls,
                    &self.norm_w,
                    &self.d_cls_norm,
                    &self.d_x_cur,
                    &self.rinv_tmp,
                    &self.dg_tmp,
                    &self.d_norm_w,
                    mb,
                    h,
                    self.eps,
                )?;
            } else {
                record_rmsnorm_bw(
                    &cmd,
                    &mut self.shaders,
                    &self.x_final_cls,
                    &self.norm_w,
                    &self.d_cls_norm,
                    &self.d_x_tmp,
                    &self.rinv_tmp,
                    &self.dg_tmp,
                    &self.d_norm_w,
                    mb,
                    h,
                    self.eps,
                )?;
                cmd.barrier()?;
                // Zero d_x_cur via scale 0.0 then scatter_add
                let sc_pipe = self.shaders.get("scale")?;
                let sc_push = little_vk::ops::AxpyPush { n: m_seq * h, a: 0.0 };
                cmd.dispatch(sc_pipe, &[&self.d_x_cur], None, Some(&sc_push), ceil_div(m_seq * h, 256), 1, 1)?;
                cmd.barrier()?;
                record_cls_scatter_add(&cmd, &mut self.shaders, &self.d_x_tmp, &self.d_x_cur, mb, seq, h)?;
            }
            cmd.barrier()?;

            // Transformer layers backward
            for li in (0..self.n_layers).rev() {
                let cls_only = self.layer_acts[li].cls_only;
                let m_out = if cls_only { mb } else { m_seq };
                let lw = &self.layers[li];
                let dl = &self.d_layers[li];
                let (wq, wk, wv, wout, wgu, wdown) = if self.quant_mode != QuantMode::Fp32 {
                    let lq = &self.layers_q[li];
                    (&lq.wq, &lq.wk, &lq.wv, &lq.wout, &lq.wgu, &lq.wdown)
                } else {
                    (&lw.wq, &lw.wk, &lw.wv, &lw.wout, &lw.wgu, &lw.wdown)
                };

                // FFN backward: d_x_cur is d_x_out [m_out, h]
                record_gemm_bw_dw_any(&cmd, &mut self.shaders, &self.d_x_cur, &self.layer_acts[li].act, &dl.wdown, m_out, h, ffn, accum)?;
                record_gemm_bw_dx_any(&cmd, &mut self.shaders, &self.d_x_cur, wdown, &self.d_act, m_out, h, ffn)?;
                cmd.barrier()?;
                record_swiglu_bw(&cmd, &mut self.shaders, &self.layer_acts[li].gu, &self.d_act, &self.d_gu, m_out, ffn)?;
                cmd.barrier()?;
                record_gemm_bw_dw_any(&cmd, &mut self.shaders, &self.d_gu, &self.layer_acts[li].xn2, &dl.wgu, m_out, 2 * ffn, h, accum)?;
                record_gemm_bw_dx_any(&cmd, &mut self.shaders, &self.d_gu, wgu, &self.d_x_tmp, m_out, 2 * ffn, h)?;
                cmd.barrier()?;

                // RMSNorm 2 backward -> d_x_tmp2, then residual add into d_x_cur (= d_x_mid)
                record_rmsnorm_bw(
                    &cmd,
                    &mut self.shaders,
                    &self.layer_acts[li].x_mid,
                    &lw.n2,
                    &self.d_x_tmp,
                    &self.d_x_tmp2,
                    &self.rinv_tmp,
                    &self.dg_tmp,
                    &dl.n2,
                    m_out,
                    h,
                    self.eps,
                )?;
                cmd.barrier()?;
                record_axpy(&cmd, &mut self.shaders, &self.d_x_tmp2, &self.d_x_cur, m_out * h, 1.0)?;
                cmd.barrier()?;

                // Out projection backward: d_x_cur is d_x_mid [m_out, h]
                record_gemm_bw_dw_any(&cmd, &mut self.shaders, &self.d_x_cur, &self.layer_acts[li].attn_ctx, &dl.wout, m_out, h, h, accum)?;
                record_gemm_bw_dx_any(&cmd, &mut self.shaders, &self.d_x_cur, wout, &self.d_x_tmp, m_out, h, h)?;
                cmd.barrier()?;

                // Attention backward: d_x_tmp is d_attn_ctx [m_out, h]
                if cls_only {
                    record_attn_mha_cls_bw(
                        &cmd,
                        &mut self.shaders,
                        &self.layer_acts[li].q,
                        &self.layer_acts[li].k,
                        &self.layer_acts[li].v,
                        &self.layer_acts[li].attn_p,
                        &self.d_x_tmp,
                        &self.d_q,
                        &self.d_k,
                        &self.d_v,
                        mb,
                        seq,
                        nh,
                        hd,
                        attn_scale,
                    )?;
                } else {
                    record_attn_mha_bidir_bw_relpos(
                        &cmd,
                        &mut self.shaders,
                        &self.layer_acts[li].q,
                        &self.layer_acts[li].k,
                        &self.layer_acts[li].v,
                        &self.layer_acts[li].attn_p,
                        &self.d_x_tmp,
                        &self.d_q,
                        &self.d_k,
                        &self.d_v,
                        &self.d_rel_h_part,
                        &self.d_rel_w_part,
                        mb,
                        seq,
                        nh,
                        hd,
                        attn_scale,
                        self.grid_size as u32,
                    )?;
                    cmd.barrier()?;
                    record_attn_mha_relpos_reduce(
                        &cmd,
                        &mut self.shaders,
                        &self.d_rel_h_part,
                        &self.d_rel_w_part,
                        &dl.rel_pos_h,
                        &dl.rel_pos_w,
                        mb,
                        nh,
                        self.rel_len as u32,
                        accum,
                    )?;
                }
                cmd.barrier()?;

                // Q, K, V backward -> d_xn1 in d_x_tmp [m_seq, h]
                record_gemm_bw_dw_any(&cmd, &mut self.shaders, &self.d_k, &self.layer_acts[li].xn1, &dl.wk, m_seq, h, h, accum)?;
                record_gemm_bw_dw_any(&cmd, &mut self.shaders, &self.d_v, &self.layer_acts[li].xn1, &dl.wv, m_seq, h, h, accum)?;
                record_gemm_bw_dx_any(&cmd, &mut self.shaders, &self.d_k, wk, &self.d_x_tmp, m_seq, h, h)?;
                record_gemm_bw_dx_any(&cmd, &mut self.shaders, &self.d_v, wv, &self.d_x_tmp2, m_seq, h, h)?;
                cmd.barrier()?;
                record_axpy(&cmd, &mut self.shaders, &self.d_x_tmp2, &self.d_x_tmp, m_seq * h, 1.0)?;
                cmd.barrier()?;

                if cls_only {
                    record_cls_extract(&cmd, &mut self.shaders, &self.layer_acts[li].xn1, &self.d_x_tmp2, mb, seq, h)?;
                    cmd.barrier()?;
                    record_gemm_bw_dw_any(&cmd, &mut self.shaders, &self.d_q, &self.d_x_tmp2, &dl.wq, mb, h, h, accum)?;
                    record_gemm_bw_dx_any(&cmd, &mut self.shaders, &self.d_q, wq, &self.d_x_tmp2, mb, h, h)?;
                    cmd.barrier()?;
                    record_cls_scatter_add(&cmd, &mut self.shaders, &self.d_x_tmp2, &self.d_x_tmp, mb, seq, h)?;
                } else {
                    record_gemm_bw_dw_any(&cmd, &mut self.shaders, &self.d_q, &self.layer_acts[li].xn1, &dl.wq, m_seq, h, h, accum)?;
                    record_gemm_bw_dx_any(&cmd, &mut self.shaders, &self.d_q, wq, &self.d_x_tmp2, m_seq, h, h)?;
                    cmd.barrier()?;
                    record_axpy(&cmd, &mut self.shaders, &self.d_x_tmp2, &self.d_x_tmp, m_seq * h, 1.0)?;
                }
                cmd.barrier()?;

                // RMSNorm 1 backward -> d_x_tmp2 [m_seq, h], then residual add d_x_cur -> d_x_cur [m_seq, h]
                record_rmsnorm_bw(
                    &cmd,
                    &mut self.shaders,
                    &self.layer_acts[li].x_in,
                    &lw.n1,
                    &self.d_x_tmp,
                    &self.d_x_tmp2,
                    &self.rinv_tmp,
                    &self.dg_tmp,
                    &dl.n1,
                    m_seq,
                    h,
                    self.eps,
                )?;
                cmd.barrier()?;
                if cls_only {
                    // d_x_cur currently holds [mb, h] (CLS residual); add into d_x_tmp2 [mb, seq, h] at token 0, then copy to d_x_cur
                    record_cls_scatter_add(&cmd, &mut self.shaders, &self.d_x_cur, &self.d_x_tmp2, mb, seq, h)?;
                    cmd.barrier()?;
                    let sc_pipe = self.shaders.get("scale")?;
                    let sc_push = little_vk::ops::AxpyPush { n: m_seq * h, a: 0.0 };
                    cmd.dispatch(sc_pipe, &[&self.d_x_cur], None, Some(&sc_push), ceil_div(m_seq * h, 256), 1, 1)?;
                    cmd.barrier()?;
                    record_axpy(&cmd, &mut self.shaders, &self.d_x_tmp2, &self.d_x_cur, m_seq * h, 1.0)?;
                } else {
                    record_axpy(&cmd, &mut self.shaders, &self.d_x_tmp2, &self.d_x_cur, m_seq * h, 1.0)?;
                }
                cmd.barrier()?;
            }

            // Patch embed + CLS + pos_emb backward
            record_ocr_tok_bw(
                &cmd,
                &mut self.shaders,
                &self.d_x_cur,
                &self.d_emb_patches,
                &self.d_pos_emb,
                &self.d_cls_tok,
                mb,
                seq,
                h,
            )?;
            cmd.barrier()?;
            record_gemm_bw_dw_any(
                &cmd,
                &mut self.shaders,
                &self.d_emb_patches,
                &self.patches_pad,
                &self.d_patch_embed_w,
                n_rows as u32,
                h,
                pdim_pad,
                accum,
            )?;

            cmd.end()?;
            cmd.submit(true)?;

            // Read back only [cur_mb] losses + [cur_mb] predictions (~2 KB!)
            let losses: Vec<f32> = self.loss_buf.read_vec(0, cur_mb)?;
            let preds: Vec<u32> = self.pred_buf.read_vec(0, cur_mb)?;
            for i in 0..cur_mb {
                total_loss += losses[i];
                if preds[i] == labels[start + i] {
                    total_correct += 1;
                }
            }

            first_mb = false;
            start = end;
        }

        // 3. Finalize prototype gradients: d_prototypes = l2norm_bw(d_proto_norm, proto_norm, proto_inv_norm)
        {
            let fin = self.ctx.cmd()?;
            fin.begin(false)?;
            record_l2norm_bw(
                &fin,
                &mut self.shaders,
                &self.d_proto_norm,
                &self.proto_norm,
                &self.proto_inv_norm,
                &self.d_prototypes,
                nc,
                d,
            )?;
            fin.end()?;
            fin.submit(true)?;
        }

        if quant_frozen {
            for dl in &self.d_layers {
                dl.wq.fill(0)?;
                dl.wk.fill(0)?;
                dl.wv.fill(0)?;
                dl.wout.fill(0)?;
                dl.wgu.fill(0)?;
                dl.wdown.fill(0)?;
            }
        }

        // 4. Device-resident AdamW step
        let clip = if self.grad_clip > 0.0 {
            self.grad_clip as f64
        } else {
            1e9
        };
        {
            let mut params: Vec<&VkBuf<'static>> = Vec::new();
            let mut grads: Vec<&VkBuf<'static>> = Vec::new();
            params.push(&self.patch_embed_w);
            grads.push(&self.d_patch_embed_w);
            params.push(&self.cls_tok);
            grads.push(&self.d_cls_tok);
            params.push(&self.pos_emb);
            grads.push(&self.d_pos_emb);
            for li in 0..self.n_layers {
                let lw = &self.layers[li];
                let dl = &self.d_layers[li];
                params.extend_from_slice(&[&lw.n1, &lw.n2, &lw.wq, &lw.wk, &lw.wv, &lw.wout, &lw.wgu, &lw.wdown, &lw.rel_pos_h, &lw.rel_pos_w]);
                grads.extend_from_slice(&[&dl.n1, &dl.n2, &dl.wq, &dl.wk, &dl.wv, &dl.wout, &dl.wgu, &dl.wdown, &dl.rel_pos_h, &dl.rel_pos_w]);
            }
            params.push(&self.norm_w);
            grads.push(&self.d_norm_w);
            if let (Some(ref ep), Some(ref dep)) = (&self.embed_proj_w, &self.d_embed_proj_w) {
                params.push(ep);
                grads.push(dep);
            }
            params.push(&self.prototypes);
            grads.push(&self.d_prototypes);

            let _norm = self.adamw.step(&mut self.shaders, &params, &grads, lr as f64, clip)?;
        }

        // 5. Device-resident EMA update
        if let Some(ref shadow) = self.ema_shadow {
            let ema_cmd = self.ctx.cmd()?;
            ema_cmd.begin(false)?;
            let mut idx = 0usize;
            record_ema_update(&ema_cmd, &mut self.shaders, &shadow[idx], &self.patch_embed_w, (self.h * self.patch_dim_pad) as u32, self.ema_decay)?; idx += 1;
            record_ema_update(&ema_cmd, &mut self.shaders, &shadow[idx], &self.cls_tok, h, self.ema_decay)?; idx += 1;
            record_ema_update(&ema_cmd, &mut self.shaders, &shadow[idx], &self.pos_emb, seq * h, self.ema_decay)?; idx += 1;
            for li in 0..self.n_layers {
                let lw = &self.layers[li];
                record_ema_update(&ema_cmd, &mut self.shaders, &shadow[idx], &lw.n1, h, self.ema_decay)?; idx += 1;
                record_ema_update(&ema_cmd, &mut self.shaders, &shadow[idx], &lw.n2, h, self.ema_decay)?; idx += 1;
                if !quant_frozen {
                    record_ema_update(&ema_cmd, &mut self.shaders, &shadow[idx], &lw.wq, h * h, self.ema_decay)?;
                    record_ema_update(&ema_cmd, &mut self.shaders, &shadow[idx + 1], &lw.wk, h * h, self.ema_decay)?;
                    record_ema_update(&ema_cmd, &mut self.shaders, &shadow[idx + 2], &lw.wv, h * h, self.ema_decay)?;
                    record_ema_update(&ema_cmd, &mut self.shaders, &shadow[idx + 3], &lw.wout, h * h, self.ema_decay)?;
                    record_ema_update(&ema_cmd, &mut self.shaders, &shadow[idx + 4], &lw.wgu, 2 * ffn * h, self.ema_decay)?;
                    record_ema_update(&ema_cmd, &mut self.shaders, &shadow[idx + 5], &lw.wdown, h * ffn, self.ema_decay)?;
                }
                idx += 6;
                let rel_n = (self.nh * self.rel_len) as u32;
                record_ema_update(&ema_cmd, &mut self.shaders, &shadow[idx], &lw.rel_pos_h, rel_n, self.ema_decay)?; idx += 1;
                record_ema_update(&ema_cmd, &mut self.shaders, &shadow[idx], &lw.rel_pos_w, rel_n, self.ema_decay)?; idx += 1;
            }
            record_ema_update(&ema_cmd, &mut self.shaders, &shadow[idx], &self.norm_w, h, self.ema_decay)?; idx += 1;
            if let Some(ref ep) = self.embed_proj_w {
                record_ema_update(&ema_cmd, &mut self.shaders, &shadow[idx], ep, d * h, self.ema_decay)?; idx += 1;
            }
            record_ema_update(&ema_cmd, &mut self.shaders, &shadow[idx], &self.prototypes, nc * d, self.ema_decay)?;
            ema_cmd.end()?;
            ema_cmd.submit(true)?;
        }

        Ok((total_loss, total_correct))
    }

    /// Copy device-resident weights back into CPU `TrainableModel`.
    pub fn sync_to_model(&self, model: &mut TrainableModel) -> Result<(), String> {
        let pe_pad: Vec<f32> = self.patch_embed_w.read_vec(0, self.h * self.patch_dim_pad)?;
        for r in 0..self.h {
            model.patch_embed_w[r * self.patch_dim..(r + 1) * self.patch_dim]
                .copy_from_slice(&pe_pad[r * self.patch_dim_pad..r * self.patch_dim_pad + self.patch_dim]);
        }
        model.cls_tok = self.cls_tok.read_vec(0, self.h)?;
        model.pos_emb = self.pos_emb.read_vec(0, self.seq_len * self.h)?;
        let hh = self.h * self.h;
        for (li, lw) in self.layers.iter().enumerate() {
            model.layers[li].n1 = lw.n1.read_vec(0, self.h)?;
            model.layers[li].n2 = lw.n2.read_vec(0, self.h)?;
            let wq: Vec<f32> = lw.wq.read_vec(0, hh)?;
            let wk: Vec<f32> = lw.wk.read_vec(0, hh)?;
            let wv: Vec<f32> = lw.wv.read_vec(0, hh)?;
            model.layers[li].qkv[0..hh].copy_from_slice(&wq);
            model.layers[li].qkv[hh..2 * hh].copy_from_slice(&wk);
            model.layers[li].qkv[2 * hh..3 * hh].copy_from_slice(&wv);
            model.layers[li].out = lw.wout.read_vec(0, hh)?;
            model.layers[li].gate_up = lw.wgu.read_vec(0, 2 * self.ffn * self.h)?;
            model.layers[li].down = lw.wdown.read_vec(0, self.h * self.ffn)?;
            let rel_n = self.nh * self.rel_len;
            model.layers[li].rel_pos_h = lw.rel_pos_h.read_vec(0, rel_n)?;
            model.layers[li].rel_pos_w = lw.rel_pos_w.read_vec(0, rel_n)?;
        }
        model.norm_w = self.norm_w.read_vec(0, self.h)?;
        if let (Some(ref ep), Some(ref mut dst)) = (&self.embed_proj_w, &mut model.embed_proj_w) {
            *dst = ep.read_vec(0, self.d * self.h)?;
        }
        model.prototypes = self.prototypes.read_vec(0, self.n_classes * self.d)?;
        Ok(())
    }

    /// Copy device-resident EMA shadow weights into CPU `TrainableModel`.
    pub fn apply_ema_to_model(&self, model: &mut TrainableModel) -> Result<(), String> {
        let Some(ref shadow) = self.ema_shadow else {
            return self.sync_to_model(model);
        };
        let mut idx = 0usize;
        let pe_pad: Vec<f32> = shadow[idx].read_vec(0, self.h * self.patch_dim_pad)?; idx += 1;
        for r in 0..self.h {
            model.patch_embed_w[r * self.patch_dim..(r + 1) * self.patch_dim]
                .copy_from_slice(&pe_pad[r * self.patch_dim_pad..r * self.patch_dim_pad + self.patch_dim]);
        }
        model.cls_tok = shadow[idx].read_vec(0, self.h)?; idx += 1;
        model.pos_emb = shadow[idx].read_vec(0, self.seq_len * self.h)?; idx += 1;
        let hh = self.h * self.h;
        for li in 0..self.n_layers {
            model.layers[li].n1 = shadow[idx].read_vec(0, self.h)?; idx += 1;
            model.layers[li].n2 = shadow[idx].read_vec(0, self.h)?; idx += 1;
            let wq: Vec<f32> = shadow[idx].read_vec(0, hh)?; idx += 1;
            let wk: Vec<f32> = shadow[idx].read_vec(0, hh)?; idx += 1;
            let wv: Vec<f32> = shadow[idx].read_vec(0, hh)?; idx += 1;
            model.layers[li].qkv[0..hh].copy_from_slice(&wq);
            model.layers[li].qkv[hh..2 * hh].copy_from_slice(&wk);
            model.layers[li].qkv[2 * hh..3 * hh].copy_from_slice(&wv);
            model.layers[li].out = shadow[idx].read_vec(0, hh)?; idx += 1;
            model.layers[li].gate_up = shadow[idx].read_vec(0, 2 * self.ffn * self.h)?; idx += 1;
            model.layers[li].down = shadow[idx].read_vec(0, self.h * self.ffn)?; idx += 1;
            let rel_n = self.nh * self.rel_len;
            model.layers[li].rel_pos_h = shadow[idx].read_vec(0, rel_n)?; idx += 1;
            model.layers[li].rel_pos_w = shadow[idx].read_vec(0, rel_n)?; idx += 1;
        }
        model.norm_w = shadow[idx].read_vec(0, self.h)?; idx += 1;
        if let Some(ref mut dst) = model.embed_proj_w {
            *dst = shadow[idx].read_vec(0, self.d * self.h)?; idx += 1;
        }
        model.prototypes = shadow[idx].read_vec(0, self.n_classes * self.d)?;
        Ok(())
    }
}
