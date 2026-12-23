use crate::arena::TrainArena;
use crate::config::{QuantMode, TrainConfig};
use crate::model::{AdamW, ModelGrads, TrainableModel};
use crate::ops::{
    compute_device, l2_norm_backward, l2_norm_forward, linear_backward_cached, matmul_nn,
    matmul_nn_add, matmul_nt, matmul_nt_cached, matmul_tn_add, patchify_batch,
    quantize_dequantize_ste, rmsnorm_backward_add, rmsnorm_forward, swiglu_backward,
    swiglu_forward, ComputeDevice,
};
use crate::rss::current_rss_mb;
use crate::vk_trainer::VkResidentTrainer;
use ocr_ffi::VkGemm;
use ocr_render::BatchStreamer;
use rayon::prelude::*;
use std::time::Instant;

#[derive(Debug, Clone, Copy)]
pub struct StepMetrics {
    pub step: usize,
    pub loss: f32,
    pub acc: f32,
    pub lr: f32,
    pub margin: f32,
    pub samples_per_sec: f64,
    pub rss_mb: f64,
}

struct LayerWeightCache {
    qkv: Vec<f32>,
    qkv_slot: Option<usize>,
    out: Vec<f32>,
    out_slot: Option<usize>,
    gate_up: Vec<f32>,
    gate_up_slot: Option<usize>,
    down: Vec<f32>,
    down_slot: Option<usize>,
}

/// Per-step cache of STE-quantized layer weights, normalized prototypes, and
/// persistent GPU-resident Vulkan buffer slots (uploaded ONCE per optimizer step).
pub struct StepWeightCache {
    layers: Vec<LayerWeightCache>,
    patch_embed_slot: Option<usize>,
    embed_proj_slot: Option<usize>,
    proto_norm: Vec<f32>,
    proto_inv_norm: Vec<f32>,
    proto_slot: Option<usize>,
    g_norm_buf: Vec<f32>,
}

impl StepWeightCache {
    fn new(model: &TrainableModel) -> Self {
        let h = model.config.hidden;
        let ffn = model.config.ffn;
        let d = model.config.embed_dim;
        let n_classes = model.n_classes;
        let layers = (0..model.layers.len())
            .map(|_| LayerWeightCache {
                qkv: vec![0.0; 3 * h * h],
                qkv_slot: None,
                out: vec![0.0; h * h],
                out_slot: None,
                gate_up: vec![0.0; 2 * ffn * h],
                gate_up_slot: None,
                down: vec![0.0; h * ffn],
                down_slot: None,
            })
            .collect();
        Self {
            layers,
            patch_embed_slot: None,
            embed_proj_slot: None,
            proto_norm: vec![0.0; n_classes * d],
            proto_inv_norm: vec![0.0; n_classes],
            proto_slot: None,
            g_norm_buf: vec![0.0; n_classes * d],
        }
    }

    fn prepare(&mut self, model: &TrainableModel, quant_mode: QuantMode) {
        let h = model.config.hidden;
        let ffn = model.config.ffn;
        let d = model.config.embed_dim;

        // 1. Quantize all transformer weights once per step (parallel across layers)
        self.layers
            .par_iter_mut()
            .zip(model.layers.par_iter())
            .for_each(|(lc, lw)| {
                quantize_dequantize_ste(&lw.qkv, 3 * h, h, quant_mode, &mut lc.qkv);
                quantize_dequantize_ste(&lw.out, h, h, quant_mode, &mut lc.out);
                quantize_dequantize_ste(&lw.gate_up, 2 * ffn, h, quant_mode, &mut lc.gate_up);
                quantize_dequantize_ste(&lw.down, h, ffn, quant_mode, &mut lc.down);
            });

        // 2. Normalize prototypes once per step (parallel across classes)
        self.proto_norm
            .par_chunks_exact_mut(d)
            .zip(self.proto_inv_norm.par_iter_mut())
            .enumerate()
            .for_each(|(c, (pn_row, inv_n_out))| {
                let p_row = &model.prototypes[c * d..(c + 1) * d];
                let mut sq = 0.0f32;
                for &v in p_row {
                    sq += v * v;
                }
                let inv_n = 1.0 / sq.sqrt().max(1e-12);
                *inv_n_out = inv_n;
                for j in 0..d {
                    pn_row[j] = p_row[j] * inv_n;
                }
            });

        // Zero prototype gradient accumulator for this step
        self.g_norm_buf.fill(0.0);

        // 3. Upload all weight matrices ONCE to persistent Vulkan buffers
        if compute_device() != ComputeDevice::Cpu {
            if let Some(vk) = VkGemm::global() {
                if let Ok(slot) = vk.upload_cached(self.patch_embed_slot, &model.patch_embed_w) {
                    self.patch_embed_slot = Some(slot);
                }
                if let Some(ref proj) = model.embed_proj_w {
                    if let Ok(slot) = vk.upload_cached(self.embed_proj_slot, proj) {
                        self.embed_proj_slot = Some(slot);
                    }
                }
                for lc in &mut self.layers {
                    if let Ok(slot) = vk.upload_cached(lc.qkv_slot, &lc.qkv) {
                        lc.qkv_slot = Some(slot);
                    }
                    if let Ok(slot) = vk.upload_cached(lc.out_slot, &lc.out) {
                        lc.out_slot = Some(slot);
                    }
                    if let Ok(slot) = vk.upload_cached(lc.gate_up_slot, &lc.gate_up) {
                        lc.gate_up_slot = Some(slot);
                    }
                    if let Ok(slot) = vk.upload_cached(lc.down_slot, &lc.down) {
                        lc.down_slot = Some(slot);
                    }
                }
                if let Ok(slot) = vk.upload_cached(self.proto_slot, &self.proto_norm) {
                    self.proto_slot = Some(slot);
                }
            }
        }
    }

    fn finalize_proto_grads(&self, grads: &mut ModelGrads, d: usize) {
        grads
            .prototypes
            .par_chunks_exact_mut(d)
            .enumerate()
            .for_each(|(c, gp_row)| {
                let pn_row = &self.proto_norm[c * d..(c + 1) * d];
                let gn_row = &self.g_norm_buf[c * d..(c + 1) * d];
                let inv_n = self.proto_inv_norm[c];
                let mut dot_gp = 0.0f32;
                for j in 0..d {
                    dot_gp += gn_row[j] * pn_row[j];
                }
                for j in 0..d {
                    gp_row[j] += inv_n * (gn_row[j] - pn_row[j] * dot_gp);
                }
            });
    }
}

pub struct Trainer {
    pub model: TrainableModel,
    pub grads: ModelGrads,
    pub optim: AdamW,
    pub arena: TrainArena,
    pub cfg: TrainConfig,
    pub step: usize,
    pub ema_shadow: Option<Vec<f32>>,
    pub quant_frozen: bool,
    pub weight_cache: StepWeightCache,
    pub vk_trainer: Option<VkResidentTrainer>,
}

impl Trainer {
    pub fn new(model: TrainableModel, cfg: TrainConfig) -> Self {
        let mb = cfg.micro_batch.max(1).min(cfg.batch_size.max(1));
        let grads = ModelGrads::zeros_like(&model);
        let optim = AdamW::new(&model);
        let arena = TrainArena::new(&model, mb);
        let weight_cache = StepWeightCache::new(&model);
        let ema_shadow = if cfg.ema_decay > 0.0 {
            Some(model.flat_weights())
        } else {
            None
        };
        let vk_trainer = if compute_device() != ComputeDevice::Cpu {
            VkResidentTrainer::try_new(&model, &cfg, mb).ok()
        } else {
            None
        };
        Self {
            model,
            grads,
            optim,
            arena,
            cfg,
            step: 0,
            ema_shadow,
            quant_frozen: false,
            weight_cache,
            vk_trainer,
        }
    }

    pub fn is_vk_resident(&self) -> bool {
        self.vk_trainer.is_some()
    }

    pub fn has_vk_teacher(&self) -> bool {
        self.vk_trainer.as_ref().is_some_and(|vk| vk.has_teacher())
    }

    pub fn attach_vk_teacher(&mut self, teacher_model: &TrainableModel) -> Result<(), String> {
        if let Some(ref mut vk) = self.vk_trainer {
            vk.attach_teacher(teacher_model)
        } else {
            Err("Vulkan resident trainer is not active".into())
        }
    }

    pub fn vk_vram_bytes(&self) -> u64 {
        self.vk_trainer.as_ref().map_or(0, |vk| vk.vram_bytes())
    }

    /// Sync device-resident Vulkan weights back to `self.model` (no-op on CPU).
    pub fn sync_from_vk(&mut self) {
        if let Some(ref vk) = self.vk_trainer {
            let _ = vk.sync_to_model(&mut self.model);
        }
    }

    /// Apply EMA shadow weights to `self.model` (no-op if EMA is disabled).
    pub fn apply_ema(&mut self) {
        if let Some(ref vk) = self.vk_trainer {
            let _ = vk.apply_ema_to_model(&mut self.model);
            return;
        }
        if let Some(ref shadow) = self.ema_shadow {
            self.model.load_flat_weights(shadow);
        }
    }

    pub fn memory_summary_mb(&self) -> (f64, f64, f64, f64) {
        let weights_mb = (self.model.param_count() * 4) as f64 / (1024.0 * 1024.0);
        let grads_mb = weights_mb;
        let optim_mb = self.optim.byte_len() as f64 / (1024.0 * 1024.0);
        let arena_mb = self.arena.byte_len() as f64 / (1024.0 * 1024.0);
        (weights_mb, grads_mb, optim_mb, arena_mb)
    }

    /// Run forward + backward on a single micro-batch, accumulating scaled gradients into `grads`.
    /// Returns `(loss_sum, correct_count)`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_backward_microbatch(
        model: &TrainableModel,
        arena: &mut TrainArena,
        grads: &mut ModelGrads,
        images: &[f32],
        labels: &[u32],
        teacher_logits: Option<&[f32]>,
        teacher_embs: Option<&[f32]>,
        total_batch: usize,
        cos_scale: f32,
        margin: f32,
        quant_mode: QuantMode,
        kl_temp: f32,
        kl_alpha: f32,
        cos_weight: f32,
        label_smoothing: f32,
    ) -> (f32, usize) {
        Self::forward_backward_microbatch_with_cache(
            model,
            arena,
            grads,
            None,
            images,
            labels,
            None,
            teacher_logits,
            teacher_embs,
            total_batch,
            cos_scale,
            margin,
            quant_mode,
            kl_temp,
            kl_alpha,
            cos_weight,
            label_smoothing,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_backward_microbatch_with_cache(
        model: &TrainableModel,
        arena: &mut TrainArena,
        grads: &mut ModelGrads,
        mut cache: Option<&mut StepWeightCache>,
        images: &[f32],
        labels: &[u32],
        is_vn_hard: Option<&[bool]>,
        teacher_logits: Option<&[f32]>,
        teacher_embs: Option<&[f32]>,
        total_batch: usize,
        cos_scale: f32,
        margin: f32,
        quant_mode: QuantMode,
        kl_temp: f32,
        kl_alpha: f32,
        cos_weight: f32,
        label_smoothing: f32,
    ) -> (f32, usize) {
        let mb = labels.len();
        assert!(mb <= arena.mb && mb > 0);
        let h = model.config.hidden;
        let nh = model.config.n_heads;
        let hd = model.head_dim;
        let attn_scale = 1.0 / (hd as f32).sqrt();
        let ffn = model.config.ffn;
        let d = model.config.embed_dim;
        let seq = model.seq_len;
        let n_patches = model.n_patches;
        let patch_dim = model.patch_dim;
        let eps = model.config.eps;
        let n_layers = model.layers.len();
        let n_classes = model.n_classes;

        // 1. Patchify
        patchify_batch(
            images,
            mb,
            model.config.img_size,
            model.config.patch_size,
            model.config.stride,
            model.config.padding,
            &mut arena.patches[..mb * n_patches * patch_dim],
        );

        // 2. Patch embed + CLS + pos_emb -> layers[0].x_in
        {
            let x0 = &mut arena.layers[0].x_in[..mb * seq * h];
            let patches = &arena.patches[..mb * n_patches * patch_dim];
            // Embed all patches: [mb * n_patches, patch_dim] @ [h, patch_dim]^T -> tmp
            let emb_patches = &mut arena.d_tokens_tmp[..mb * n_patches * h];
            let pe_slot = cache.as_ref().and_then(|c| c.patch_embed_slot);
            matmul_nt_cached(
                patches,
                &model.patch_embed_w,
                pe_slot,
                emb_patches,
                mb * n_patches,
                h,
                patch_dim,
            );
            for b in 0..mb {
                let dst = &mut x0[b * seq * h..(b + 1) * seq * h];
                dst[..h].copy_from_slice(&model.cls_tok);
                dst[h..seq * h].copy_from_slice(
                    &emb_patches[b * n_patches * h..(b + 1) * n_patches * h],
                );
                for i in 0..seq * h {
                    dst[i] += model.pos_emb[i];
                }
            }
        }

        // 3. Transformer blocks forward
        for li in 0..n_layers {
            let layer_w = &model.layers[li];
            let cls_only = arena.layers[li].cls_only;

            // RMSNorm 1
            {
                let la = &mut arena.layers[li];
                rmsnorm_forward(
                    &la.x_in[..mb * seq * h],
                    &layer_w.n1,
                    eps,
                    mb * seq,
                    h,
                    &mut la.xn1[..mb * seq * h],
                    &mut la.inv_rms1[..mb * seq],
                );
            }

            // QKV projection (with STE)
            let (w_qkv, qkv_slot): (&[f32], Option<usize>) = if let Some(ref c) = cache {
                (&c.layers[li].qkv[..3 * h * h], c.layers[li].qkv_slot)
            } else {
                quantize_dequantize_ste(&layer_w.qkv, 3 * h, h, quant_mode, &mut arena.wq_buf);
                (&arena.wq_buf[..3 * h * h], None)
            };

            if cls_only {
                let la = &mut arena.layers[li];
                // For each sample b:
                //   q_cls [1, h] = xn1[b, 0, :] @ w_qkv[0..h, :]^T
                //   kv_all [seq, 2*h] = xn1[b, :, :] @ w_qkv[h..3*h, :]^T
                let stride_b = h + seq * 2 * h;
                for b in 0..mb {
                    let xn1_b = &la.xn1[b * seq * h..(b + 1) * seq * h];
                    let qkv_b = &mut la.qkv[b * stride_b..(b + 1) * stride_b];
                    matmul_nt(&xn1_b[..h], &w_qkv[..h * h], &mut qkv_b[..h], 1, h, h);
                    matmul_nt(
                        xn1_b,
                        &w_qkv[h * h..3 * h * h],
                        &mut qkv_b[h..],
                        seq,
                        2 * h,
                        h,
                    );
                }

                // CLS-only attention
                la.attn_ctx[..mb * h].fill(0.0);
                for b in 0..mb {
                    let qkv_b = &la.qkv[b * stride_b..(b + 1) * stride_b];
                    let q_buf = &qkv_b[..h];
                    let kv_buf = &qkv_b[h..];
                    let ctx_b = &mut la.attn_ctx[b * h..(b + 1) * h];
                    for head in 0..nh {
                        let h_off = head * hd;
                        let q_h = &q_buf[h_off..h_off + hd];
                        let probs = &mut la.attn_probs[(b * nh + head) * seq..(b * nh + head + 1) * seq];
                        let mut max_l = f32::NEG_INFINITY;
                        for s in 0..seq {
                            let k_h = &kv_buf[s * 2 * h + h_off..s * 2 * h + h_off + hd];
                            let mut dot = 0.0f32;
                            for dd in 0..hd {
                                dot += q_h[dd] * k_h[dd];
                            }
                            let val = dot * attn_scale;
                            probs[s] = val;
                            if val > max_l {
                                max_l = val;
                            }
                        }
                        let mut sum_e = 0.0f32;
                        for s in 0..seq {
                            let e = (probs[s] - max_l).exp();
                            probs[s] = e;
                            sum_e += e;
                        }
                        let inv_s = 1.0 / sum_e;
                        for s in 0..seq {
                            let w = probs[s] * inv_s;
                            probs[s] = w;
                            let v_h = &kv_buf[s * 2 * h + h + h_off..s * 2 * h + h + h_off + hd];
                            for dd in 0..hd {
                                ctx_b[h_off + dd] += w * v_h[dd];
                            }
                        }
                    }
                }

                // Attn out + residual on CLS
                quantize_dequantize_ste(&layer_w.out, h, h, quant_mode, &mut arena.wq_buf);
                let w_out = &arena.wq_buf[..h * h];
                let la = &mut arena.layers[li];
                matmul_nt(&la.attn_ctx[..mb * h], w_out, &mut la.x_mid[..mb * h], mb, h, h);
                for b in 0..mb {
                    for j in 0..h {
                        la.x_mid[b * h + j] += la.x_in[b * seq * h + j];
                    }
                }

                // RMSNorm 2 + SwiGLU MLP + residual on CLS
                rmsnorm_forward(
                    &la.x_mid[..mb * h],
                    &layer_w.n2,
                    eps,
                    mb,
                    h,
                    &mut la.xn2[..mb * h],
                    &mut la.inv_rms2[..mb],
                );
                quantize_dequantize_ste(&layer_w.gate_up, 2 * ffn, h, quant_mode, &mut arena.wq_buf);
                let w_gu = &arena.wq_buf[..2 * ffn * h];
                let la = &mut arena.layers[li];
                matmul_nt(&la.xn2[..mb * h], w_gu, &mut la.gate_up[..mb * 2 * ffn], mb, 2 * ffn, h);
                swiglu_forward(&la.gate_up[..mb * 2 * ffn], mb, ffn, &mut la.mlp_act[..mb * ffn]);

                quantize_dequantize_ste(&layer_w.down, h, ffn, quant_mode, &mut arena.wq_buf);
                let w_down = &arena.wq_buf[..h * ffn];
                let la = &mut arena.layers[li];
                matmul_nt(
                    &la.mlp_act[..mb * ffn],
                    w_down,
                    &mut arena.final_cls_in[..mb * h],
                    mb,
                    h,
                    ffn,
                );
                for i in 0..mb * h {
                    arena.final_cls_in[i] += la.x_mid[i];
                }
            } else {
                // Full-sequence layer
                {
                    let la = &mut arena.layers[li];
                    matmul_nt_cached(
                        &la.xn1[..mb * seq * h],
                        w_qkv,
                        qkv_slot,
                        &mut la.qkv[..mb * seq * 3 * h],
                        mb * seq,
                        3 * h,
                        h,
                    );
                }

                // Multi-head self-attention (parallel across micro-batch)
                {
                    let la = &mut arena.layers[li];
                    la.attn_ctx[..mb * seq * h].fill(0.0);
                    let qkv_all = &la.qkv[..mb * seq * 3 * h];
                    let ctx_all = &mut la.attn_ctx[..mb * seq * h];
                    let probs_all = &mut la.attn_probs[..mb * nh * seq * seq];
                    let grid = model.grid_size;
                    let rel_len = 2 * grid - 1;
                    let rel_h = &layer_w.rel_pos_h;
                    let rel_w = &layer_w.rel_pos_w;
                    ctx_all
                        .par_chunks_exact_mut(seq * h)
                        .zip(probs_all.par_chunks_exact_mut(nh * seq * seq))
                        .enumerate()
                        .for_each(|(b, (ctx_b, probs_b))| {
                            let qkv_b = &qkv_all[b * seq * 3 * h..(b + 1) * seq * 3 * h];
                            for head in 0..nh {
                                let h_off = head * hd;
                                for qi in 0..seq {
                                    let q_h = &qkv_b[qi * 3 * h + h_off..qi * 3 * h + h_off + hd];
                                    let p_off = (head * seq + qi) * seq;
                                    let probs = &mut probs_b[p_off..p_off + seq];
                                    let mut max_l = f32::NEG_INFINITY;
                                    for ki in 0..seq {
                                        let k_h = &qkv_b
                                            [ki * 3 * h + h + h_off..ki * 3 * h + h + h_off + hd];
                                        let mut dot = 0.0f32;
                                        for dd in 0..hd {
                                            dot += q_h[dd] * k_h[dd];
                                        }
                                        let mut val = dot * attn_scale;
                                        if qi >= 1 && ki >= 1 {
                                            let q_idx = qi - 1;
                                            let k_idx = ki - 1;
                                            let dy = (q_idx / grid) + (grid - 1) - (k_idx / grid);
                                            let dx = (q_idx % grid) + (grid - 1) - (k_idx % grid);
                                            val += rel_h[head * rel_len + dy]
                                                + rel_w[head * rel_len + dx];
                                        }
                                        probs[ki] = val;
                                        if val > max_l {
                                            max_l = val;
                                        }
                                    }
                                    let mut sum_e = 0.0f32;
                                    for ki in 0..seq {
                                        let e = (probs[ki] - max_l).exp();
                                        probs[ki] = e;
                                        sum_e += e;
                                    }
                                    let inv_s = 1.0 / sum_e;
                                    let out_h = &mut ctx_b[qi * h + h_off..qi * h + h_off + hd];
                                    for ki in 0..seq {
                                        let w = probs[ki] * inv_s;
                                        probs[ki] = w;
                                        let v_h = &qkv_b[ki * 3 * h + 2 * h + h_off
                                            ..ki * 3 * h + 2 * h + h_off + hd];
                                        for dd in 0..hd {
                                            out_h[dd] += w * v_h[dd];
                                        }
                                    }
                                }
                            }
                        });
                }

                // Attn out + residual
                let (w_out, out_slot): (&[f32], Option<usize>) = if let Some(ref c) = cache {
                    (&c.layers[li].out[..h * h], c.layers[li].out_slot)
                } else {
                    quantize_dequantize_ste(&layer_w.out, h, h, quant_mode, &mut arena.wq_buf);
                    (&arena.wq_buf[..h * h], None)
                };
                {
                    let la = &mut arena.layers[li];
                    matmul_nt_cached(
                        &la.attn_ctx[..mb * seq * h],
                        w_out,
                        out_slot,
                        &mut la.x_mid[..mb * seq * h],
                        mb * seq,
                        h,
                        h,
                    );
                    for i in 0..mb * seq * h {
                        la.x_mid[i] += la.x_in[i];
                    }
                    rmsnorm_forward(
                        &la.x_mid[..mb * seq * h],
                        &layer_w.n2,
                        eps,
                        mb * seq,
                        h,
                        &mut la.xn2[..mb * seq * h],
                        &mut la.inv_rms2[..mb * seq],
                    );
                }

                // SwiGLU MLP + residual
                let (w_gu, gu_slot): (&[f32], Option<usize>) = if let Some(ref c) = cache {
                    (&c.layers[li].gate_up[..2 * ffn * h], c.layers[li].gate_up_slot)
                } else {
                    quantize_dequantize_ste(
                        &layer_w.gate_up,
                        2 * ffn,
                        h,
                        quant_mode,
                        &mut arena.wq_buf,
                    );
                    (&arena.wq_buf[..2 * ffn * h], None)
                };
                {
                    let la = &mut arena.layers[li];
                    matmul_nt_cached(
                        &la.xn2[..mb * seq * h],
                        w_gu,
                        gu_slot,
                        &mut la.gate_up[..mb * seq * 2 * ffn],
                        mb * seq,
                        2 * ffn,
                        h,
                    );
                    swiglu_forward(
                        &la.gate_up[..mb * seq * 2 * ffn],
                        mb * seq,
                        ffn,
                        &mut la.mlp_act[..mb * seq * ffn],
                    );
                }

                let (w_down, down_slot): (&[f32], Option<usize>) = if let Some(ref c) = cache {
                    (&c.layers[li].down[..h * ffn], c.layers[li].down_slot)
                } else {
                    quantize_dequantize_ste(&layer_w.down, h, ffn, quant_mode, &mut arena.wq_buf);
                    (&arena.wq_buf[..h * ffn], None)
                };
                if li + 1 < n_layers {
                    let (left, right) = arena.layers.split_at_mut(li + 1);
                    let la = &left[li];
                    let next_la = &mut right[0];
                    matmul_nt_cached(
                        &la.mlp_act[..mb * seq * ffn],
                        w_down,
                        down_slot,
                        &mut next_la.x_in[..mb * seq * h],
                        mb * seq,
                        h,
                        ffn,
                    );
                    for i in 0..mb * seq * h {
                        next_la.x_in[i] += la.x_mid[i];
                    }
                } else {
                    let la = &arena.layers[li];
                    matmul_nt_cached(
                        &la.mlp_act[..mb * seq * ffn],
                        w_down,
                        down_slot,
                        &mut arena.d_tokens_tmp[..mb * seq * h],
                        mb * seq,
                        h,
                        ffn,
                    );
                    for b in 0..mb {
                        for j in 0..h {
                            arena.final_cls_in[b * h + j] =
                                arena.d_tokens_tmp[b * seq * h + j] + la.x_mid[b * seq * h + j];
                        }
                    }
                }
            }
        }

        // 4. Final RMSNorm + optional embed_proj + L2 normalize
        rmsnorm_forward(
            &arena.final_cls_in[..mb * h],
            &model.norm_w,
            eps,
            mb,
            h,
            &mut arena.final_xn[..mb * h],
            &mut arena.final_inv_rms[..mb],
        );

        if let Some(proj) = &model.embed_proj_w {
            let proj_slot = cache.as_ref().and_then(|c| c.embed_proj_slot);
            matmul_nt_cached(
                &arena.final_xn[..mb * h],
                proj,
                proj_slot,
                &mut arena.emb_pre[..mb * d],
                mb,
                d,
                h,
            );
        } else {
            arena.emb_pre[..mb * d].copy_from_slice(&arena.final_xn[..mb * d]);
        }

        l2_norm_forward(
            &arena.emb_pre[..mb * d],
            mb,
            d,
            &mut arena.emb_norm[..mb * d],
            &mut arena.emb_inv_norm[..mb],
        );

        // 5. Prototype L2-norm + CosFace + Cross-Entropy (+ optional KL)
        if let Some(ref c) = cache {
            matmul_nt_cached(
                &arena.emb_norm[..mb * d],
                &c.proto_norm,
                c.proto_slot,
                &mut arena.cos_sim[..mb * n_classes],
                mb,
                n_classes,
                d,
            );
        } else {
            for c in 0..n_classes {
                let p_row = &model.prototypes[c * d..(c + 1) * d];
                let mut sq = 0.0f32;
                for &v in p_row {
                    sq += v * v;
                }
                let inv_n = 1.0 / sq.sqrt().max(1e-12);
                arena.proto_inv_norm[c] = inv_n;
                for b in 0..mb {
                    let e_row = &arena.emb_norm[b * d..(b + 1) * d];
                    let mut dot = 0.0f32;
                    for j in 0..d {
                        dot += e_row[j] * p_row[j];
                    }
                    arena.cos_sim[b * n_classes + c] = dot * inv_n;
                }
            }
        }

        let inv_total_b = 1.0 / total_batch as f32;
        let has_kl = teacher_logits.is_some() && kl_alpha > 0.0;
        let smooth = label_smoothing.clamp(0.0, 0.999);
        let smooth_off = smooth / n_classes as f32;

        let (mut loss_sum, correct): (f32, usize) = arena.d_cos[..mb * n_classes]
            .par_chunks_exact_mut(n_classes)
            .enumerate()
            .map(|(b, dcos_row)| {
                let label = labels[b] as usize;
                let cos_row = &arena.cos_sim[b * n_classes..(b + 1) * n_classes];
                let distill_b = is_vn_hard.map_or(true, |flags| !flags[b]);
                let use_kl_b = has_kl && distill_b;
                let ce_weight = if use_kl_b { 1.0 - kl_alpha } else { 1.0 };
                let ce_grad_scale = ce_weight * cos_scale * inv_total_b;

                let mut best_c = 0usize;
                let mut best_v = f32::NEG_INFINITY;
                for (c, &v) in cos_row.iter().enumerate() {
                    if v > best_v {
                        best_v = v;
                        best_c = c;
                    }
                }
                let corr_b = usize::from(best_c == label);

                let mut max_l = f32::NEG_INFINITY;
                for c in 0..n_classes {
                    let m = if c == label { margin } else { 0.0 };
                    let l = cos_scale * (cos_row[c] - m);
                    dcos_row[c] = l;
                    if l > max_l {
                        max_l = l;
                    }
                }
                let mut sum_e = 0.0f32;
                for c in 0..n_classes {
                    let e = (dcos_row[c] - max_l).exp();
                    dcos_row[c] = e;
                    sum_e += e;
                }
                let inv_sum = 1.0 / sum_e;
                let ce_loss = if smooth > 0.0 {
                    let mut l = 0.0f32;
                    for c in 0..n_classes {
                        let target = if c == label {
                            1.0 - smooth + smooth_off
                        } else {
                            smooth_off
                        };
                        let p = (dcos_row[c] * inv_sum).max(1e-30);
                        l -= target * p.ln();
                    }
                    l
                } else {
                    -((dcos_row[label] * inv_sum).max(1e-30).ln())
                };
                let mut loss_b = ce_weight * ce_loss;

                for c in 0..n_classes {
                    let p = dcos_row[c] * inv_sum;
                    let target = if c == label {
                        1.0 - smooth + smooth_off
                    } else {
                        smooth_off
                    };
                    dcos_row[c] = (p - target) * ce_grad_scale;
                }

                if use_kl_b {
                    if let Some(t_all) = teacher_logits {
                        let t_row = &t_all[b * n_classes..(b + 1) * n_classes];
                        let inv_t = 1.0 / kl_temp;
                        let mut max_t = f32::NEG_INFINITY;
                        let mut max_s = f32::NEG_INFINITY;
                        for c in 0..n_classes {
                            max_t = max_t.max(t_row[c] * inv_t);
                            max_s = max_s.max(cos_row[c] * cos_scale * inv_t);
                        }
                        let mut sum_t = 0.0f32;
                        let mut sum_s = 0.0f32;
                        for c in 0..n_classes {
                            sum_t += (t_row[c] * inv_t - max_t).exp();
                            sum_s += (cos_row[c] * cos_scale * inv_t - max_s).exp();
                        }
                        let log_sum_t = sum_t.ln();
                        let log_sum_s = sum_s.ln();
                        let mut kl_b = 0.0f32;
                        let kl_grad_scale = kl_alpha * kl_temp * cos_scale * inv_total_b;
                        for c in 0..n_classes {
                            let log_pt = (t_row[c] * inv_t - max_t) - log_sum_t;
                            let log_ps = (cos_row[c] * cos_scale * inv_t - max_s) - log_sum_s;
                            let pt = log_pt.exp();
                            let ps = log_ps.exp();
                            kl_b += pt * (log_pt - log_ps);
                            dcos_row[c] += (ps - pt) * kl_grad_scale;
                        }
                        loss_b += kl_alpha * kl_temp * kl_temp * kl_b;
                    }
                }
                (loss_b, corr_b)
            })
            .reduce(|| (0.0f32, 0usize), |a, b| (a.0 + b.0, a.1 + b.1));

        // 6. Backward through CosFace matmul & prototype L2-norm
        if let Some(ref mut c) = cache {
            linear_backward_cached(
                &arena.d_cos[..mb * n_classes],
                &c.proto_norm,
                c.proto_slot,
                &arena.emb_norm[..mb * d],
                &mut arena.d_emb_norm[..mb * d],
                &mut c.g_norm_buf[..n_classes * d],
                mb,
                d,
                n_classes,
            );
        } else {
            arena.d_emb_norm[..mb * d].fill(0.0);
            let mut g_norm = vec![0.0f32; d];
            for c in 0..n_classes {
                let p_row = &model.prototypes[c * d..(c + 1) * d];
                let gp_row = &mut grads.prototypes[c * d..(c + 1) * d];
                let inv_n = arena.proto_inv_norm[c];

                g_norm.fill(0.0);
                for b in 0..mb {
                    let dc = arena.d_cos[b * n_classes + c];
                    let dc_scaled = dc * inv_n;
                    let de_row = &mut arena.d_emb_norm[b * d..(b + 1) * d];
                    let e_row = &arena.emb_norm[b * d..(b + 1) * d];
                    for j in 0..d {
                        de_row[j] += dc_scaled * p_row[j];
                        g_norm[j] += dc * e_row[j];
                    }
                }

                let mut dot_gp = 0.0f32;
                for j in 0..d {
                    dot_gp += g_norm[j] * (p_row[j] * inv_n);
                }
                for j in 0..d {
                    let pn = p_row[j] * inv_n;
                    gp_row[j] += inv_n * (g_norm[j] - pn * dot_gp);
                }
            }
        }

        // Optional cosine embedding distillation loss: cos_weight * (1 - dot(e_s, e_t))
        if let Some(t_embs) = teacher_embs {
            if cos_weight > 0.0 {
                let grad_scale = -cos_weight * inv_total_b;
                for b in 0..mb {
                    if !is_vn_hard.map_or(true, |flags| !flags[b]) {
                        continue;
                    }
                    let es = &arena.emb_norm[b * d..(b + 1) * d];
                    let et = &t_embs[b * d..(b + 1) * d];
                    let des = &mut arena.d_emb_norm[b * d..(b + 1) * d];
                    let mut dot = 0.0f32;
                    for j in 0..d {
                        dot += es[j] * et[j];
                        des[j] += grad_scale * et[j];
                    }
                    loss_sum += cos_weight * (1.0 - dot);
                }
            }
        }

        // 7. Backward through L2-norm + embed_proj + final RMSNorm
        l2_norm_backward(
            &arena.d_emb_norm[..mb * d],
            &arena.emb_norm[..mb * d],
            &arena.emb_inv_norm[..mb],
            mb,
            d,
            &mut arena.d_emb_pre[..mb * d],
            false,
        );

        if let Some(proj) = &model.embed_proj_w {
            matmul_nn(
                &arena.d_emb_pre[..mb * d],
                proj,
                &mut arena.d_final_xn[..mb * h],
                mb,
                h,
                d,
            );
            if let Some(d_proj) = &mut grads.embed_proj_w {
                matmul_tn_add(
                    &arena.d_emb_pre[..mb * d],
                    &arena.final_xn[..mb * h],
                    d_proj,
                    d,
                    h,
                    mb,
                );
            }
        } else {
            arena.d_final_xn[..mb * h].copy_from_slice(&arena.d_emb_pre[..mb * h]);
        }

        // Backprop into d_tokens (only CLS token has non-zero grad at the top!)
        arena.d_tokens[..mb * seq * h].fill(0.0);
        // Temporary buffer for d_final_cls_in: reuse d_tokens_tmp[..mb*h]
        arena.d_tokens_tmp[..mb * h].fill(0.0);
        rmsnorm_backward_add(
            &arena.d_final_xn[..mb * h],
            &arena.final_cls_in[..mb * h],
            &model.norm_w,
            &arena.final_inv_rms[..mb],
            mb,
            h,
            &mut arena.d_tokens_tmp[..mb * h],
            &mut grads.norm_w,
        );
        for b in 0..mb {
            arena.d_tokens[b * seq * h..b * seq * h + h]
                .copy_from_slice(&arena.d_tokens_tmp[b * h..(b + 1) * h]);
        }

        // 8. Transformer blocks backward (reverse order)
        for li in (0..n_layers).rev() {
            let layer_w = &model.layers[li];
            let layer_g = &mut grads.layers[li];
            let cls_only = arena.layers[li].cls_only;

            if cls_only {
                // Collect d_cls [mb, h] from d_tokens[b, 0, :]
                for b in 0..mb {
                    arena.d_final_xn[b * h..(b + 1) * h]
                        .copy_from_slice(&arena.d_tokens[b * seq * h..b * seq * h + h]);
                }
                // MLP down backward
                quantize_dequantize_ste(&layer_w.down, h, ffn, quant_mode, &mut arena.wq_buf);
                let w_down = &arena.wq_buf[..h * ffn];
                let la = &arena.layers[li];
                matmul_nn(
                    &arena.d_final_xn[..mb * h],
                    w_down,
                    &mut arena.d_mlp_act[..mb * ffn],
                    mb,
                    ffn,
                    h,
                );
                matmul_tn_add(
                    &arena.d_final_xn[..mb * h],
                    &la.mlp_act[..mb * ffn],
                    &mut layer_g.down,
                    h,
                    ffn,
                    mb,
                );

                // SwiGLU backward
                swiglu_backward(
                    &arena.d_mlp_act[..mb * ffn],
                    &la.gate_up[..mb * 2 * ffn],
                    mb,
                    ffn,
                    &mut arena.d_gate_up[..mb * 2 * ffn],
                );

                // gate_up backward
                quantize_dequantize_ste(&layer_w.gate_up, 2 * ffn, h, quant_mode, &mut arena.wq_buf);
                let w_gu = &arena.wq_buf[..2 * ffn * h];
                let la = &arena.layers[li];
                matmul_nn(
                    &arena.d_gate_up[..mb * 2 * ffn],
                    w_gu,
                    &mut arena.d_attn_ctx[..mb * h], // temp for d_xn2
                    mb,
                    h,
                    2 * ffn,
                );
                matmul_tn_add(
                    &arena.d_gate_up[..mb * 2 * ffn],
                    &la.xn2[..mb * h],
                    &mut layer_g.gate_up,
                    2 * ffn,
                    h,
                    mb,
                );

                // RMSNorm 2 backward + residual into d_x_mid (stored in d_final_xn[..mb*h])
                rmsnorm_backward_add(
                    &arena.d_attn_ctx[..mb * h],
                    &la.x_mid[..mb * h],
                    &layer_w.n2,
                    &la.inv_rms2[..mb],
                    mb,
                    h,
                    &mut arena.d_final_xn[..mb * h],
                    &mut layer_g.n2,
                );

                // Attn out backward
                quantize_dequantize_ste(&layer_w.out, h, h, quant_mode, &mut arena.wq_buf);
                let w_out = &arena.wq_buf[..h * h];
                let la = &arena.layers[li];
                matmul_nn(
                    &arena.d_final_xn[..mb * h],
                    w_out,
                    &mut arena.d_attn_ctx[..mb * h],
                    mb,
                    h,
                    h,
                );
                matmul_tn_add(
                    &arena.d_final_xn[..mb * h],
                    &la.attn_ctx[..mb * h],
                    &mut layer_g.out,
                    h,
                    h,
                    mb,
                );

                // CLS-only attention backward
                let stride_b = h + seq * 2 * h;
                arena.d_qkv[..mb * stride_b].fill(0.0);
                for b in 0..mb {
                    let qkv_b = &la.qkv[b * stride_b..(b + 1) * stride_b];
                    let q_buf = &qkv_b[..h];
                    let kv_buf = &qkv_b[h..];
                    let dqkv_b = &mut arena.d_qkv[b * stride_b..(b + 1) * stride_b];
                    let (dq_buf, dkv_buf) = dqkv_b.split_at_mut(h);
                    let dctx_b = &arena.d_attn_ctx[b * h..(b + 1) * h];

                    for head in 0..nh {
                        let h_off = head * hd;
                        let q_h = &q_buf[h_off..h_off + hd];
                        let dq_h = &mut dq_buf[h_off..h_off + hd];
                        let dctx_h = &dctx_b[h_off..h_off + hd];
                        let probs = &la.attn_probs[(b * nh + head) * seq..(b * nh + head + 1) * seq];

                        // d_probs[s] = dot(dctx_h, v_h[s]); d_v_h[s] += probs[s] * dctx_h
                        let mut dot_pw = 0.0f32;
                        let mut dp = vec![0.0f32; seq];
                        for s in 0..seq {
                            let v_h = &kv_buf[s * 2 * h + h + h_off..s * 2 * h + h + h_off + hd];
                            let dv_h =
                                &mut dkv_buf[s * 2 * h + h + h_off..s * 2 * h + h + h_off + hd];
                            let p = probs[s];
                            let mut dval = 0.0f32;
                            for dd in 0..hd {
                                dval += dctx_h[dd] * v_h[dd];
                                dv_h[dd] += p * dctx_h[dd];
                            }
                            dp[s] = dval;
                            dot_pw += p * dval;
                        }
                        // Softmax backward: d_score[s] = probs[s] * (dp[s] - dot_pw) * attn_scale
                        for s in 0..seq {
                            let ds = probs[s] * (dp[s] - dot_pw) * attn_scale;
                            let k_h = &kv_buf[s * 2 * h + h_off..s * 2 * h + h_off + hd];
                            let dk_h = &mut dkv_buf[s * 2 * h + h_off..s * 2 * h + h_off + hd];
                            for dd in 0..hd {
                                dq_h[dd] += ds * k_h[dd];
                                dk_h[dd] += ds * q_h[dd];
                            }
                        }
                    }
                }

                // QKV backward into d_xn1 (in d_tokens_tmp[..mb*seq*h]) and layer_g.qkv
                quantize_dequantize_ste(&layer_w.qkv, 3 * h, h, quant_mode, &mut arena.wq_buf);
                let w_qkv = &arena.wq_buf[..3 * h * h];
                let la = &arena.layers[li];
                arena.d_tokens_tmp[..mb * seq * h].fill(0.0);
                for b in 0..mb {
                    let xn1_b = &la.xn1[b * seq * h..(b + 1) * seq * h];
                    let dqkv_b = &arena.d_qkv[b * stride_b..(b + 1) * stride_b];
                    let dxn1_b = &mut arena.d_tokens_tmp[b * seq * h..(b + 1) * seq * h];
                    // Q part on CLS
                    matmul_nn_add(&dqkv_b[..h], &w_qkv[..h * h], &mut dxn1_b[..h], 1, h, h);
                    matmul_tn_add(
                        &dqkv_b[..h],
                        &xn1_b[..h],
                        &mut layer_g.qkv[..h * h],
                        h,
                        h,
                        1,
                    );
                    // KV part on all seq
                    matmul_nn_add(
                        &dqkv_b[h..],
                        &w_qkv[h * h..3 * h * h],
                        dxn1_b,
                        seq,
                        h,
                        2 * h,
                    );
                    matmul_tn_add(
                        &dqkv_b[h..],
                        xn1_b,
                        &mut layer_g.qkv[h * h..3 * h * h],
                        2 * h,
                        h,
                        seq,
                    );
                }

                // Residual from attn + RMSNorm 1 backward into d_tokens
                arena.d_tokens[..mb * seq * h].fill(0.0);
                for b in 0..mb {
                    arena.d_tokens[b * seq * h..b * seq * h + h]
                        .copy_from_slice(&arena.d_final_xn[b * h..(b + 1) * h]);
                }
                rmsnorm_backward_add(
                    &arena.d_tokens_tmp[..mb * seq * h],
                    &la.x_in[..mb * seq * h],
                    &layer_w.n1,
                    &la.inv_rms1[..mb * seq],
                    mb * seq,
                    h,
                    &mut arena.d_tokens[..mb * seq * h],
                    &mut layer_g.n1,
                );
            } else {
                // Full-sequence layer backward
                // MLP down backward
                let (w_down, down_slot): (&[f32], Option<usize>) = if let Some(ref c) = cache {
                    (&c.layers[li].down[..h * ffn], c.layers[li].down_slot)
                } else {
                    quantize_dequantize_ste(&layer_w.down, h, ffn, quant_mode, &mut arena.wq_buf);
                    (&arena.wq_buf[..h * ffn], None)
                };
                let la = &arena.layers[li];
                linear_backward_cached(
                    &arena.d_tokens[..mb * seq * h],
                    w_down,
                    down_slot,
                    &la.mlp_act[..mb * seq * ffn],
                    &mut arena.d_mlp_act[..mb * seq * ffn],
                    &mut layer_g.down,
                    mb * seq,
                    ffn,
                    h,
                );

                // SwiGLU backward
                swiglu_backward(
                    &arena.d_mlp_act[..mb * seq * ffn],
                    &la.gate_up[..mb * seq * 2 * ffn],
                    mb * seq,
                    ffn,
                    &mut arena.d_gate_up[..mb * seq * 2 * ffn],
                );

                // gate_up backward
                let (w_gu, gu_slot): (&[f32], Option<usize>) = if let Some(ref c) = cache {
                    (&c.layers[li].gate_up[..2 * ffn * h], c.layers[li].gate_up_slot)
                } else {
                    quantize_dequantize_ste(
                        &layer_w.gate_up,
                        2 * ffn,
                        h,
                        quant_mode,
                        &mut arena.wq_buf,
                    );
                    (&arena.wq_buf[..2 * ffn * h], None)
                };
                let la = &arena.layers[li];
                linear_backward_cached(
                    &arena.d_gate_up[..mb * seq * 2 * ffn],
                    w_gu,
                    gu_slot,
                    &la.xn2[..mb * seq * h],
                    &mut arena.d_tokens_tmp[..mb * seq * h],
                    &mut layer_g.gate_up,
                    mb * seq,
                    h,
                    2 * ffn,
                );

                // RMSNorm 2 backward + residual into d_tokens (now holds d_x_mid)
                rmsnorm_backward_add(
                    &arena.d_tokens_tmp[..mb * seq * h],
                    &la.x_mid[..mb * seq * h],
                    &layer_w.n2,
                    &la.inv_rms2[..mb * seq],
                    mb * seq,
                    h,
                    &mut arena.d_tokens[..mb * seq * h],
                    &mut layer_g.n2,
                );

                // Attn out backward
                let (w_out, out_slot): (&[f32], Option<usize>) = if let Some(ref c) = cache {
                    (&c.layers[li].out[..h * h], c.layers[li].out_slot)
                } else {
                    quantize_dequantize_ste(&layer_w.out, h, h, quant_mode, &mut arena.wq_buf);
                    (&arena.wq_buf[..h * h], None)
                };
                let la = &arena.layers[li];
                linear_backward_cached(
                    &arena.d_tokens[..mb * seq * h],
                    w_out,
                    out_slot,
                    &la.attn_ctx[..mb * seq * h],
                    &mut arena.d_attn_ctx[..mb * seq * h],
                    &mut layer_g.out,
                    mb * seq,
                    h,
                    h,
                );

                // Full-sequence attention backward (parallel across micro-batch)
                arena.d_qkv[..mb * seq * 3 * h].fill(0.0);
                {
                    let qkv_all = &la.qkv[..mb * seq * 3 * h];
                    let dctx_all = &arena.d_attn_ctx[..mb * seq * h];
                    let probs_all = &la.attn_probs[..mb * nh * seq * seq];
                    let grid = model.grid_size;
                    let rel_len = 2 * grid - 1;
                    let rel_size = nh * rel_len;
                    let (drh_acc, drw_acc) = arena.d_qkv[..mb * seq * 3 * h]
                        .par_chunks_exact_mut(seq * 3 * h)
                        .enumerate()
                        .fold(
                            || (vec![0.0f32; rel_size], vec![0.0f32; rel_size]),
                            |mut rel_acc, (b, dqkv_b)| {
                                let qkv_b = &qkv_all[b * seq * 3 * h..(b + 1) * seq * 3 * h];
                                let dctx_b = &dctx_all[b * seq * h..(b + 1) * seq * h];
                                let mut dp = vec![0.0f32; seq];
                                for head in 0..nh {
                                    let h_off = head * hd;
                                    for qi in 0..seq {
                                        let q_h =
                                            &qkv_b[qi * 3 * h + h_off..qi * 3 * h + h_off + hd];
                                        let dctx_h = &dctx_b[qi * h + h_off..qi * h + h_off + hd];
                                        let p_off = ((b * nh + head) * seq + qi) * seq;
                                        let probs = &probs_all[p_off..p_off + seq];

                                        let mut dot_pw = 0.0f32;
                                        for ki in 0..seq {
                                            let v_h = &qkv_b[ki * 3 * h + 2 * h + h_off
                                                ..ki * 3 * h + 2 * h + h_off + hd];
                                            let dv_h = &mut dqkv_b[ki * 3 * h + 2 * h + h_off
                                                ..ki * 3 * h + 2 * h + h_off + hd];
                                            let p = probs[ki];
                                            let mut dval = 0.0f32;
                                            for dd in 0..hd {
                                                dval += dctx_h[dd] * v_h[dd];
                                                dv_h[dd] += p * dctx_h[dd];
                                            }
                                            dp[ki] = dval;
                                            dot_pw += p * dval;
                                        }
                                        for ki in 0..seq {
                                            let ds_unscaled = probs[ki] * (dp[ki] - dot_pw);
                                            if qi >= 1 && ki >= 1 {
                                                let q_idx = qi - 1;
                                                let k_idx = ki - 1;
                                                let dy =
                                                    (q_idx / grid) + (grid - 1) - (k_idx / grid);
                                                let dx =
                                                    (q_idx % grid) + (grid - 1) - (k_idx % grid);
                                                rel_acc.0[head * rel_len + dy] += ds_unscaled;
                                                rel_acc.1[head * rel_len + dx] += ds_unscaled;
                                            }
                                            let ds = ds_unscaled * attn_scale;
                                            let k_h = &qkv_b[ki * 3 * h + h + h_off
                                                ..ki * 3 * h + h + h_off + hd];
                                            for dd in 0..hd {
                                                dqkv_b[qi * 3 * h + h_off + dd] += ds * k_h[dd];
                                                dqkv_b[ki * 3 * h + h + h_off + dd] += ds * q_h[dd];
                                            }
                                        }
                                    }
                                }
                                rel_acc
                            },
                        )
                        .reduce(
                            || (vec![0.0f32; rel_size], vec![0.0f32; rel_size]),
                            |mut a, b| {
                                for i in 0..rel_size {
                                    a.0[i] += b.0[i];
                                    a.1[i] += b.1[i];
                                }
                                a
                            },
                        );
                    for i in 0..rel_size {
                        layer_g.rel_pos_h[i] += drh_acc[i];
                        layer_g.rel_pos_w[i] += drw_acc[i];
                    }
                }

                // QKV backward into d_xn1 (d_tokens_tmp) and layer_g.qkv
                let (w_qkv, qkv_slot): (&[f32], Option<usize>) = if let Some(ref c) = cache {
                    (&c.layers[li].qkv[..3 * h * h], c.layers[li].qkv_slot)
                } else {
                    quantize_dequantize_ste(&layer_w.qkv, 3 * h, h, quant_mode, &mut arena.wq_buf);
                    (&arena.wq_buf[..3 * h * h], None)
                };
                let la = &arena.layers[li];
                linear_backward_cached(
                    &arena.d_qkv[..mb * seq * 3 * h],
                    w_qkv,
                    qkv_slot,
                    &la.xn1[..mb * seq * h],
                    &mut arena.d_tokens_tmp[..mb * seq * h],
                    &mut layer_g.qkv,
                    mb * seq,
                    h,
                    3 * h,
                );

                // RMSNorm 1 backward + residual into d_tokens
                rmsnorm_backward_add(
                    &arena.d_tokens_tmp[..mb * seq * h],
                    &la.x_in[..mb * seq * h],
                    &layer_w.n1,
                    &la.inv_rms1[..mb * seq],
                    mb * seq,
                    h,
                    &mut arena.d_tokens[..mb * seq * h],
                    &mut layer_g.n1,
                );
            }
        }

        // 9. Backward through pos_emb, cls_tok, patch_embed_w
        let d_tok = &arena.d_tokens[..mb * seq * h];
        for b in 0..mb {
            let dt_b = &d_tok[b * seq * h..(b + 1) * seq * h];
            for i in 0..seq * h {
                grads.pos_emb[i] += dt_b[i];
            }
            for j in 0..h {
                grads.cls_tok[j] += dt_b[j];
            }
            // Copy patch token grads contiguously into d_tokens_tmp[b * n_patches * h..]
            arena.d_tokens_tmp[b * n_patches * h..(b + 1) * n_patches * h]
                .copy_from_slice(&dt_b[h..seq * h]);
        }
        matmul_tn_add(
            &arena.d_tokens_tmp[..mb * n_patches * h],
            &arena.patches[..mb * n_patches * patch_dim],
            &mut grads.patch_embed_w,
            h,
            patch_dim,
            mb * n_patches,
        );

        (loss_sum, correct)
    }

    /// Forward-only pass for a frozen teacher model on a micro-batch.
    /// Writes L2-normalized embeddings into `emb_out` `[mb, d]` and scaled logits into `logits_out` `[mb, n_classes]`.
    pub fn forward_teacher_microbatch(
        model: &TrainableModel,
        arena: &mut TrainArena,
        images: &[f32],
        mb: usize,
        cos_scale: f32,
        quant_mode: QuantMode,
        emb_out: &mut [f32],
        logits_out: &mut [f32],
    ) {
        assert!(mb <= arena.mb && mb > 0);
        let h = model.config.hidden;
        let nh = model.config.n_heads;
        let hd = model.head_dim;
        let attn_scale = 1.0 / (hd as f32).sqrt();
        let ffn = model.config.ffn;
        let d = model.config.embed_dim;
        let seq = model.seq_len;
        let n_patches = model.n_patches;
        let patch_dim = model.patch_dim;
        let eps = model.config.eps;
        let n_layers = model.layers.len();
        let n_classes = model.n_classes;

        patchify_batch(
            images,
            mb,
            model.config.img_size,
            model.config.patch_size,
            model.config.stride,
            model.config.padding,
            &mut arena.patches[..mb * n_patches * patch_dim],
        );

        {
            let x0 = &mut arena.layers[0].x_in[..mb * seq * h];
            let patches = &arena.patches[..mb * n_patches * patch_dim];
            let emb_patches = &mut arena.d_tokens_tmp[..mb * n_patches * h];
            matmul_nt(
                patches,
                &model.patch_embed_w,
                emb_patches,
                mb * n_patches,
                h,
                patch_dim,
            );
            for b in 0..mb {
                let dst = &mut x0[b * seq * h..(b + 1) * seq * h];
                dst[..h].copy_from_slice(&model.cls_tok);
                dst[h..seq * h].copy_from_slice(
                    &emb_patches[b * n_patches * h..(b + 1) * n_patches * h],
                );
                for i in 0..seq * h {
                    dst[i] += model.pos_emb[i];
                }
            }
        }

        for li in 0..n_layers {
            let layer_w = &model.layers[li];
            let cls_only = arena.layers[li].cls_only;
            {
                let la = &mut arena.layers[li];
                rmsnorm_forward(
                    &la.x_in[..mb * seq * h],
                    &layer_w.n1,
                    eps,
                    mb * seq,
                    h,
                    &mut la.xn1[..mb * seq * h],
                    &mut la.inv_rms1[..mb * seq],
                );
            }
            quantize_dequantize_ste(&layer_w.qkv, 3 * h, h, quant_mode, &mut arena.wq_buf);
            let w_qkv = &arena.wq_buf[..3 * h * h];

            if cls_only {
                let la = &mut arena.layers[li];
                let stride_b = h + seq * 2 * h;
                for b in 0..mb {
                    let xn1_b = &la.xn1[b * seq * h..(b + 1) * seq * h];
                    let qkv_b = &mut la.qkv[b * stride_b..(b + 1) * stride_b];
                    matmul_nt(&xn1_b[..h], &w_qkv[..h * h], &mut qkv_b[..h], 1, h, h);
                    matmul_nt(
                        xn1_b,
                        &w_qkv[h * h..3 * h * h],
                        &mut qkv_b[h..],
                        seq,
                        2 * h,
                        h,
                    );
                }
                la.attn_ctx[..mb * h].fill(0.0);
                for b in 0..mb {
                    let qkv_b = &la.qkv[b * stride_b..(b + 1) * stride_b];
                    let q_buf = &qkv_b[..h];
                    let kv_buf = &qkv_b[h..];
                    let ctx_b = &mut la.attn_ctx[b * h..(b + 1) * h];
                    for head in 0..nh {
                        let h_off = head * hd;
                        let q_h = &q_buf[h_off..h_off + hd];
                        let probs = &mut la.attn_probs
                            [(b * nh + head) * seq..(b * nh + head + 1) * seq];
                        let mut max_l = f32::NEG_INFINITY;
                        for s in 0..seq {
                            let k_h = &kv_buf[s * 2 * h + h_off..s * 2 * h + h_off + hd];
                            let mut dot = 0.0f32;
                            for dd in 0..hd {
                                dot += q_h[dd] * k_h[dd];
                            }
                            let val = dot * attn_scale;
                            probs[s] = val;
                            if val > max_l {
                                max_l = val;
                            }
                        }
                        let mut sum_e = 0.0f32;
                        for s in 0..seq {
                            let e = (probs[s] - max_l).exp();
                            probs[s] = e;
                            sum_e += e;
                        }
                        let inv_s = 1.0 / sum_e;
                        for s in 0..seq {
                            let w = probs[s] * inv_s;
                            let v_h =
                                &kv_buf[s * 2 * h + h + h_off..s * 2 * h + h + h_off + hd];
                            for dd in 0..hd {
                                ctx_b[h_off + dd] += w * v_h[dd];
                            }
                        }
                    }
                }
                quantize_dequantize_ste(&layer_w.out, h, h, quant_mode, &mut arena.wq_buf);
                let w_out = &arena.wq_buf[..h * h];
                let la = &mut arena.layers[li];
                matmul_nt(&la.attn_ctx[..mb * h], w_out, &mut la.x_mid[..mb * h], mb, h, h);
                for b in 0..mb {
                    for j in 0..h {
                        la.x_mid[b * h + j] += la.x_in[b * seq * h + j];
                    }
                }
                rmsnorm_forward(
                    &la.x_mid[..mb * h],
                    &layer_w.n2,
                    eps,
                    mb,
                    h,
                    &mut la.xn2[..mb * h],
                    &mut la.inv_rms2[..mb],
                );
                quantize_dequantize_ste(&layer_w.gate_up, 2 * ffn, h, quant_mode, &mut arena.wq_buf);
                let w_gu = &arena.wq_buf[..2 * ffn * h];
                let la = &mut arena.layers[li];
                matmul_nt(&la.xn2[..mb * h], w_gu, &mut la.gate_up[..mb * 2 * ffn], mb, 2 * ffn, h);
                swiglu_forward(&la.gate_up[..mb * 2 * ffn], mb, ffn, &mut la.mlp_act[..mb * ffn]);
                quantize_dequantize_ste(&layer_w.down, h, ffn, quant_mode, &mut arena.wq_buf);
                let w_down = &arena.wq_buf[..h * ffn];
                let la = &mut arena.layers[li];
                matmul_nt(
                    &la.mlp_act[..mb * ffn],
                    w_down,
                    &mut arena.final_cls_in[..mb * h],
                    mb,
                    h,
                    ffn,
                );
                for i in 0..mb * h {
                    arena.final_cls_in[i] += la.x_mid[i];
                }
            } else {
                {
                    let la = &mut arena.layers[li];
                    matmul_nt(
                        &la.xn1[..mb * seq * h],
                        w_qkv,
                        &mut la.qkv[..mb * seq * 3 * h],
                        mb * seq,
                        3 * h,
                        h,
                    );
                }
                {
                    let la = &mut arena.layers[li];
                    la.attn_ctx[..mb * seq * h].fill(0.0);
                    let grid = model.grid_size;
                    let rel_len = 2 * grid - 1;
                    let rel_h = &layer_w.rel_pos_h;
                    let rel_w = &layer_w.rel_pos_w;
                    for b in 0..mb {
                        let qkv_b = &la.qkv[b * seq * 3 * h..(b + 1) * seq * 3 * h];
                        let ctx_b = &mut la.attn_ctx[b * seq * h..(b + 1) * seq * h];
                        for head in 0..nh {
                            let h_off = head * hd;
                            for qi in 0..seq {
                                let q_h = &qkv_b[qi * 3 * h + h_off..qi * 3 * h + h_off + hd];
                                let p_off = ((b * nh + head) * seq + qi) * seq;
                                let probs = &mut la.attn_probs[p_off..p_off + seq];
                                let mut max_l = f32::NEG_INFINITY;
                                for ki in 0..seq {
                                    let k_h = &qkv_b
                                        [ki * 3 * h + h + h_off..ki * 3 * h + h + h_off + hd];
                                    let mut dot = 0.0f32;
                                    for dd in 0..hd {
                                        dot += q_h[dd] * k_h[dd];
                                    }
                                    let mut val = dot * attn_scale;
                                    if qi >= 1 && ki >= 1 {
                                        let q_idx = qi - 1;
                                        let k_idx = ki - 1;
                                        let dy = (q_idx / grid) + (grid - 1) - (k_idx / grid);
                                        let dx = (q_idx % grid) + (grid - 1) - (k_idx % grid);
                                        val += rel_h[head * rel_len + dy]
                                            + rel_w[head * rel_len + dx];
                                    }
                                    probs[ki] = val;
                                    if val > max_l {
                                        max_l = val;
                                    }
                                }
                                let mut sum_e = 0.0f32;
                                for ki in 0..seq {
                                    let e = (probs[ki] - max_l).exp();
                                    probs[ki] = e;
                                    sum_e += e;
                                }
                                let inv_s = 1.0 / sum_e;
                                let out_h = &mut ctx_b[qi * h + h_off..qi * h + h_off + hd];
                                for ki in 0..seq {
                                    let w = probs[ki] * inv_s;
                                    let v_h = &qkv_b[ki * 3 * h + 2 * h + h_off
                                        ..ki * 3 * h + 2 * h + h_off + hd];
                                    for dd in 0..hd {
                                        out_h[dd] += w * v_h[dd];
                                    }
                                }
                            }
                        }
                    }
                }
                quantize_dequantize_ste(&layer_w.out, h, h, quant_mode, &mut arena.wq_buf);
                let w_out = &arena.wq_buf[..h * h];
                {
                    let la = &mut arena.layers[li];
                    matmul_nt(
                        &la.attn_ctx[..mb * seq * h],
                        w_out,
                        &mut la.x_mid[..mb * seq * h],
                        mb * seq,
                        h,
                        h,
                    );
                    for i in 0..mb * seq * h {
                        la.x_mid[i] += la.x_in[i];
                    }
                    rmsnorm_forward(
                        &la.x_mid[..mb * seq * h],
                        &layer_w.n2,
                        eps,
                        mb * seq,
                        h,
                        &mut la.xn2[..mb * seq * h],
                        &mut la.inv_rms2[..mb * seq],
                    );
                }
                quantize_dequantize_ste(&layer_w.gate_up, 2 * ffn, h, quant_mode, &mut arena.wq_buf);
                let w_gu = &arena.wq_buf[..2 * ffn * h];
                {
                    let la = &mut arena.layers[li];
                    matmul_nt(
                        &la.xn2[..mb * seq * h],
                        w_gu,
                        &mut la.gate_up[..mb * seq * 2 * ffn],
                        mb * seq,
                        2 * ffn,
                        h,
                    );
                    swiglu_forward(
                        &la.gate_up[..mb * seq * 2 * ffn],
                        mb * seq,
                        ffn,
                        &mut la.mlp_act[..mb * seq * ffn],
                    );
                }
                quantize_dequantize_ste(&layer_w.down, h, ffn, quant_mode, &mut arena.wq_buf);
                let w_down = &arena.wq_buf[..h * ffn];
                if li + 1 < n_layers {
                    let (left, right) = arena.layers.split_at_mut(li + 1);
                    let la = &left[li];
                    let next_la = &mut right[0];
                    matmul_nt(
                        &la.mlp_act[..mb * seq * ffn],
                        w_down,
                        &mut next_la.x_in[..mb * seq * h],
                        mb * seq,
                        h,
                        ffn,
                    );
                    for i in 0..mb * seq * h {
                        next_la.x_in[i] += la.x_mid[i];
                    }
                } else {
                    let la = &arena.layers[li];
                    matmul_nt(
                        &la.mlp_act[..mb * seq * ffn],
                        w_down,
                        &mut arena.d_tokens_tmp[..mb * seq * h],
                        mb * seq,
                        h,
                        ffn,
                    );
                    for b in 0..mb {
                        for j in 0..h {
                            arena.final_cls_in[b * h + j] =
                                arena.d_tokens_tmp[b * seq * h + j] + la.x_mid[b * seq * h + j];
                        }
                    }
                }
            }
        }

        rmsnorm_forward(
            &arena.final_cls_in[..mb * h],
            &model.norm_w,
            eps,
            mb,
            h,
            &mut arena.final_xn[..mb * h],
            &mut arena.final_inv_rms[..mb],
        );
        if let Some(proj) = &model.embed_proj_w {
            matmul_nt(
                &arena.final_xn[..mb * h],
                proj,
                &mut arena.emb_pre[..mb * d],
                mb,
                d,
                h,
            );
        } else {
            arena.emb_pre[..mb * d].copy_from_slice(&arena.final_xn[..mb * d]);
        }
        l2_norm_forward(
            &arena.emb_pre[..mb * d],
            mb,
            d,
            emb_out,
            &mut arena.emb_inv_norm[..mb],
        );

        for c in 0..n_classes {
            let p_row = &model.prototypes[c * d..(c + 1) * d];
            let mut sq = 0.0f32;
            for &v in p_row {
                sq += v * v;
            }
            let inv_n = 1.0 / sq.sqrt().max(1e-12);
            for b in 0..mb {
                let e_row = &emb_out[b * d..(b + 1) * d];
                let mut dot = 0.0f32;
                for j in 0..d {
                    dot += e_row[j] * p_row[j];
                }
                logits_out[b * n_classes + c] = dot * inv_n * cos_scale;
            }
        }
    }

    /// Execute one full training step on an in-memory batch `(images, labels)` using micro-batching.
    pub fn train_step_batch(
        &mut self,
        images: &[f32],
        labels: &[u32],
        teacher_logits: Option<&[f32]>,
    ) -> StepMetrics {
        self.train_step_batch_with_teacher(images, labels, teacher_logits, None, None)
    }

    /// Execute one full training step with optional precomputed teacher logits/embeddings or a live frozen teacher.
    pub fn train_step_batch_with_teacher(
        &mut self,
        images: &[f32],
        labels: &[u32],
        teacher_logits: Option<&[f32]>,
        teacher_embs: Option<&[f32]>,
        live_teacher: Option<&mut TeacherDistiller>,
    ) -> StepMetrics {
        self.train_step_batch_with_teacher_and_flags(
            images,
            labels,
            None,
            teacher_logits,
            teacher_embs,
            live_teacher,
        )
    }

    /// Execute one full training step with optional per-sample `is_vn_hard` flags for asymmetric distillation.
    pub fn train_step_batch_with_teacher_and_flags(
        &mut self,
        images: &[f32],
        labels: &[u32],
        is_vn_hard: Option<&[bool]>,
        teacher_logits: Option<&[f32]>,
        teacher_embs: Option<&[f32]>,
        mut live_teacher: Option<&mut TeacherDistiller>,
    ) -> StepMetrics {
        let t0 = Instant::now();
        let total_b = labels.len();
        let img_area = self.model.config.img_size * self.model.config.img_size;
        let mb_cap = self.arena.mb;
        let n_classes = self.model.n_classes;
        let d = self.model.config.embed_dim;

        let lr = self.cfg.lr_at(self.step);
        let margin = self.cfg.margin_at(self.step);

        if !self.quant_frozen {
            if let Some(freeze_start) = self.cfg.freeze_start_step() {
                if self.step >= freeze_start {
                    if let Some(ref shadow) = self.ema_shadow {
                        self.model.load_quant_linear_weights(shadow);
                    }
                    self.quant_frozen = true;
                }
            }
        }

        // Fast path: 100% device-resident Vulkan training step
        let vk_live_teacher_ready = live_teacher.is_none()
            || self.vk_trainer.as_ref().is_some_and(|vk| vk.has_teacher());
        if compute_device() != ComputeDevice::Cpu
            && vk_live_teacher_ready
            && teacher_embs.is_none()
            && self.vk_trainer.is_some()
        {
            let use_kl_u32: Option<Vec<u32>> = is_vn_hard.map(|flags| {
                flags.iter().map(|&hard| if hard { 0u32 } else { 1u32 }).collect()
            });
            let vk = self.vk_trainer.as_mut().unwrap();
            if let Ok((total_loss, total_correct)) = vk.train_step(
                images,
                labels,
                use_kl_u32.as_deref(),
                teacher_logits,
                lr,
                margin,
                self.quant_frozen,
            ) {
                self.step += 1;
                let elapsed = t0.elapsed().as_secs_f64().max(1e-9);
                return StepMetrics {
                    step: self.step,
                    loss: total_loss / total_b as f32,
                    acc: total_correct as f32 / total_b as f32,
                    lr,
                    margin,
                    samples_per_sec: total_b as f64 / elapsed,
                    rss_mb: current_rss_mb(),
                };
            }
        }

        self.grads.zero_in_place();
        self.weight_cache.prepare(&self.model, self.cfg.quant_mode);

        let mut total_loss = 0.0f32;
        let mut total_correct = 0usize;
        let mut start = 0usize;
        while start < total_b {
            let end = (start + mb_cap).min(total_b);
            let cur_mb = end - start;
            let img_slice = &images[start * img_area..end * img_area];

            let (t_logits_slice, t_embs_slice) = if let Some(ref mut td) = live_teacher {
                let (embs, logits) = td.forward_microbatch(img_slice, cur_mb);
                (Some(logits), Some(embs))
            } else {
                (
                    teacher_logits.map(|t| &t[start * n_classes..end * n_classes]),
                    teacher_embs.map(|t| &t[start * d..end * d]),
                )
            };

            let (l_sum, corr) = Self::forward_backward_microbatch_with_cache(
                &self.model,
                &mut self.arena,
                &mut self.grads,
                Some(&mut self.weight_cache),
                img_slice,
                &labels[start..end],
                is_vn_hard.map(|f| &f[start..end]),
                t_logits_slice,
                t_embs_slice,
                total_b,
                self.cfg.cos_scale,
                margin,
                self.cfg.quant_mode,
                self.cfg.kl_temp,
                self.cfg.kl_alpha,
                self.cfg.cos_weight,
                self.cfg.label_smoothing,
            );
            total_loss += l_sum;
            total_correct += corr;
            start = end;
        }

        self.weight_cache.finalize_proto_grads(&mut self.grads, d);

        self.optim.update(
            &mut self.model,
            &mut self.grads,
            lr,
            self.cfg.weight_decay,
            self.cfg.beta1,
            self.cfg.beta2,
            self.cfg.adam_eps,
            self.cfg.grad_clip,
            self.quant_frozen,
        );

        if let Some(ref mut shadow) = self.ema_shadow {
            self.model
                .update_ema_shadow(shadow, self.cfg.ema_decay, self.quant_frozen);
        }

        self.step += 1;
        let elapsed = t0.elapsed().as_secs_f64().max(1e-9);
        StepMetrics {
            step: self.step,
            loss: total_loss / total_b as f32,
            acc: total_correct as f32 / total_b as f32,
            lr,
            margin,
            samples_per_sec: total_b as f64 / elapsed,
            rss_mb: current_rss_mb(),
        }
    }

    /// Stream one on-the-fly batch from `ocr-render::BatchStreamer` and run a training step.
    pub fn train_step_stream(&mut self, streamer: &BatchStreamer, chars: &[char]) -> StepMetrics {
        self.train_step_stream_distilled(streamer, chars, None)
    }

    /// Stream one on-the-fly batch and run a training step with an optional frozen teacher.
    pub fn train_step_stream_distilled(
        &mut self,
        streamer: &BatchStreamer,
        chars: &[char],
        teacher: Option<&mut TeacherDistiller>,
    ) -> StepMetrics {
        let seed = self
            .cfg
            .seed
            .wrapping_add((self.step as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let (pixels, labels, is_vn_hard) =
            streamer.render_batch_with_flags(chars, self.cfg.batch_size, seed);
        let hard_flags = if self.cfg.asymmetric_distill {
            Some(is_vn_hard.as_slice())
        } else {
            None
        };
        self.train_step_batch_with_teacher_and_flags(&pixels, &labels, hard_flags, None, None, teacher)
    }
}

/// Frozen teacher model + reusable micro-batch scratch for zero-allocation distilled QAT.
pub struct TeacherDistiller {
    pub model: TrainableModel,
    pub arena: TrainArena,
    pub quant_mode: QuantMode,
    pub cos_scale: f32,
    emb_buf: Vec<f32>,
    logits_buf: Vec<f32>,
}

impl TeacherDistiller {
    pub fn new(model: TrainableModel, micro_batch: usize, quant_mode: QuantMode) -> Self {
        let mb = micro_batch.max(1);
        let cos_scale = model.config.cos_scale;
        let d = model.config.embed_dim;
        let n_classes = model.n_classes;
        let arena = TrainArena::new(&model, mb);
        Self {
            model,
            arena,
            quant_mode,
            cos_scale,
            emb_buf: vec![0.0; mb * d],
            logits_buf: vec![0.0; mb * n_classes],
        }
    }

    pub fn forward_microbatch(&mut self, images: &[f32], mb: usize) -> (&[f32], &[f32]) {
        let d = self.model.config.embed_dim;
        let n_classes = self.model.n_classes;
        Trainer::forward_teacher_microbatch(
            &self.model,
            &mut self.arena,
            images,
            mb,
            self.cos_scale,
            self.quant_mode,
            &mut self.emb_buf[..mb * d],
            &mut self.logits_buf[..mb * n_classes],
        );
        (&self.emb_buf[..mb * d], &self.logits_buf[..mb * n_classes])
    }
}
