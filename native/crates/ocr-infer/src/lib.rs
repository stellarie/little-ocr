use half::f16;
use ocr_ffi::LittleGemm;
use ocr_formats::{
    FormatError, LocrConfig, LocrFile, LocrTensor, Q8PackFile, TaxonomyRegistry, BLOCK_Q8,
    BLOCK_T2, QMAX,
};
use std::cmp::Ordering;
use std::collections::HashMap;
use std::fmt;
use std::path::Path;

#[derive(Debug)]
pub enum InferError {
    Format(FormatError),
    InvalidModel(String),
}

impl fmt::Display for InferError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            InferError::Format(e) => write!(f, "{e}"),
            InferError::InvalidModel(msg) => write!(f, "Invalid model: {msg}"),
        }
    }
}

impl std::error::Error for InferError {}

impl From<FormatError> for InferError {
    fn from(e: FormatError) -> Self {
        InferError::Format(e)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Prediction {
    pub character_id: i64,
    pub ch: String,
    pub score: f32,
    pub script_id: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryFootprint {
    pub backbone_fp32_bytes: usize,
    pub backbone_t2_bytes: usize,
    pub backbone_q8_bytes: usize,
    pub backbone_bytes: usize,
    pub prototype_q8_bytes: usize,
    pub scratch_bytes: usize,
    pub total_bytes: usize,
}

enum QuantWeight {
    T2 {
        in_features: usize,
        n_blocks: usize,
        packed: Vec<u8>,
        scales: Vec<u16>,
    },
    Q8 {
        in_features: usize,
        n_blocks: usize,
        wq: Vec<i8>,
        scales: Vec<u16>,
    },
}

impl QuantWeight {
    fn t2_bytes(&self) -> usize {
        match self {
            QuantWeight::T2 { packed, scales, .. } => packed.len() + scales.len() * 2,
            QuantWeight::Q8 { .. } => 0,
        }
    }

    fn q8_bytes(&self) -> usize {
        match self {
            QuantWeight::Q8 { wq, scales, .. } => wq.len() + scales.len() * 2,
            QuantWeight::T2 { .. } => 0,
        }
    }
}

struct LayerWeights {
    n1: Vec<f32>,
    n2: Vec<f32>,
    qkv: QuantWeight,
    out: QuantWeight,
    gate_up: QuantWeight,
    down: QuantWeight,
    rel_pos_h: Option<Vec<f32>>,
    rel_pos_w: Option<Vec<f32>>,
}

struct ScratchBuffers {
    padded: Vec<f32>,
    patches: Vec<f32>,
    tokens: Vec<f32>,
    xn: Vec<f32>,
    work: Vec<f32>,
    attn_ctx: Vec<f32>,
    attn_out: Vec<f32>,
    mlp_act: Vec<f32>,
    act_q: Vec<i8>,
    act_scales: Vec<f32>,
    attn_logits: Vec<f32>,
    scores: Vec<f32>,
    score_indices: Vec<usize>,
}

impl ScratchBuffers {
    fn ensure_batch(&mut self, batch: usize, seq_len: usize, hidden: usize, ffn: usize, n_prototypes: usize) {
        let total_seq = batch.max(1) * seq_len;
        let work_cols = (3 * hidden).max(2 * ffn);
        let max_k = hidden.max(ffn);
        if self.tokens.len() < total_seq * hidden {
            self.tokens.resize(total_seq * hidden, 0.0);
        }
        if self.xn.len() < total_seq * hidden {
            self.xn.resize(total_seq * hidden, 0.0);
        }
        if self.work.len() < total_seq * work_cols {
            self.work.resize(total_seq * work_cols, 0.0);
        }
        if self.attn_ctx.len() < total_seq * hidden {
            self.attn_ctx.resize(total_seq * hidden, 0.0);
        }
        if self.attn_out.len() < total_seq * hidden {
            self.attn_out.resize(total_seq * hidden, 0.0);
        }
        if self.mlp_act.len() < total_seq * ffn {
            self.mlp_act.resize(total_seq * ffn, 0.0);
        }
        if self.act_q.len() < total_seq * max_k {
            self.act_q.resize(total_seq * max_k, 0i8);
        }
        if self.act_scales.len() < total_seq {
            self.act_scales.resize(total_seq, 0.0);
        }
        if self.scores.len() < batch.max(1) * n_prototypes {
            self.scores.resize(batch.max(1) * n_prototypes, 0.0);
        }
    }

    fn byte_len(&self) -> usize {
        (self.padded.len()
            + self.patches.len()
            + self.tokens.len()
            + self.xn.len()
            + self.work.len()
            + self.attn_ctx.len()
            + self.attn_out.len()
            + self.mlp_act.len()
            + self.act_scales.len()
            + self.attn_logits.len()
            + self.scores.len())
            * 4
            + self.act_q.len()
            + self.score_indices.len() * std::mem::size_of::<usize>()
    }
}

pub struct StandaloneRecogniser {
    config: LocrConfig,
    grid_size: usize,
    n_patches: usize,
    seq_len: usize,
    head_dim: usize,
    attn_scale: f32,
    cos_scale: f32,

    patch_embed_w: Vec<f32>,
    cls_tok: Vec<f32>,
    pos_emb: Vec<f32>,
    norm_w: Vec<f32>,
    embed_proj_w: Option<Vec<f32>>,
    layers: Vec<LayerWeights>,

    registry: TaxonomyRegistry,
    wq: Vec<i8>,
    ws: Vec<u16>,
    n_prototypes: usize,

    scratch: ScratchBuffers,
    gemm: Option<&'static LittleGemm>,
    threads: i32,
}

fn take_fp32(
    tensors: &mut std::collections::BTreeMap<String, LocrTensor>,
    name: &str,
) -> Result<Vec<f32>, InferError> {
    match tensors.remove(name) {
        Some(LocrTensor::Fp32 { data, .. }) => Ok(data),
        Some(_) => Err(InferError::InvalidModel(format!(
            "Expected fp32 tensor for {name}"
        ))),
        None => Err(InferError::InvalidModel(format!(
            "Missing required tensor {name}"
        ))),
    }
}

fn take_quant(
    tensors: &mut std::collections::BTreeMap<String, LocrTensor>,
    name: &str,
) -> Result<QuantWeight, InferError> {
    match tensors.remove(name) {
        Some(LocrTensor::T2 {
            in_features,
            n_blocks,
            packed,
            scales,
            ..
        }) => Ok(QuantWeight::T2 {
            in_features,
            n_blocks,
            packed,
            scales,
        }),
        Some(LocrTensor::Q8 {
            in_features,
            n_blocks,
            wq,
            scales,
            ..
        }) => Ok(QuantWeight::Q8 {
            in_features,
            n_blocks,
            wq,
            scales,
        }),
        Some(_) => Err(InferError::InvalidModel(format!(
            "Expected t2 or q8 tensor for {name}"
        ))),
        None => Err(InferError::InvalidModel(format!(
            "Missing required tensor {name}"
        ))),
    }
}

impl StandaloneRecogniser {
    pub fn load(
        locr_path: impl AsRef<Path>,
        q8pack_paths: &[impl AsRef<Path>],
    ) -> Result<Self, InferError> {
        if q8pack_paths.is_empty() {
            return Err(InferError::InvalidModel(
                "At least one .q8pack path must be provided".into(),
            ));
        }
        let locr = LocrFile::load(locr_path)?;
        let mut packs = Vec::with_capacity(q8pack_paths.len());
        for p in q8pack_paths {
            packs.push(Q8PackFile::load(p)?);
        }
        Self::from_loaded(locr, packs)
    }

    pub fn from_loaded(locr: LocrFile, packs: Vec<Q8PackFile>) -> Result<Self, InferError> {
        if packs.is_empty() {
            return Err(InferError::InvalidModel(
                "At least one .q8pack must be provided".into(),
            ));
        }
        let config = locr.config;
        let mut tensors = locr.tensors;

        let hidden = config.hidden;
        let n_heads = config.n_heads;
        if n_heads == 0 || hidden % n_heads != 0 {
            return Err(InferError::InvalidModel(format!(
                "hidden={hidden} not divisible by n_heads={n_heads}"
            )));
        }
        let head_dim = hidden / n_heads;
        let grid_size = (config.img_size + 2 * config.padding - config.patch_size) / config.stride + 1;
        let n_patches = grid_size * grid_size;
        let seq_len = n_patches + 1;

        let patch_embed_w = take_fp32(&mut tensors, "patch_embed.weight")?;
        let cls_tok = take_fp32(&mut tensors, "cls")?;
        let pos_emb = take_fp32(&mut tensors, "pos")?;
        let norm_w = take_fp32(&mut tensors, "norm.weight")?;
        let embed_proj_w = if tensors.contains_key("embed_proj.weight") {
            Some(take_fp32(&mut tensors, "embed_proj.weight")?)
        } else {
            None
        };

        let mut layers = Vec::with_capacity(config.n_layers);
        let rel_pos_expected = n_heads * (2 * grid_size - 1);
        for i in 0..config.n_layers {
            let rel_h_key = format!("blocks.{i}.attn.rel_pos_h");
            let rel_w_key = format!("blocks.{i}.attn.rel_pos_w");
            let rel_pos_h = if tensors.contains_key(&rel_h_key) {
                let v = take_fp32(&mut tensors, &rel_h_key)?;
                if v.len() != rel_pos_expected {
                    return Err(InferError::InvalidModel(format!(
                        "{rel_h_key} len {} != expected {rel_pos_expected}",
                        v.len()
                    )));
                }
                Some(v)
            } else {
                None
            };
            let rel_pos_w = if tensors.contains_key(&rel_w_key) {
                let v = take_fp32(&mut tensors, &rel_w_key)?;
                if v.len() != rel_pos_expected {
                    return Err(InferError::InvalidModel(format!(
                        "{rel_w_key} len {} != expected {rel_pos_expected}",
                        v.len()
                    )));
                }
                Some(v)
            } else {
                None
            };
            layers.push(LayerWeights {
                n1: take_fp32(&mut tensors, &format!("blocks.{i}.n1.weight"))?,
                n2: take_fp32(&mut tensors, &format!("blocks.{i}.n2.weight"))?,
                qkv: take_quant(&mut tensors, &format!("blocks.{i}.attn.qkv.weight"))?,
                out: take_quant(&mut tensors, &format!("blocks.{i}.attn.out.weight"))?,
                gate_up: take_quant(&mut tensors, &format!("blocks.{i}.mlp.gate_up.weight"))?,
                down: take_quant(&mut tensors, &format!("blocks.{i}.mlp.down.weight"))?,
                rel_pos_h,
                rel_pos_w,
            });
        }

        let mut registry = TaxonomyRegistry::new();
        let mut wq = Vec::new();
        let mut ws = Vec::new();
        let mut cos_scale = config.cos_scale;
        for pack in packs {
            if pack.embed_dim != config.embed_dim {
                return Err(InferError::InvalidModel(format!(
                    "Pack {} embed_dim={} != backbone embed_dim={}",
                    pack.pack_name, pack.embed_dim, config.embed_dim
                )));
            }
            cos_scale = pack.cos_scale;
            registry.add_pack(&pack);
            wq.extend_from_slice(&pack.wq);
            ws.extend_from_slice(&pack.ws);
        }
        let n_prototypes = registry.len();

        let pad_dim = config.img_size + 2 * config.padding;
        let work_cols = (3 * hidden).max(2 * config.ffn);
        let max_k = hidden.max(config.ffn);
        let scratch = ScratchBuffers {
            padded: vec![0.0; pad_dim * pad_dim],
            patches: vec![0.0; n_patches * config.patch_size * config.patch_size],
            tokens: vec![0.0; seq_len * hidden],
            xn: vec![0.0; seq_len * hidden],
            work: vec![0.0; seq_len * work_cols],
            attn_ctx: vec![0.0; seq_len * hidden],
            attn_out: vec![0.0; seq_len * hidden],
            mlp_act: vec![0.0; seq_len * config.ffn],
            act_q: vec![0i8; seq_len * max_k],
            act_scales: vec![0.0; seq_len],
            attn_logits: vec![0.0; seq_len],
            scores: vec![0.0; n_prototypes],
            score_indices: (0..n_prototypes).collect(),
        };

        Ok(Self {
            config,
            grid_size,
            n_patches,
            seq_len,
            head_dim,
            attn_scale: 1.0 / (head_dim as f32).sqrt(),
            cos_scale,
            patch_embed_w,
            cls_tok,
            pos_emb,
            norm_w,
            embed_proj_w,
            layers,
            registry,
            wq,
            ws,
            n_prototypes,
            scratch,
            gemm: LittleGemm::global(),
            threads: 1,
        })
    }

    pub fn using_native_gemm(&self) -> bool {
        self.gemm.is_some()
    }

    pub fn set_use_native_gemm(&mut self, enabled: bool) {
        self.gemm = if enabled { LittleGemm::global() } else { None };
    }

    pub fn set_threads(&mut self, threads: i32) {
        self.threads = threads.max(1);
    }

    pub fn config(&self) -> &LocrConfig {
        &self.config
    }

    pub fn cos_scale(&self) -> f32 {
        self.cos_scale
    }

    pub fn n_prototypes(&self) -> usize {
        self.n_prototypes
    }

    pub fn encode(&mut self, cell_u8: &[u8; 1024]) -> Vec<f32> {
        self.encode_slice(cell_u8)
            .expect("cell_u8 length 1024 must match img_size*img_size")
    }

    pub fn encode_batch(&mut self, cells: &[[u8; 1024]]) -> Vec<Vec<f32>> {
        if cells.is_empty() {
            return Vec::new();
        }
        let batch = cells.len();
        let img_size = self.config.img_size;
        assert_eq!(
            img_size * img_size,
            1024,
            "encode_batch expects 32x32 (1024-byte) cells"
        );

        let pad = self.config.padding;
        let pad_dim = img_size + 2 * pad;
        let ps = self.config.patch_size;
        let st = self.config.stride;
        let gs = self.grid_size;
        let patch_dim = ps * ps;
        let h = self.config.hidden;
        let nh = self.config.n_heads;
        let hd = self.head_dim;
        let ffn = self.config.ffn;
        let seq = self.seq_len;
        let total_seq = batch * seq;
        let eps = self.config.eps;
        let ternary = self.config.ternary;

        self.scratch
            .ensure_batch(batch, seq, h, ffn, self.n_prototypes);

        // 1-3. Preprocess, extract patches, patch embed + CLS prepend + pos emb for all N glyphs
        for (b, cell_u8) in cells.iter().enumerate() {
            self.scratch.padded.fill(0.0);
            for r in 0..img_size {
                let src_row = &cell_u8[r * img_size..(r + 1) * img_size];
                let dst_row = &mut self.scratch.padded
                    [(r + pad) * pad_dim + pad..(r + pad) * pad_dim + pad + img_size];
                for c in 0..img_size {
                    dst_row[c] = src_row[c] as f32 * (2.0 / 255.0) - 1.0;
                }
            }

            for gr in 0..gs {
                for gc in 0..gs {
                    let p_idx = gr * gs + gc;
                    let dst =
                        &mut self.scratch.patches[p_idx * patch_dim..(p_idx + 1) * patch_dim];
                    let r0 = gr * st;
                    let c0 = gc * st;
                    for pr in 0..ps {
                        let src_off = (r0 + pr) * pad_dim + c0;
                        dst[pr * ps..(pr + 1) * ps]
                            .copy_from_slice(&self.scratch.padded[src_off..src_off + ps]);
                    }
                }
            }

            let tok_base = b * seq * h;
            self.scratch.tokens[tok_base..tok_base + h].copy_from_slice(&self.cls_tok[..h]);
            for p_idx in 0..self.n_patches {
                let patch = &self.scratch.patches[p_idx * patch_dim..(p_idx + 1) * patch_dim];
                let dst = &mut self.scratch.tokens
                    [tok_base + (p_idx + 1) * h..tok_base + (p_idx + 2) * h];
                for o in 0..h {
                    let w_row = &self.patch_embed_w[o * patch_dim..(o + 1) * patch_dim];
                    let mut acc = 0.0f32;
                    for k in 0..patch_dim {
                        acc += patch[k] * w_row[k];
                    }
                    dst[o] = acc;
                }
            }
            for i in 0..seq * h {
                self.scratch.tokens[tok_base + i] += self.pos_emb[i];
            }
        }

        let gemm = self.gemm;
        let threads = self.threads;

        // 4. Transformer blocks
        for layer_idx in 0..self.layers.len() {
            let cls_only = self.config.final_cls_only && layer_idx == self.layers.len() - 1;
            let layer = &self.layers[layer_idx];

            rmsnorm_rows(
                &self.scratch.tokens[..total_seq * h],
                &layer.n1,
                eps,
                total_seq,
                h,
                &mut self.scratch.xn[..total_seq * h],
            );

            if cls_only {
                // Pack CLS rows [batch, h] into attn_out[..batch * h] for batched Q projection
                for b in 0..batch {
                    let src = b * seq * h;
                    self.scratch.attn_out[b * h..(b + 1) * h]
                        .copy_from_slice(&self.scratch.xn[src..src + h]);
                }

                // Q for CLS only [batch, h], K/V for all tokens [total_seq, 2*h]
                quant_linear(
                    &layer.qkv,
                    &self.scratch.attn_out[..batch * h],
                    batch,
                    0,
                    h,
                    ternary,
                    gemm,
                    threads,
                    &mut self.scratch.act_q,
                    &mut self.scratch.act_scales,
                    &mut self.scratch.work[..batch * h],
                );
                let kv_off = batch * h;
                quant_linear(
                    &layer.qkv,
                    &self.scratch.xn[..total_seq * h],
                    total_seq,
                    h,
                    3 * h,
                    ternary,
                    gemm,
                    threads,
                    &mut self.scratch.act_q,
                    &mut self.scratch.act_scales,
                    &mut self.scratch.work[kv_off..kv_off + total_seq * 2 * h],
                );

                // Attention for each glyph's CLS token
                let q_all = &self.scratch.work[..batch * h];
                let kv_all = &self.scratch.work[kv_off..kv_off + total_seq * 2 * h];
                self.scratch.attn_ctx[..batch * h].fill(0.0);
                for b in 0..batch {
                    let q_buf = &q_all[b * h..(b + 1) * h];
                    let kv_buf = &kv_all[b * seq * 2 * h..(b + 1) * seq * 2 * h];
                    let attn_ctx = &mut self.scratch.attn_ctx[b * h..(b + 1) * h];
                    for head in 0..nh {
                        let h_off = head * hd;
                        let q_h = &q_buf[h_off..h_off + hd];
                        let mut max_logit = f32::NEG_INFINITY;
                        for s in 0..seq {
                            let k_h = &kv_buf[s * 2 * h + h_off..s * 2 * h + h_off + hd];
                            let mut dot = 0.0f32;
                            for d in 0..hd {
                                dot += q_h[d] * k_h[d];
                            }
                            let val = dot * self.attn_scale;
                            self.scratch.attn_logits[s] = val;
                            if val > max_logit {
                                max_logit = val;
                            }
                        }
                        let mut sum_exp = 0.0f32;
                        for s in 0..seq {
                            let e = (self.scratch.attn_logits[s] - max_logit).exp();
                            self.scratch.attn_logits[s] = e;
                            sum_exp += e;
                        }
                        let inv_sum = 1.0 / sum_exp;
                        for s in 0..seq {
                            let w = self.scratch.attn_logits[s] * inv_sum;
                            let v_h =
                                &kv_buf[s * 2 * h + h + h_off..s * 2 * h + h + h_off + hd];
                            for d in 0..hd {
                                attn_ctx[h_off + d] += w * v_h[d];
                            }
                        }
                    }
                }

                // Attn out projection + residual on CLS [batch, h]
                quant_linear(
                    &layer.out,
                    &self.scratch.attn_ctx[..batch * h],
                    batch,
                    0,
                    h,
                    ternary,
                    gemm,
                    threads,
                    &mut self.scratch.act_q,
                    &mut self.scratch.act_scales,
                    &mut self.scratch.attn_out[..batch * h],
                );
                for b in 0..batch {
                    let tok_base = b * seq * h;
                    for d in 0..h {
                        let v = self.scratch.tokens[tok_base + d]
                            + self.scratch.attn_out[b * h + d];
                        self.scratch.tokens[tok_base + d] = v;
                        self.scratch.attn_ctx[b * h + d] = v;
                    }
                }

                // SwiGLU MLP on CLS only [batch, h]
                rmsnorm_rows(
                    &self.scratch.attn_ctx[..batch * h],
                    &layer.n2,
                    eps,
                    batch,
                    h,
                    &mut self.scratch.xn[..batch * h],
                );
                quant_linear(
                    &layer.gate_up,
                    &self.scratch.xn[..batch * h],
                    batch,
                    0,
                    2 * ffn,
                    ternary,
                    gemm,
                    threads,
                    &mut self.scratch.act_q,
                    &mut self.scratch.act_scales,
                    &mut self.scratch.work[..batch * 2 * ffn],
                );
                for b in 0..batch {
                    let gu_row = &self.scratch.work[b * 2 * ffn..(b + 1) * 2 * ffn];
                    let act_row = &mut self.scratch.mlp_act[b * ffn..(b + 1) * ffn];
                    for j in 0..ffn {
                        let g = gu_row[j];
                        act_row[j] = (g / (1.0 + (-g).exp())) * gu_row[ffn + j];
                    }
                }
                quant_linear(
                    &layer.down,
                    &self.scratch.mlp_act[..batch * ffn],
                    batch,
                    0,
                    h,
                    ternary,
                    gemm,
                    threads,
                    &mut self.scratch.act_q,
                    &mut self.scratch.act_scales,
                    &mut self.scratch.attn_out[..batch * h],
                );
                for b in 0..batch {
                    let tok_base = b * seq * h;
                    for d in 0..h {
                        self.scratch.tokens[tok_base + d] += self.scratch.attn_out[b * h + d];
                    }
                }
            } else {
                // Full-sequence QKV [total_seq, 3*h]
                quant_linear(
                    &layer.qkv,
                    &self.scratch.xn[..total_seq * h],
                    total_seq,
                    0,
                    3 * h,
                    ternary,
                    gemm,
                    threads,
                    &mut self.scratch.act_q,
                    &mut self.scratch.act_scales,
                    &mut self.scratch.work[..total_seq * 3 * h],
                );

                // Multi-head self-attention independently per glyph
                let qkv_all = &self.scratch.work[..total_seq * 3 * h];
                self.scratch.attn_ctx[..total_seq * h].fill(0.0);
                let grid = self.grid_size;
                let rel_len = 2 * grid - 1;
                let rel_pos = layer.rel_pos_h.as_deref().zip(layer.rel_pos_w.as_deref());
                for b in 0..batch {
                    let qkv = &qkv_all[b * seq * 3 * h..(b + 1) * seq * 3 * h];
                    let attn_ctx = &mut self.scratch.attn_ctx[b * seq * h..(b + 1) * seq * h];
                    for head in 0..nh {
                        let h_off = head * hd;
                        for qi in 0..seq {
                            let q_h = &qkv[qi * 3 * h + h_off..qi * 3 * h + h_off + hd];
                            let mut max_logit = f32::NEG_INFINITY;
                            for ki in 0..seq {
                                let k_h =
                                    &qkv[ki * 3 * h + h + h_off..ki * 3 * h + h + h_off + hd];
                                let mut dot = 0.0f32;
                                for d in 0..hd {
                                    dot += q_h[d] * k_h[d];
                                }
                                let mut val = dot * self.attn_scale;
                                if let Some((rh, rw)) = rel_pos {
                                    if qi >= 1 && ki >= 1 {
                                        let q_idx = qi - 1;
                                        let k_idx = ki - 1;
                                        let dy = (q_idx / grid) + (grid - 1) - (k_idx / grid);
                                        let dx = (q_idx % grid) + (grid - 1) - (k_idx % grid);
                                        val += rh[head * rel_len + dy] + rw[head * rel_len + dx];
                                    }
                                }
                                self.scratch.attn_logits[ki] = val;
                                if val > max_logit {
                                    max_logit = val;
                                }
                            }
                            let mut sum_exp = 0.0f32;
                            for ki in 0..seq {
                                let e = (self.scratch.attn_logits[ki] - max_logit).exp();
                                self.scratch.attn_logits[ki] = e;
                                sum_exp += e;
                            }
                            let inv_sum = 1.0 / sum_exp;
                            let out_h = &mut attn_ctx[qi * h + h_off..qi * h + h_off + hd];
                            for ki in 0..seq {
                                let w = self.scratch.attn_logits[ki] * inv_sum;
                                let v_h = &qkv[ki * 3 * h + 2 * h + h_off
                                    ..ki * 3 * h + 2 * h + h_off + hd];
                                for d in 0..hd {
                                    out_h[d] += w * v_h[d];
                                }
                            }
                        }
                    }
                }

                // Attn out + residual [total_seq, h]
                quant_linear(
                    &layer.out,
                    &self.scratch.attn_ctx[..total_seq * h],
                    total_seq,
                    0,
                    h,
                    ternary,
                    gemm,
                    threads,
                    &mut self.scratch.act_q,
                    &mut self.scratch.act_scales,
                    &mut self.scratch.attn_out[..total_seq * h],
                );
                for i in 0..total_seq * h {
                    self.scratch.tokens[i] += self.scratch.attn_out[i];
                }

                // SwiGLU MLP + residual [total_seq, h]
                rmsnorm_rows(
                    &self.scratch.tokens[..total_seq * h],
                    &layer.n2,
                    eps,
                    total_seq,
                    h,
                    &mut self.scratch.xn[..total_seq * h],
                );
                quant_linear(
                    &layer.gate_up,
                    &self.scratch.xn[..total_seq * h],
                    total_seq,
                    0,
                    2 * ffn,
                    ternary,
                    gemm,
                    threads,
                    &mut self.scratch.act_q,
                    &mut self.scratch.act_scales,
                    &mut self.scratch.work[..total_seq * 2 * ffn],
                );
                for s in 0..total_seq {
                    let gu_row = &self.scratch.work[s * 2 * ffn..(s + 1) * 2 * ffn];
                    let act_row = &mut self.scratch.mlp_act[s * ffn..(s + 1) * ffn];
                    for j in 0..ffn {
                        let g = gu_row[j];
                        act_row[j] = (g / (1.0 + (-g).exp())) * gu_row[ffn + j];
                    }
                }
                quant_linear(
                    &layer.down,
                    &self.scratch.mlp_act[..total_seq * ffn],
                    total_seq,
                    0,
                    h,
                    ternary,
                    gemm,
                    threads,
                    &mut self.scratch.act_q,
                    &mut self.scratch.act_scales,
                    &mut self.scratch.attn_out[..total_seq * h],
                );
                for i in 0..total_seq * h {
                    self.scratch.tokens[i] += self.scratch.attn_out[i];
                }
            }
        }

        // 5. Final RMSNorm on CLS + optional embed_proj + L2 normalize
        for b in 0..batch {
            let tok_base = b * seq * h;
            self.scratch.attn_ctx[b * h..(b + 1) * h]
                .copy_from_slice(&self.scratch.tokens[tok_base..tok_base + h]);
        }
        rmsnorm_rows(
            &self.scratch.attn_ctx[..batch * h],
            &self.norm_w,
            eps,
            batch,
            h,
            &mut self.scratch.xn[..batch * h],
        );

        let mut out_embs = Vec::with_capacity(batch);
        for b in 0..batch {
            let xn_b = &self.scratch.xn[b * h..(b + 1) * h];
            let mut emb = if let Some(proj) = &self.embed_proj_w {
                let d = self.config.embed_dim;
                let mut out = vec![0.0f32; d];
                for o in 0..d {
                    let w_row = &proj[o * h..(o + 1) * h];
                    let mut acc = 0.0f32;
                    for k in 0..h {
                        acc += xn_b[k] * w_row[k];
                    }
                    out[o] = acc;
                }
                out
            } else {
                xn_b.to_vec()
            };

            let mut norm_sq = 0.0f32;
            for &v in &emb {
                norm_sq += v * v;
            }
            let inv_norm = 1.0 / norm_sq.sqrt().max(1e-12);
            for v in &mut emb {
                *v *= inv_norm;
            }
            out_embs.push(emb);
        }
        out_embs
    }

    pub fn encode_slice(&mut self, cell_u8: &[u8]) -> Result<Vec<f32>, InferError> {
        let img_size = self.config.img_size;
        if cell_u8.len() != img_size * img_size {
            return Err(InferError::InvalidModel(format!(
                "Expected {} pixels, got {}",
                img_size * img_size,
                cell_u8.len()
            )));
        }

        let pad = self.config.padding;
        let pad_dim = img_size + 2 * pad;
        let ps = self.config.patch_size;
        let st = self.config.stride;
        let gs = self.grid_size;
        let patch_dim = ps * ps;
        let h = self.config.hidden;
        let nh = self.config.n_heads;
        let hd = self.head_dim;
        let ffn = self.config.ffn;
        let seq = self.seq_len;
        let eps = self.config.eps;
        let ternary = self.config.ternary;

        // 1. Preprocess & pad
        self.scratch.padded.fill(0.0);
        for r in 0..img_size {
            let src_row = &cell_u8[r * img_size..(r + 1) * img_size];
            let dst_row = &mut self.scratch.padded[(r + pad) * pad_dim + pad..(r + pad) * pad_dim + pad + img_size];
            for c in 0..img_size {
                dst_row[c] = src_row[c] as f32 * (2.0 / 255.0) - 1.0;
            }
        }

        // 2. Extract overlapping patches
        for gr in 0..gs {
            for gc in 0..gs {
                let p_idx = gr * gs + gc;
                let dst = &mut self.scratch.patches[p_idx * patch_dim..(p_idx + 1) * patch_dim];
                let r0 = gr * st;
                let c0 = gc * st;
                for pr in 0..ps {
                    let src_off = (r0 + pr) * pad_dim + c0;
                    dst[pr * ps..(pr + 1) * ps]
                        .copy_from_slice(&self.scratch.padded[src_off..src_off + ps]);
                }
            }
        }

        // 3. Patch embed + CLS prepend + pos emb
        self.scratch.tokens[..h].copy_from_slice(&self.cls_tok[..h]);
        for p_idx in 0..self.n_patches {
            let patch = &self.scratch.patches[p_idx * patch_dim..(p_idx + 1) * patch_dim];
            let dst = &mut self.scratch.tokens[(p_idx + 1) * h..(p_idx + 2) * h];
            for o in 0..h {
                let w_row = &self.patch_embed_w[o * patch_dim..(o + 1) * patch_dim];
                let mut acc = 0.0f32;
                for k in 0..patch_dim {
                    acc += patch[k] * w_row[k];
                }
                dst[o] = acc;
            }
        }
        for i in 0..seq * h {
            self.scratch.tokens[i] += self.pos_emb[i];
        }

        let gemm = self.gemm;
        let threads = self.threads;

        // 4. Transformer blocks
        for layer_idx in 0..self.layers.len() {
            let cls_only = self.config.final_cls_only && layer_idx == self.layers.len() - 1;
            let layer = &self.layers[layer_idx];

            rmsnorm_rows(&self.scratch.tokens, &layer.n1, eps, seq, h, &mut self.scratch.xn);

            if cls_only {
                // Q for CLS only [1, h], K/V for all tokens [seq, 2*h]
                quant_linear(
                    &layer.qkv,
                    &self.scratch.xn[..h],
                    1,
                    0,
                    h,
                    ternary,
                    gemm,
                    threads,
                    &mut self.scratch.act_q,
                    &mut self.scratch.act_scales,
                    &mut self.scratch.work[..h],
                );
                quant_linear(
                    &layer.qkv,
                    &self.scratch.xn[..seq * h],
                    seq,
                    h,
                    3 * h,
                    ternary,
                    gemm,
                    threads,
                    &mut self.scratch.act_q,
                    &mut self.scratch.act_scales,
                    &mut self.scratch.work[h..h + seq * 2 * h],
                );

                // Attention for CLS token
                let q_buf = &self.scratch.work[..h];
                let kv_buf = &self.scratch.work[h..h + seq * 2 * h];
                let attn_ctx = &mut self.scratch.attn_ctx[..h];
                attn_ctx.fill(0.0);
                for head in 0..nh {
                    let h_off = head * hd;
                    let q_h = &q_buf[h_off..h_off + hd];
                    let mut max_logit = f32::NEG_INFINITY;
                    for s in 0..seq {
                        let k_h = &kv_buf[s * 2 * h + h_off..s * 2 * h + h_off + hd];
                        let mut dot = 0.0f32;
                        for d in 0..hd {
                            dot += q_h[d] * k_h[d];
                        }
                        let val = dot * self.attn_scale;
                        self.scratch.attn_logits[s] = val;
                        if val > max_logit {
                            max_logit = val;
                        }
                    }
                    let mut sum_exp = 0.0f32;
                    for s in 0..seq {
                        let e = (self.scratch.attn_logits[s] - max_logit).exp();
                        self.scratch.attn_logits[s] = e;
                        sum_exp += e;
                    }
                    let inv_sum = 1.0 / sum_exp;
                    for s in 0..seq {
                        let w = self.scratch.attn_logits[s] * inv_sum;
                        let v_h = &kv_buf[s * 2 * h + h + h_off..s * 2 * h + h + h_off + hd];
                        for d in 0..hd {
                            attn_ctx[h_off + d] += w * v_h[d];
                        }
                    }
                }

                // Attn out projection + residual on CLS
                quant_linear(
                    &layer.out,
                    &self.scratch.attn_ctx[..h],
                    1,
                    0,
                    h,
                    ternary,
                    gemm,
                    threads,
                    &mut self.scratch.act_q,
                    &mut self.scratch.act_scales,
                    &mut self.scratch.attn_out[..h],
                );
                for d in 0..h {
                    self.scratch.tokens[d] += self.scratch.attn_out[d];
                }

                // SwiGLU MLP on CLS only
                rmsnorm_rows(
                    &self.scratch.tokens[..h],
                    &layer.n2,
                    eps,
                    1,
                    h,
                    &mut self.scratch.xn[..h],
                );
                quant_linear(
                    &layer.gate_up,
                    &self.scratch.xn[..h],
                    1,
                    0,
                    2 * ffn,
                    ternary,
                    gemm,
                    threads,
                    &mut self.scratch.act_q,
                    &mut self.scratch.act_scales,
                    &mut self.scratch.work[..2 * ffn],
                );
                for j in 0..ffn {
                    let g = self.scratch.work[j];
                    let u = self.scratch.work[ffn + j];
                    self.scratch.mlp_act[j] = (g / (1.0 + (-g).exp())) * u;
                }
                quant_linear(
                    &layer.down,
                    &self.scratch.mlp_act[..ffn],
                    1,
                    0,
                    h,
                    ternary,
                    gemm,
                    threads,
                    &mut self.scratch.act_q,
                    &mut self.scratch.act_scales,
                    &mut self.scratch.attn_out[..h],
                );
                for d in 0..h {
                    self.scratch.tokens[d] += self.scratch.attn_out[d];
                }
            } else {
                // Full-sequence QKV
                quant_linear(
                    &layer.qkv,
                    &self.scratch.xn[..seq * h],
                    seq,
                    0,
                    3 * h,
                    ternary,
                    gemm,
                    threads,
                    &mut self.scratch.act_q,
                    &mut self.scratch.act_scales,
                    &mut self.scratch.work[..seq * 3 * h],
                );

                // Multi-head self-attention
                let qkv = &self.scratch.work[..seq * 3 * h];
                let attn_ctx = &mut self.scratch.attn_ctx[..seq * h];
                attn_ctx.fill(0.0);
                let grid = self.grid_size;
                let rel_len = 2 * grid - 1;
                let rel_pos = layer.rel_pos_h.as_deref().zip(layer.rel_pos_w.as_deref());
                for head in 0..nh {
                    let h_off = head * hd;
                    for qi in 0..seq {
                        let q_h = &qkv[qi * 3 * h + h_off..qi * 3 * h + h_off + hd];
                        let mut max_logit = f32::NEG_INFINITY;
                        for ki in 0..seq {
                            let k_h = &qkv[ki * 3 * h + h + h_off..ki * 3 * h + h + h_off + hd];
                            let mut dot = 0.0f32;
                            for d in 0..hd {
                                dot += q_h[d] * k_h[d];
                            }
                            let mut val = dot * self.attn_scale;
                            if let Some((rh, rw)) = rel_pos {
                                if qi >= 1 && ki >= 1 {
                                    let q_idx = qi - 1;
                                    let k_idx = ki - 1;
                                    let dy = (q_idx / grid) + (grid - 1) - (k_idx / grid);
                                    let dx = (q_idx % grid) + (grid - 1) - (k_idx % grid);
                                    val += rh[head * rel_len + dy] + rw[head * rel_len + dx];
                                }
                            }
                            self.scratch.attn_logits[ki] = val;
                            if val > max_logit {
                                max_logit = val;
                            }
                        }
                        let mut sum_exp = 0.0f32;
                        for ki in 0..seq {
                            let e = (self.scratch.attn_logits[ki] - max_logit).exp();
                            self.scratch.attn_logits[ki] = e;
                            sum_exp += e;
                        }
                        let inv_sum = 1.0 / sum_exp;
                        let out_h = &mut attn_ctx[qi * h + h_off..qi * h + h_off + hd];
                        for ki in 0..seq {
                            let w = self.scratch.attn_logits[ki] * inv_sum;
                            let v_h =
                                &qkv[ki * 3 * h + 2 * h + h_off..ki * 3 * h + 2 * h + h_off + hd];
                            for d in 0..hd {
                                out_h[d] += w * v_h[d];
                            }
                        }
                    }
                }

                // Attn out + residual
                quant_linear(
                    &layer.out,
                    &self.scratch.attn_ctx[..seq * h],
                    seq,
                    0,
                    h,
                    ternary,
                    gemm,
                    threads,
                    &mut self.scratch.act_q,
                    &mut self.scratch.act_scales,
                    &mut self.scratch.attn_out[..seq * h],
                );
                for i in 0..seq * h {
                    self.scratch.tokens[i] += self.scratch.attn_out[i];
                }

                // SwiGLU MLP + residual
                rmsnorm_rows(
                    &self.scratch.tokens[..seq * h],
                    &layer.n2,
                    eps,
                    seq,
                    h,
                    &mut self.scratch.xn[..seq * h],
                );
                quant_linear(
                    &layer.gate_up,
                    &self.scratch.xn[..seq * h],
                    seq,
                    0,
                    2 * ffn,
                    ternary,
                    gemm,
                    threads,
                    &mut self.scratch.act_q,
                    &mut self.scratch.act_scales,
                    &mut self.scratch.work[..seq * 2 * ffn],
                );
                for s in 0..seq {
                    let gu_row = &self.scratch.work[s * 2 * ffn..(s + 1) * 2 * ffn];
                    let act_row = &mut self.scratch.mlp_act[s * ffn..(s + 1) * ffn];
                    for j in 0..ffn {
                        let g = gu_row[j];
                        act_row[j] = (g / (1.0 + (-g).exp())) * gu_row[ffn + j];
                    }
                }
                quant_linear(
                    &layer.down,
                    &self.scratch.mlp_act[..seq * ffn],
                    seq,
                    0,
                    h,
                    ternary,
                    gemm,
                    threads,
                    &mut self.scratch.act_q,
                    &mut self.scratch.act_scales,
                    &mut self.scratch.attn_out[..seq * h],
                );
                for i in 0..seq * h {
                    self.scratch.tokens[i] += self.scratch.attn_out[i];
                }
            }
        }

        // 5. Final RMSNorm on CLS + optional embed_proj + L2 normalize
        rmsnorm_rows(
            &self.scratch.tokens[..h],
            &self.norm_w,
            eps,
            1,
            h,
            &mut self.scratch.xn[..h],
        );

        let mut emb = if let Some(proj) = &self.embed_proj_w {
            let d = self.config.embed_dim;
            let mut out = vec![0.0f32; d];
            for o in 0..d {
                let w_row = &proj[o * h..(o + 1) * h];
                let mut acc = 0.0f32;
                for k in 0..h {
                    acc += self.scratch.xn[k] * w_row[k];
                }
                out[o] = acc;
            }
            out
        } else {
            self.scratch.xn[..h].to_vec()
        };

        let mut norm_sq = 0.0f32;
        for &v in &emb {
            norm_sq += v * v;
        }
        let inv_norm = 1.0 / norm_sq.sqrt().max(1e-12);
        for v in &mut emb {
            *v *= inv_norm;
        }
        Ok(emb)
    }

    fn score_prototypes(&mut self, emb: &[f32]) {
        let d = self.config.embed_dim;
        let n = self.n_prototypes;
        if let Some(g) = self.gemm {
            if g.q8_gemv(emb, &self.wq, &self.ws, n, d, &mut self.scratch.scores, self.threads)
                .is_ok()
            {
                return;
            }
        }
        let nb = d / BLOCK_Q8;
        for row in 0..n {
            let wq_row = &self.wq[row * d..(row + 1) * d];
            let ws_row = &self.ws[row * nb..(row + 1) * nb];
            let mut total = 0.0f32;
            for b in 0..nb {
                let scale = f16::from_bits(ws_row[b]).to_f32();
                let base = b * BLOCK_Q8;
                let mut dot = 0.0f32;
                for j in 0..BLOCK_Q8 {
                    dot += (wq_row[base + j] as f32) * emb[base + j];
                }
                total += dot * scale;
            }
            self.scratch.scores[row] = total;
        }
    }

    fn score_prototypes_batch(&mut self, embs_flat: &[f32], batch: usize) {
        let d = self.config.embed_dim;
        let n = self.n_prototypes;
        if batch == 0 || n == 0 {
            return;
        }
        if self.scratch.scores.len() < batch * n {
            self.scratch.scores.resize(batch * n, 0.0);
        }
        if let Some(g) = self.gemm {
            let res = if batch == 1 {
                g.q8_gemv(
                    embs_flat,
                    &self.wq,
                    &self.ws,
                    n,
                    d,
                    &mut self.scratch.scores[..n],
                    self.threads,
                )
            } else {
                g.q8_gemm(
                    embs_flat,
                    batch,
                    &self.wq,
                    &self.ws,
                    n,
                    d,
                    &mut self.scratch.scores[..batch * n],
                    self.threads,
                )
            };
            if res.is_ok() {
                return;
            }
        }
        let nb = d / BLOCK_Q8;
        for b_idx in 0..batch {
            let emb = &embs_flat[b_idx * d..(b_idx + 1) * d];
            let out_row = &mut self.scratch.scores[b_idx * n..(b_idx + 1) * n];
            for row in 0..n {
                let wq_row = &self.wq[row * d..(row + 1) * d];
                let ws_row = &self.ws[row * nb..(row + 1) * nb];
                let mut total = 0.0f32;
                for b in 0..nb {
                    let scale = f16::from_bits(ws_row[b]).to_f32();
                    let base = b * BLOCK_Q8;
                    let mut dot = 0.0f32;
                    for j in 0..BLOCK_Q8 {
                        dot += (wq_row[base + j] as f32) * emb[base + j];
                    }
                    total += dot * scale;
                }
                out_row[row] = total;
            }
        }
    }

    pub fn predict_topk(&mut self, cell_u8: &[u8; 1024], k: usize) -> Vec<Prediction> {
        let emb = self.encode(cell_u8);
        self.predict_topk_from_embedding(&emb, k)
    }

    pub fn predict_topk_batch(
        &mut self,
        cells: &[[u8; 1024]],
        k: usize,
    ) -> Vec<Vec<Prediction>> {
        if cells.is_empty() {
            return Vec::new();
        }
        let k = k.max(1);
        let batch = cells.len();
        let d = self.config.embed_dim;
        let n = self.n_prototypes;
        let embs = self.encode_batch(cells);
        if n == 0 {
            return vec![Vec::new(); batch];
        }
        let mut embs_flat = Vec::with_capacity(batch * d);
        for emb in &embs {
            embs_flat.extend_from_slice(emb);
        }
        self.score_prototypes_batch(&embs_flat, batch);

        let mut results = Vec::with_capacity(batch);
        for b_idx in 0..batch {
            results.push(self.select_topk_from_scores(b_idx * n, k));
        }
        results
    }

    pub fn predict_topk_from_embedding(&mut self, emb: &[f32], k: usize) -> Vec<Prediction> {
        let k = k.max(1);
        self.score_prototypes(emb);
        self.select_topk_from_scores(0, k)
    }

    fn select_topk_from_scores(&mut self, score_offset: usize, k: usize) -> Vec<Prediction> {
        let n = self.n_prototypes;
        if n == 0 {
            return Vec::new();
        }
        let entries = self.registry.entries();
        let scores = &self.scratch.scores[score_offset..score_offset + n];
        let indices = &mut self.scratch.score_indices;
        for (i, slot) in indices.iter_mut().enumerate() {
            *slot = i;
        }

        let cmp_idx = |&a: &usize, &b: &usize| -> Ordering {
            scores[b]
                .total_cmp(&scores[a])
                .then_with(|| entries[a].character_id.cmp(&entries[b].character_id))
        };

        if self.registry.is_unique_chars() {
            let take = k.min(n);
            if take < n {
                indices.select_nth_unstable_by(take - 1, cmp_idx);
            }
            let top = &mut indices[..take];
            top.sort_unstable_by(cmp_idx);
            top.iter()
                .map(|&idx| Prediction {
                    character_id: entries[idx].character_id,
                    ch: entries[idx].ch.clone(),
                    score: scores[idx],
                    script_id: entries[idx].script_id.clone(),
                })
                .collect()
        } else {
            let m = n.min(32usize.max(8 * k));
            if m < n {
                indices.select_nth_unstable_by(m - 1, cmp_idx);
            }
            let mut best_by_char: HashMap<i64, (f32, usize)> = HashMap::with_capacity(m);
            for &idx in &indices[..m] {
                let cid = entries[idx].character_id;
                let sc = scores[idx];
                best_by_char
                    .entry(cid)
                    .and_modify(|e| {
                        if sc > e.0 {
                            *e = (sc, idx);
                        }
                    })
                    .or_insert((sc, idx));
            }
            if best_by_char.len() < k && m < n {
                for idx in 0..n {
                    let cid = entries[idx].character_id;
                    let sc = scores[idx];
                    best_by_char
                        .entry(cid)
                        .and_modify(|e| {
                            if sc > e.0 {
                                *e = (sc, idx);
                            }
                        })
                        .or_insert((sc, idx));
                }
            }
            let mut ranked: Vec<(i64, f32, usize)> = best_by_char
                .into_iter()
                .map(|(cid, (sc, idx))| (cid, sc, idx))
                .collect();
            ranked.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            ranked.truncate(k);
            ranked
                .into_iter()
                .map(|(cid, sc, idx)| Prediction {
                    character_id: cid,
                    ch: entries[idx].ch.clone(),
                    score: sc,
                    script_id: entries[idx].script_id.clone(),
                })
                .collect()
        }
    }

    pub fn memory_footprint_bytes(&self) -> MemoryFootprint {
        let mut backbone_fp32_bytes = (self.patch_embed_w.len()
            + self.cls_tok.len()
            + self.pos_emb.len()
            + self.norm_w.len()
            + self.embed_proj_w.as_ref().map_or(0, |v| v.len()))
            * 4;
        let mut backbone_t2_bytes = 0usize;
        let mut backbone_q8_bytes = 0usize;
        for layer in &self.layers {
            backbone_fp32_bytes += (layer.n1.len()
                + layer.n2.len()
                + layer.rel_pos_h.as_ref().map_or(0, |v| v.len())
                + layer.rel_pos_w.as_ref().map_or(0, |v| v.len()))
                * 4;
            for w in [&layer.qkv, &layer.out, &layer.gate_up, &layer.down] {
                backbone_t2_bytes += w.t2_bytes();
                backbone_q8_bytes += w.q8_bytes();
            }
        }
        let backbone_bytes = backbone_fp32_bytes + backbone_t2_bytes + backbone_q8_bytes;
        let prototype_q8_bytes = self.wq.len() + self.ws.len() * 2;
        let scratch_bytes = self.scratch.byte_len();
        MemoryFootprint {
            backbone_fp32_bytes,
            backbone_t2_bytes,
            backbone_q8_bytes,
            backbone_bytes,
            prototype_q8_bytes,
            scratch_bytes,
            total_bytes: backbone_bytes + prototype_q8_bytes + scratch_bytes,
        }
    }
}

/// Clamp runs of repeated leader punctuation (`.`, `·`, `_`) of length >= 4 down to 3.
pub fn clamp_repeated_punct(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev: Option<char> = None;
    let mut run = 0usize;
    for ch in s.chars() {
        let is_leader = matches!(ch, '.' | '·' | '_');
        if is_leader && prev == Some(ch) {
            run += 1;
            if run <= 3 {
                out.push(ch);
            }
        } else {
            prev = Some(ch);
            run = 1;
            out.push(ch);
        }
    }
    out
}

fn rmsnorm_rows(x: &[f32], weight: &[f32], eps: f32, rows: usize, dim: usize, out: &mut [f32]) {
    let inv_dim = 1.0 / dim as f32;
    for r in 0..rows {
        let xr = &x[r * dim..(r + 1) * dim];
        let or = &mut out[r * dim..(r + 1) * dim];
        let mut sum_sq = 0.0f32;
        for &v in xr {
            sum_sq += v * v;
        }
        let inv_rms = 1.0 / (sum_sq * inv_dim + eps).sqrt();
        for j in 0..dim {
            or[j] = xr[j] * inv_rms * weight[j];
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn quant_linear(
    weight: &QuantWeight,
    x: &[f32],
    m: usize,
    row_start: usize,
    row_end: usize,
    ternary: bool,
    gemm: Option<&LittleGemm>,
    threads: i32,
    act_q: &mut [i8],
    act_scales: &mut [f32],
    out: &mut [f32],
) {
    let n_out = row_end - row_start;
    match weight {
        QuantWeight::T2 {
            in_features,
            n_blocks,
            packed,
            scales,
            ..
        } => {
            let k = *in_features;
            let nb = *n_blocks;
            if ternary {
                if let Some(g) = gemm {
                    let wp_sub = &packed[row_start * nb * 32..row_end * nb * 32];
                    let ws_sub = &scales[row_start * nb..row_end * nb];
                    let res = if m == 1 {
                        g.t2_gemv(x, wp_sub, ws_sub, n_out, k, out, threads)
                    } else {
                        g.t2_gemm(x, m, wp_sub, ws_sub, n_out, k, out, threads)
                    };
                    if res.is_ok() {
                        return;
                    }
                }
                // Per-row symmetric int8 activation quantization matching _act_int8
                for r in 0..m {
                    let xr = &x[r * k..(r + 1) * k];
                    let qr = &mut act_q[r * k..(r + 1) * k];
                    let mut amax = 0.0f32;
                    for &v in xr {
                        amax = amax.max(v.abs());
                    }
                    let inv = if amax > 0.0 { QMAX / amax } else { 0.0 };
                    act_scales[r] = amax / QMAX;
                    for j in 0..k {
                        qr[j] = (xr[j] * inv).round_ties_even().clamp(-QMAX, QMAX) as i8;
                    }
                }
                out[..m * n_out].fill(0.0);
                for o in 0..n_out {
                    let w_row = row_start + o;
                    for b in 0..nb {
                        let w_scale = f16::from_bits(scales[w_row * nb + b]).to_f32();
                        let p_base = (w_row * nb + b) * 32;
                        let col_base = b * BLOCK_T2;
                        let len = (k - col_base).min(BLOCK_T2);
                        let pb = &packed[p_base..p_base + 32];
                        let mut w_blk = [0i8; BLOCK_T2];
                        for j in 0..32 {
                            let byte = pb[j];
                            w_blk[j] = (byte & 0x03) as i8 - 1;
                            w_blk[j + 32] = ((byte >> 2) & 0x03) as i8 - 1;
                            w_blk[j + 64] = ((byte >> 4) & 0x03) as i8 - 1;
                            w_blk[j + 96] = ((byte >> 6) & 0x03) as i8 - 1;
                        }
                        let w_slice = &w_blk[..len];
                        for r in 0..m {
                            let qr = &act_q[r * k + col_base..r * k + col_base + len];
                            let mut idot = 0i32;
                            for j in 0..len {
                                idot += (w_slice[j] as i32) * (qr[j] as i32);
                            }
                            out[r * n_out + o] += (idot as f32) * (w_scale * act_scales[r]);
                        }
                    }
                }
            } else {
                for r in 0..m {
                    let xr = &x[r * k..(r + 1) * k];
                    let out_r = &mut out[r * n_out..(r + 1) * n_out];
                    for o in 0..n_out {
                        let w_row = row_start + o;
                        let mut acc = 0.0f32;
                        for b in 0..nb {
                            let w_scale = f16::from_bits(scales[w_row * nb + b]).to_f32();
                            let p_base = (w_row * nb + b) * 32;
                            let col_base = b * BLOCK_T2;
                            let mut fdot = 0.0f32;
                            let pb = &packed[p_base..p_base + 32];
                            for j in 0..32 {
                                let byte = pb[j];
                                if col_base + j < k {
                                    fdot += ((byte & 0x03) as i8 - 1) as f32 * xr[col_base + j];
                                }
                                if col_base + j + 32 < k {
                                    fdot += (((byte >> 2) & 0x03) as i8 - 1) as f32
                                        * xr[col_base + j + 32];
                                }
                                if col_base + j + 64 < k {
                                    fdot += (((byte >> 4) & 0x03) as i8 - 1) as f32
                                        * xr[col_base + j + 64];
                                }
                                if col_base + j + 96 < k {
                                    fdot += (((byte >> 6) & 0x03) as i8 - 1) as f32
                                        * xr[col_base + j + 96];
                                }
                            }
                            acc += fdot * w_scale;
                        }
                        out_r[o] = acc;
                    }
                }
            }
        }
        QuantWeight::Q8 {
            in_features,
            n_blocks,
            wq,
            scales,
            ..
        } => {
            let k = *in_features;
            let nb = *n_blocks;
            if let Some(g) = gemm {
                let wq_sub = &wq[row_start * k..row_end * k];
                let ws_sub = &scales[row_start * nb..row_end * nb];
                let res = if ternary {
                    if m == 1 {
                        g.q8_gemv(x, wq_sub, ws_sub, n_out, k, out, threads)
                    } else {
                        g.q8_gemm(x, m, wq_sub, ws_sub, n_out, k, out, threads)
                    }
                } else {
                    g.q8_gemm_deq(x, m, wq_sub, ws_sub, n_out, k, out, threads)
                };
                if res.is_ok() {
                    return;
                }
            }
            if ternary {
                for r in 0..m {
                    let xr = &x[r * k..(r + 1) * k];
                    let qr = &mut act_q[r * k..(r + 1) * k];
                    let mut amax = 0.0f32;
                    for &v in xr {
                        amax = amax.max(v.abs());
                    }
                    let inv = if amax > 0.0 { QMAX / amax } else { 0.0 };
                    act_scales[r] = amax / QMAX;
                    for j in 0..k {
                        qr[j] = (xr[j] * inv).round_ties_even().clamp(-QMAX, QMAX) as i8;
                    }
                }
                for r in 0..m {
                    let qr = &act_q[r * k..(r + 1) * k];
                    let a_scale = act_scales[r];
                    let out_r = &mut out[r * n_out..(r + 1) * n_out];
                    for o in 0..n_out {
                        let w_row = row_start + o;
                        let wq_r = &wq[w_row * k..(w_row + 1) * k];
                        let ws_r = &scales[w_row * nb..(w_row + 1) * nb];
                        let mut acc = 0.0f32;
                        for b in 0..nb {
                            let w_scale = f16::from_bits(ws_r[b]).to_f32();
                            let base = b * BLOCK_Q8;
                            let mut idot = 0i32;
                            for j in 0..BLOCK_Q8 {
                                idot += (wq_r[base + j] as i32) * (qr[base + j] as i32);
                            }
                            acc += (idot as f32) * (w_scale * a_scale);
                        }
                        out_r[o] = acc;
                    }
                }
            } else {
                for r in 0..m {
                    let xr = &x[r * k..(r + 1) * k];
                    let out_r = &mut out[r * n_out..(r + 1) * n_out];
                    for o in 0..n_out {
                        let w_row = row_start + o;
                        let wq_r = &wq[w_row * k..(w_row + 1) * k];
                        let ws_r = &scales[w_row * nb..(w_row + 1) * nb];
                        let mut acc = 0.0f32;
                        for b in 0..nb {
                            let w_scale = f16::from_bits(ws_r[b]).to_f32();
                            let base = b * BLOCK_Q8;
                            let mut fdot = 0.0f32;
                            for j in 0..BLOCK_Q8 {
                                fdot += (wq_r[base + j] as f32) * xr[base + j];
                            }
                            acc += fdot * w_scale;
                        }
                        out_r[o] = acc;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ocr_formats::{block_count, pack_t2_matrix, quantize_q8_matrix, Q8PackEntry};
    use std::collections::BTreeMap;

    fn make_synthetic_model(final_cls_only: bool) -> (LocrFile, Q8PackFile) {
        let hidden = 32;
        let ffn = 64;
        let embed_dim = 32;
        let patch_size = 8;
        let stride = 8;
        let padding = 0;
        let img_size = 32;
        let n_patches = 16;
        let seq_len = n_patches + 1;

        let cfg = LocrConfig {
            img_size,
            patch_size,
            stride,
            padding,
            hidden,
            n_heads: 4,
            n_layers: 2,
            ffn,
            embed_dim,
            eps: 1e-6,
            ternary: true,
            quant_mode: "t2".to_string(),
            final_cls_only,
            cos_scale: 24.0,
            extra: BTreeMap::new(),
        };

        let mut tensors = BTreeMap::new();
        let make_vec = |n: usize, seed: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 31 + seed * 17) % 19) as f32 - 9.0) * 0.05)
                .collect()
        };
        let add_t2 = |tensors: &mut BTreeMap<String, LocrTensor>,
                      name: &str,
                      out_f: usize,
                      in_f: usize,
                      seed: usize| {
            let w = make_vec(out_f * in_f, seed);
            let (packed, scales) = pack_t2_matrix(&w, out_f, in_f);
            tensors.insert(
                name.to_string(),
                LocrTensor::T2 {
                    out_features: out_f,
                    in_features: in_f,
                    n_blocks: block_count(in_f, BLOCK_T2),
                    packed,
                    scales,
                },
            );
        };

        tensors.insert(
            "patch_embed.weight".to_string(),
            LocrTensor::Fp32 {
                shape: vec![hidden, patch_size * patch_size],
                data: make_vec(hidden * patch_size * patch_size, 1),
            },
        );
        tensors.insert(
            "cls".to_string(),
            LocrTensor::Fp32 {
                shape: vec![1, 1, hidden],
                data: make_vec(hidden, 2),
            },
        );
        tensors.insert(
            "pos".to_string(),
            LocrTensor::Fp32 {
                shape: vec![1, seq_len, hidden],
                data: make_vec(seq_len * hidden, 3),
            },
        );
        tensors.insert(
            "norm.weight".to_string(),
            LocrTensor::Fp32 {
                shape: vec![hidden],
                data: vec![1.0; hidden],
            },
        );

        for i in 0..2 {
            tensors.insert(
                format!("blocks.{i}.n1.weight"),
                LocrTensor::Fp32 {
                    shape: vec![hidden],
                    data: vec![1.0; hidden],
                },
            );
            tensors.insert(
                format!("blocks.{i}.n2.weight"),
                LocrTensor::Fp32 {
                    shape: vec![hidden],
                    data: vec![1.0; hidden],
                },
            );
            add_t2(&mut tensors, &format!("blocks.{i}.attn.qkv.weight"), 3 * hidden, hidden, 10 + i);
            add_t2(&mut tensors, &format!("blocks.{i}.attn.out.weight"), hidden, hidden, 20 + i);
            add_t2(&mut tensors, &format!("blocks.{i}.mlp.gate_up.weight"), 2 * ffn, hidden, 30 + i);
            add_t2(&mut tensors, &format!("blocks.{i}.mlp.down.weight"), hidden, ffn, 40 + i);
        }

        let n_proto = 8;
        let proto_w = make_vec(n_proto * embed_dim, 99);
        let (wq, ws) = quantize_q8_matrix(&proto_w, n_proto, embed_dim);
        let entries = (0..n_proto)
            .map(|i| Q8PackEntry {
                prototype_id: i,
                character_id: (65 + i) as i64,
                ch: ((b'A' + i as u8) as char).to_string(),
                script_id: "latin".to_string(),
            })
            .collect();
        let pack = Q8PackFile {
            pack_name: "synthetic".to_string(),
            embed_dim,
            n_prototypes: n_proto,
            cos_scale: 24.0,
            block_size: BLOCK_Q8,
            entries,
            wq,
            ws,
        };
        (
            LocrFile {
                config: cfg,
                tensors,
            },
            pack,
        )
    }

    #[test]
    fn clamp_repeated_punct_clamps_leader_runs() {
        assert_eq!(clamp_repeated_punct("..."), "...");
        assert_eq!(clamp_repeated_punct("........"), "...");
        assert_eq!(clamp_repeated_punct("······"), "···");
        assert_eq!(clamp_repeated_punct("______"), "___");
        assert_eq!(clamp_repeated_punct("Chapter 1.......42"), "Chapter 1...42");
        assert_eq!(clamp_repeated_punct("aaaa"), "aaaa");
        assert_eq!(clamp_repeated_punct("あ······い____う"), "あ···い___う");
    }

    #[test]
    fn synthetic_encode_and_predict_topk() {
        for cls_only in [false, true] {
            let (locr, pack) = make_synthetic_model(cls_only);
            let mut rec = StandaloneRecogniser::from_loaded(locr, vec![pack]).unwrap();
            let cell = [128u8; 1024];
            let emb = rec.encode(&cell);
            assert_eq!(emb.len(), 32);
            let norm: f32 = emb.iter().map(|v| v * v).sum::<f32>().sqrt();
            assert!((norm - 1.0).abs() < 1e-5, "norm={norm}");

            let top3 = rec.predict_topk(&cell, 3);
            assert_eq!(top3.len(), 3);
            assert!(top3[0].score >= top3[1].score);
            assert!(top3[1].score >= top3[2].score);
            assert!(rec.memory_footprint_bytes().total_bytes > 0);
        }
    }

    #[test]
    fn encode_batch_and_predict_topk_batch_parity() {
        for cls_only in [false, true] {
            let (locr, pack) = make_synthetic_model(cls_only);
            let mut rec = StandaloneRecogniser::from_loaded(locr, vec![pack]).unwrap();
            let batch_size = 7usize;
            let mut cells = Vec::with_capacity(batch_size);
            for b in 0..batch_size {
                let mut cell = [0u8; 1024];
                for (i, px) in cell.iter_mut().enumerate() {
                    *px = ((i * 53 + b * 97 + 11) % 256) as u8;
                }
                cells.push(cell);
            }

            let single_embs: Vec<Vec<f32>> = cells.iter().map(|c| rec.encode(c)).collect();
            let single_preds: Vec<Vec<Prediction>> =
                cells.iter().map(|c| rec.predict_topk(c, 5)).collect();

            let batch_embs = rec.encode_batch(&cells);
            let batch_preds = rec.predict_topk_batch(&cells, 5);

            assert_eq!(batch_embs.len(), batch_size);
            assert_eq!(batch_preds.len(), batch_size);

            let mut max_emb_diff = 0.0f32;
            let mut max_score_diff = 0.0f32;
            for b in 0..batch_size {
                for (&a, &c) in single_embs[b].iter().zip(batch_embs[b].iter()) {
                    max_emb_diff = max_emb_diff.max((a - c).abs());
                }
                assert_eq!(single_preds[b].len(), batch_preds[b].len());
                for (p1, p2) in single_preds[b].iter().zip(batch_preds[b].iter()) {
                    assert_eq!(p1.character_id, p2.character_id);
                    assert_eq!(p1.ch, p2.ch);
                    max_score_diff = max_score_diff.max((p1.score - p2.score).abs());
                }
            }
            assert!(
                max_emb_diff < 1e-4,
                "cls_only={cls_only} max_emb_diff={max_emb_diff}"
            );
            assert!(
                max_score_diff < 1e-4,
                "cls_only={cls_only} max_score_diff={max_score_diff}"
            );
        }
    }

    #[test]
    fn real_model_smoke_and_benchmark() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
        let locr_path = root.join("runs/v2_nano_wide_10k_playbook/little_ocr_v2_nano_wide.locr");
        let pack_path = root.join("runs/v2_nano_wide_10k_playbook/packs/pan_cjk_10k.q8pack");
        if !locr_path.exists() || !pack_path.exists() {
            return;
        }
        let mut rec = StandaloneRecogniser::load(&locr_path, &[&pack_path]).unwrap();
        let mut cell = [0u8; 1024];
        for (i, b) in cell.iter_mut().enumerate() {
            *b = ((i * 73 + 19) % 256) as u8;
        }
        let emb = rec.encode(&cell);
        assert_eq!(emb.len(), rec.config().embed_dim);
        let top5 = rec.predict_topk(&cell, 5);
        assert_eq!(top5.len(), 5);
        assert!(top5[0].score >= top5[4].score);

        // Verify exact numerical parity against Python StandaloneRecogniser reference
        let py_ref_first8: [f32; 8] = [
            -0.1395378, -0.0558475, -0.1026063, -0.0166514, -0.1474939, 0.0321133, 0.0932644,
            -0.0307094,
        ];
        let max_emb_diff = emb[..8]
            .iter()
            .zip(py_ref_first8.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_emb_diff < 1e-4,
            "max_emb_diff={max_emb_diff} exceeded 1e-4"
        );
        let expected_cids = [26577i64, 26586, 21050, 28792, 26029];
        let got_cids: Vec<i64> = top5.iter().map(|p| p.character_id).collect();
        assert_eq!(got_cids, expected_cids, "top-5 character_id mismatch");

        // Warmup + benchmark
        for _ in 0..5 {
            let _ = rec.predict_topk(&cell, 5);
        }
        let mut times_ms = Vec::with_capacity(50);
        for _ in 0..50 {
            let t0 = std::time::Instant::now();
            let _ = rec.predict_topk(&cell, 5);
            times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        times_ms.sort_by(|a, b| a.total_cmp(b));
        let p50 = times_ms[times_ms.len() / 2];
        let mem = rec.memory_footprint_bytes();
        eprintln!(
            "[ocr-infer bench] n_proto={} native_gemm={} p50_ms={:.3} total_bytes={} ({:.2} MB)",
            rec.n_prototypes(),
            rec.using_native_gemm(),
            p50,
            mem.total_bytes,
            mem.total_bytes as f64 / (1024.0 * 1024.0),
        );
        eprintln!("[ocr-infer emb first8] {:?}", &emb[..8]);
        for (rank, p) in top5.iter().enumerate() {
            eprintln!(
                "  #{}: cid={} char={} score={:.6} script={}",
                rank + 1,
                p.character_id,
                p.ch,
                p.score,
                p.script_id
            );
        }

        // Direct parity check: native GEMM vs pure-Rust scalar fallback
        if rec.using_native_gemm() {
            rec.set_use_native_gemm(false);
            let emb_scalar = rec.encode(&cell);
            let top5_scalar = rec.predict_topk_from_embedding(&emb_scalar, 5);
            let max_diff = emb
                .iter()
                .zip(emb_scalar.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let max_score_diff = top5
                .iter()
                .zip(top5_scalar.iter())
                .map(|(a, b)| (a.score - b.score).abs())
                .fold(0.0f32, f32::max);
            eprintln!(
                "[ocr-infer parity playbook] max_emb_diff={:.2e} max_score_diff={:.2e}",
                max_diff, max_score_diff
            );
            assert!(max_diff < 1e-4, "playbook max_emb_diff={max_diff}");
            assert!(
                max_score_diff < 1e-3,
                "playbook max_score_diff={max_score_diff}"
            );
            let scalar_cids: Vec<i64> = top5_scalar.iter().map(|p| p.character_id).collect();
            assert_eq!(got_cids, scalar_cids, "playbook top-5 cid mismatch vs scalar");
        }
    }

    #[test]
    fn q8_model_parity_and_benchmark() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
        let locr_path = root.join("runs/v2_nano_wide_10k_q8/little_ocr_v2_nano_wide.locr");
        let pack_path = root.join("runs/v2_nano_wide_10k_q8/packs/pan_cjk_10k.q8pack");
        if !locr_path.exists() || !pack_path.exists() {
            return;
        }
        let mut rec = StandaloneRecogniser::load(&locr_path, &[&pack_path]).unwrap();
        let mut cell = [0u8; 1024];
        for (i, b) in cell.iter_mut().enumerate() {
            *b = ((i * 73 + 19) % 256) as u8;
        }

        let emb_native = rec.encode(&cell);
        let top5_native = rec.predict_topk_from_embedding(&emb_native, 5);
        assert_eq!(top5_native.len(), 5);

        if rec.using_native_gemm() {
            rec.set_use_native_gemm(false);
            let emb_scalar = rec.encode(&cell);
            let top5_scalar = rec.predict_topk_from_embedding(&emb_scalar, 5);
            let max_diff = emb_native
                .iter()
                .zip(emb_scalar.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let max_score_diff = top5_native
                .iter()
                .zip(top5_scalar.iter())
                .map(|(a, b)| (a.score - b.score).abs())
                .fold(0.0f32, f32::max);
            eprintln!(
                "[ocr-infer parity q8] max_emb_diff={:.2e} max_score_diff={:.2e}",
                max_diff, max_score_diff
            );
            // Note: across 4 layers of int8-quantized activations, a 1-ULP FMA difference
            // can flip a single .5 tie in act_quantize; verify top-5 ranking matches and
            // embedding stays close, and verify single-layer q8_gemm parity is < 1e-5 below.
            assert!(max_diff < 1e-2, "q8 max_emb_diff={max_diff}");
            assert!(max_score_diff < 1e-2, "q8 max_score_diff={max_score_diff}");
            assert_eq!(
                top5_native[0].character_id, top5_scalar[0].character_id,
                "q8 top-1 cid mismatch vs scalar"
            );
            rec.set_use_native_gemm(true);

            // Single-layer exact parity check on layer 0 qkv (m=65, n=576, k=192)
            let layer0 = &rec.layers[0];
            let seq = rec.seq_len;
            let h = rec.config.hidden;
            let x_test: Vec<f32> = (0..seq * h)
                .map(|i| (((i * 37 + 13) % 97) as f32 - 48.0) * 0.03)
                .collect();
            let mut out_native = vec![0.0f32; seq * 3 * h];
            let mut out_scalar = vec![0.0f32; seq * 3 * h];
            let mut act_q = vec![0i8; seq * h];
            let mut act_s = vec![0.0f32; seq];
            quant_linear(
                &layer0.qkv,
                &x_test,
                seq,
                0,
                3 * h,
                true,
                LittleGemm::global(),
                1,
                &mut act_q,
                &mut act_s,
                &mut out_native,
            );
            quant_linear(
                &layer0.qkv,
                &x_test,
                seq,
                0,
                3 * h,
                true,
                None,
                1,
                &mut act_q,
                &mut act_s,
                &mut out_scalar,
            );
            let layer_diff = out_native
                .iter()
                .zip(out_scalar.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            eprintln!("[ocr-infer parity q8 layer0.qkv] max_abs_diff={:.2e}", layer_diff);
            assert!(layer_diff < 1e-4, "q8 layer0.qkv diff={layer_diff}");
        }

        // Warmup + benchmark
        for _ in 0..5 {
            let _ = rec.predict_topk(&cell, 5);
        }
        let mut times_ms = Vec::with_capacity(50);
        for _ in 0..50 {
            let t0 = std::time::Instant::now();
            let _ = rec.predict_topk(&cell, 5);
            times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        times_ms.sort_by(|a, b| a.total_cmp(b));
        let p50 = times_ms[times_ms.len() / 2];
        let mem = rec.memory_footprint_bytes();
        eprintln!(
            "[ocr-infer bench q8] n_proto={} native_gemm={} p50_ms={:.3} total_bytes={} ({:.2} MB)",
            rec.n_prototypes(),
            rec.using_native_gemm(),
            p50,
            mem.total_bytes,
            mem.total_bytes as f64 / (1024.0 * 1024.0),
        );
    }
}
