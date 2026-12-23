use crate::config::QuantMode;
use half::f16;
use ocr_formats::{
    block_count, pack_t2_matrix, quantize_q8_matrix, unpack_t2_matrix, LocrConfig, LocrFile,
    LocrTensor, Q8PackEntry, Q8PackFile, BLOCK_Q8, BLOCK_T2,
};
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use std::collections::BTreeMap;

#[derive(Debug, Clone)]
pub struct LayerParams {
    pub n1: Vec<f32>,
    pub n2: Vec<f32>,
    pub qkv: Vec<f32>,       // [3*h, h]
    pub out: Vec<f32>,       // [h, h]
    pub gate_up: Vec<f32>,   // [2*ffn, h]
    pub down: Vec<f32>,      // [h, ffn]
    pub rel_pos_h: Vec<f32>, // [n_heads, 2*grid_size - 1]
    pub rel_pos_w: Vec<f32>, // [n_heads, 2*grid_size - 1]
}

impl LayerParams {
    pub fn zeros(h: usize, ffn: usize, rel_pos_len: usize) -> Self {
        Self {
            n1: vec![0.0; h],
            n2: vec![0.0; h],
            qkv: vec![0.0; 3 * h * h],
            out: vec![0.0; h * h],
            gate_up: vec![0.0; 2 * ffn * h],
            down: vec![0.0; h * ffn],
            rel_pos_h: vec![0.0; rel_pos_len],
            rel_pos_w: vec![0.0; rel_pos_len],
        }
    }

    pub fn zero_in_place(&mut self) {
        self.n1.fill(0.0);
        self.n2.fill(0.0);
        self.qkv.fill(0.0);
        self.out.fill(0.0);
        self.gate_up.fill(0.0);
        self.down.fill(0.0);
        self.rel_pos_h.fill(0.0);
        self.rel_pos_w.fill(0.0);
    }
}

#[derive(Debug, Clone)]
pub struct TrainableModel {
    pub config: LocrConfig,
    pub grid_size: usize,
    pub n_patches: usize,
    pub seq_len: usize,
    pub patch_dim: usize,
    pub head_dim: usize,
    pub n_classes: usize,

    pub patch_embed_w: Vec<f32>,        // [h, patch_dim]
    pub cls_tok: Vec<f32>,              // [h]
    pub pos_emb: Vec<f32>,              // [seq_len, h]
    pub layers: Vec<LayerParams>,
    pub norm_w: Vec<f32>,               // [h]
    pub embed_proj_w: Option<Vec<f32>>, // [embed_dim, h]
    pub prototypes: Vec<f32>,           // [n_classes, embed_dim]
}

fn rand_uniform_init(len: usize, bound: f32, rng: &mut SmallRng) -> Vec<f32> {
    (0..len).map(|_| rng.gen_range(-bound..=bound)).collect()
}

fn dequant_tensor_to_fp32(tensor: &LocrTensor) -> Vec<f32> {
    match tensor {
        LocrTensor::Fp32 { data, .. } => data.clone(),
        LocrTensor::T2 {
            out_features,
            in_features,
            packed,
            scales,
            ..
        } => unpack_t2_matrix(packed, scales, *out_features, *in_features),
        LocrTensor::Q8 {
            out_features,
            in_features,
            n_blocks,
            wq,
            scales,
        } => {
            let mut out = vec![0.0f32; out_features * in_features];
            for row in 0..*out_features {
                for b in 0..*n_blocks {
                    let scale = f16::from_bits(scales[row * n_blocks + b]).to_f32();
                    let start = b * BLOCK_Q8;
                    let end = (start + BLOCK_Q8).min(*in_features);
                    for j in start..end {
                        out[row * in_features + j] = wq[row * in_features + j] as f32 * scale;
                    }
                }
            }
            out
        }
    }
}

impl TrainableModel {
    pub fn from_random(config: LocrConfig, n_classes: usize, seed: u64) -> Self {
        let mut rng = SmallRng::seed_from_u64(seed);
        let h = config.hidden;
        let ffn = config.ffn;
        let ps = config.patch_size;
        let patch_dim = ps * ps;
        let grid_size = (config.img_size + 2 * config.padding - ps) / config.stride + 1;
        let n_patches = grid_size * grid_size;
        let seq_len = n_patches + 1;
        let head_dim = h / config.n_heads;

        let patch_embed_w = rand_uniform_init(h * patch_dim, (1.0 / patch_dim as f32).sqrt(), &mut rng);
        let cls_tok = rand_uniform_init(h, 0.02, &mut rng);
        let pos_emb = rand_uniform_init(seq_len * h, 0.02, &mut rng);

        let w_bound_h = (1.0 / h as f32).sqrt();
        let w_bound_ffn = (1.0 / ffn as f32).sqrt();
        let rel_pos_len = config.n_heads * (2 * grid_size - 1);
        let mut layers = Vec::with_capacity(config.n_layers);
        for _ in 0..config.n_layers {
            layers.push(LayerParams {
                n1: vec![1.0; h],
                n2: vec![1.0; h],
                qkv: rand_uniform_init(3 * h * h, w_bound_h, &mut rng),
                out: rand_uniform_init(h * h, w_bound_h, &mut rng),
                gate_up: rand_uniform_init(2 * ffn * h, w_bound_h, &mut rng),
                down: rand_uniform_init(h * ffn, w_bound_ffn, &mut rng),
                rel_pos_h: vec![0.0; rel_pos_len],
                rel_pos_w: vec![0.0; rel_pos_len],
            });
        }

        let norm_w = vec![1.0; h];
        let embed_proj_w = if config.embed_dim != h {
            Some(rand_uniform_init(config.embed_dim * h, w_bound_h, &mut rng))
        } else {
            None
        };
        let prototypes = rand_uniform_init(
            n_classes * config.embed_dim,
            (1.0 / config.embed_dim as f32).sqrt(),
            &mut rng,
        );

        Self {
            config,
            grid_size,
            n_patches,
            seq_len,
            patch_dim,
            head_dim,
            n_classes,
            patch_embed_w,
            cls_tok,
            pos_emb,
            layers,
            norm_w,
            embed_proj_w,
            prototypes,
        }
    }

    /// Warm-start from an existing `.locr` backbone and one or more `.q8pack` prototype packs.
    pub fn from_locr_and_packs(locr: &LocrFile, packs: &[Q8PackFile]) -> Result<Self, String> {
        let config = locr.config.clone();
        let h = config.hidden;
        let ps = config.patch_size;
        let patch_dim = ps * ps;
        let grid_size = (config.img_size + 2 * config.padding - ps) / config.stride + 1;
        let n_patches = grid_size * grid_size;
        let seq_len = n_patches + 1;
        let head_dim = h / config.n_heads;

        let get = |name: &str| -> Result<Vec<f32>, String> {
            locr.tensors
                .get(name)
                .map(dequant_tensor_to_fp32)
                .ok_or_else(|| format!("Missing tensor {name} in .locr"))
        };

        let patch_embed_w = get("patch_embed.weight")?;
        let cls_tok = get("cls")?;
        let pos_emb = get("pos")?;
        let norm_w = get("norm.weight")?;
        let embed_proj_w = if locr.tensors.contains_key("embed_proj.weight") {
            Some(get("embed_proj.weight")?)
        } else {
            None
        };

        let rel_pos_len = config.n_heads * (2 * grid_size - 1);
        let mut layers = Vec::with_capacity(config.n_layers);
        for i in 0..config.n_layers {
            let rel_h_key = format!("blocks.{i}.attn.rel_pos_h");
            let rel_w_key = format!("blocks.{i}.attn.rel_pos_w");
            let rel_pos_h = if locr.tensors.contains_key(&rel_h_key) {
                get(&rel_h_key)?
            } else {
                vec![0.0; rel_pos_len]
            };
            let rel_pos_w = if locr.tensors.contains_key(&rel_w_key) {
                get(&rel_w_key)?
            } else {
                vec![0.0; rel_pos_len]
            };
            layers.push(LayerParams {
                n1: get(&format!("blocks.{i}.n1.weight"))?,
                n2: get(&format!("blocks.{i}.n2.weight"))?,
                qkv: get(&format!("blocks.{i}.attn.qkv.weight"))?,
                out: get(&format!("blocks.{i}.attn.out.weight"))?,
                gate_up: get(&format!("blocks.{i}.mlp.gate_up.weight"))?,
                down: get(&format!("blocks.{i}.mlp.down.weight"))?,
                rel_pos_h,
                rel_pos_w,
            });
        }

        let d = config.embed_dim;
        let nb = d / BLOCK_Q8;
        let mut prototypes = Vec::new();
        let mut n_classes = 0usize;
        for pack in packs {
            if pack.embed_dim != d {
                return Err(format!(
                    "Pack {} embed_dim={} != backbone embed_dim={d}",
                    pack.pack_name, pack.embed_dim
                ));
            }
            n_classes += pack.n_prototypes;
            prototypes.reserve(pack.n_prototypes * d);
            for row in 0..pack.n_prototypes {
                for b in 0..nb {
                    let scale = f16::from_bits(pack.ws[row * nb + b]).to_f32();
                    let base = row * d + b * BLOCK_Q8;
                    for j in 0..BLOCK_Q8 {
                        prototypes.push(pack.wq[base + j] as f32 * scale);
                    }
                }
            }
        }

        Ok(Self {
            config,
            grid_size,
            n_patches,
            seq_len,
            patch_dim,
            head_dim,
            n_classes,
            patch_embed_w,
            cls_tok,
            pos_emb,
            layers,
            norm_w,
            embed_proj_w,
            prototypes,
        })
    }

    pub fn param_count(&self) -> usize {
        let mut n = self.patch_embed_w.len()
            + self.cls_tok.len()
            + self.pos_emb.len()
            + self.norm_w.len()
            + self.prototypes.len();
        if let Some(p) = &self.embed_proj_w {
            n += p.len();
        }
        for l in &self.layers {
            n += l.n1.len()
                + l.n2.len()
                + l.qkv.len()
                + l.out.len()
                + l.gate_up.len()
                + l.down.len()
                + l.rel_pos_h.len()
                + l.rel_pos_w.len();
        }
        n
    }

    /// Export backbone to `.locr` format (`t2`, `q8`, or `fp32` for linear weights).
    pub fn export_locr(&self, mode: QuantMode) -> LocrFile {
        let mut cfg = self.config.clone();
        cfg.ternary = mode == QuantMode::T2;
        cfg.quant_mode = mode.as_str().to_string();

        let h = cfg.hidden;
        let ffn = cfg.ffn;
        let mut tensors = BTreeMap::new();

        tensors.insert(
            "patch_embed.weight".to_string(),
            LocrTensor::Fp32 {
                shape: vec![h, self.patch_dim],
                data: self.patch_embed_w.clone(),
            },
        );
        tensors.insert(
            "cls".to_string(),
            LocrTensor::Fp32 {
                shape: vec![1, 1, h],
                data: self.cls_tok.clone(),
            },
        );
        tensors.insert(
            "pos".to_string(),
            LocrTensor::Fp32 {
                shape: vec![1, self.seq_len, h],
                data: self.pos_emb.clone(),
            },
        );
        tensors.insert(
            "norm.weight".to_string(),
            LocrTensor::Fp32 {
                shape: vec![h],
                data: self.norm_w.clone(),
            },
        );
        if let Some(proj) = &self.embed_proj_w {
            tensors.insert(
                "embed_proj.weight".to_string(),
                LocrTensor::Fp32 {
                    shape: vec![cfg.embed_dim, h],
                    data: proj.clone(),
                },
            );
        }

        let pack_linear = |w: &[f32], out_f: usize, in_f: usize| -> LocrTensor {
            match mode {
                QuantMode::T2 => {
                    let (packed, scales) = pack_t2_matrix(w, out_f, in_f);
                    LocrTensor::T2 {
                        out_features: out_f,
                        in_features: in_f,
                        n_blocks: block_count(in_f, BLOCK_T2),
                        packed,
                        scales,
                    }
                }
                QuantMode::Q8 => {
                    let (wq, scales) = quantize_q8_matrix(w, out_f, in_f);
                    LocrTensor::Q8 {
                        out_features: out_f,
                        in_features: in_f,
                        n_blocks: in_f / BLOCK_Q8,
                        wq,
                        scales,
                    }
                }
                QuantMode::Fp32 => LocrTensor::Fp32 {
                    shape: vec![out_f, in_f],
                    data: w.to_vec(),
                },
            }
        };

        for (i, l) in self.layers.iter().enumerate() {
            tensors.insert(
                format!("blocks.{i}.n1.weight"),
                LocrTensor::Fp32 {
                    shape: vec![h],
                    data: l.n1.clone(),
                },
            );
            tensors.insert(
                format!("blocks.{i}.n2.weight"),
                LocrTensor::Fp32 {
                    shape: vec![h],
                    data: l.n2.clone(),
                },
            );
            tensors.insert(
                format!("blocks.{i}.attn.qkv.weight"),
                pack_linear(&l.qkv, 3 * h, h),
            );
            tensors.insert(
                format!("blocks.{i}.attn.out.weight"),
                pack_linear(&l.out, h, h),
            );
            tensors.insert(
                format!("blocks.{i}.mlp.gate_up.weight"),
                pack_linear(&l.gate_up, 2 * ffn, h),
            );
            tensors.insert(
                format!("blocks.{i}.mlp.down.weight"),
                pack_linear(&l.down, h, ffn),
            );
            let rel_len = 2 * self.grid_size - 1;
            tensors.insert(
                format!("blocks.{i}.attn.rel_pos_h"),
                LocrTensor::Fp32 {
                    shape: vec![cfg.n_heads, rel_len],
                    data: l.rel_pos_h.clone(),
                },
            );
            tensors.insert(
                format!("blocks.{i}.attn.rel_pos_w"),
                LocrTensor::Fp32 {
                    shape: vec![cfg.n_heads, rel_len],
                    data: l.rel_pos_w.clone(),
                },
            );
        }

        LocrFile {
            config: cfg,
            tensors,
        }
    }

    /// Export L2-normalized prototypes to a `.q8pack`.
    /// ASCII alphanumerics (`A-Z`, `a-z`, `0-9`) are tagged with `script_id = "ascii"`.
    pub fn export_q8pack(&self, pack_name: &str, mut entries: Vec<Q8PackEntry>) -> Q8PackFile {
        assert_eq!(entries.len(), self.n_classes);
        for e in &mut entries {
            let mut chars = e.ch.chars();
            if let (Some(c), None) = (chars.next(), chars.next()) {
                if c.is_ascii_alphanumeric() {
                    e.script_id = "ascii".to_string();
                }
            }
        }
        let d = self.config.embed_dim;
        let mut normed = vec![0.0f32; self.n_classes * d];
        for c in 0..self.n_classes {
            let src = &self.prototypes[c * d..(c + 1) * d];
            let dst = &mut normed[c * d..(c + 1) * d];
            let mut ss = 0.0f32;
            for &v in src {
                ss += v * v;
            }
            let inv = 1.0 / ss.sqrt().max(1e-12);
            for j in 0..d {
                dst[j] = src[j] * inv;
            }
        }
        let (wq, ws) = quantize_q8_matrix(&normed, self.n_classes, d);
        Q8PackFile {
            pack_name: pack_name.to_string(),
            embed_dim: d,
            n_prototypes: self.n_classes,
            cos_scale: self.config.cos_scale,
            block_size: BLOCK_Q8,
            entries,
            wq,
            ws,
        }
    }

    /// Iterate over all mutable parameter slices paired with `(use_weight_decay, is_quant_linear)`.
    pub fn iter_params_mut(&mut self) -> Vec<(&mut [f32], bool, bool)> {
        let mut v: Vec<(&mut [f32], bool, bool)> = Vec::new();
        v.push((&mut self.patch_embed_w, true, false));
        v.push((&mut self.cls_tok, false, false));
        v.push((&mut self.pos_emb, false, false));
        for l in &mut self.layers {
            v.push((&mut l.n1, false, false));
            v.push((&mut l.n2, false, false));
            v.push((&mut l.qkv, true, true));
            v.push((&mut l.out, true, true));
            v.push((&mut l.gate_up, true, true));
            v.push((&mut l.down, true, true));
            v.push((&mut l.rel_pos_h, false, false));
            v.push((&mut l.rel_pos_w, false, false));
        }
        v.push((&mut self.norm_w, false, false));
        if let Some(p) = &mut self.embed_proj_w {
            v.push((p, true, false));
        }
        v.push((&mut self.prototypes, true, false));
        v
    }

    /// Copy all parameter values into a flat `Vec<f32>` matching `iter_params_mut` order.
    pub fn flat_weights(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.param_count());
        out.extend_from_slice(&self.patch_embed_w);
        out.extend_from_slice(&self.cls_tok);
        out.extend_from_slice(&self.pos_emb);
        for l in &self.layers {
            out.extend_from_slice(&l.n1);
            out.extend_from_slice(&l.n2);
            out.extend_from_slice(&l.qkv);
            out.extend_from_slice(&l.out);
            out.extend_from_slice(&l.gate_up);
            out.extend_from_slice(&l.down);
            out.extend_from_slice(&l.rel_pos_h);
            out.extend_from_slice(&l.rel_pos_w);
        }
        out.extend_from_slice(&self.norm_w);
        if let Some(p) = &self.embed_proj_w {
            out.extend_from_slice(p);
        }
        out.extend_from_slice(&self.prototypes);
        out
    }

    /// Update a flat EMA shadow buffer in place: `shadow = d * shadow + (1 - d) * w`.
    /// When `skip_quant_linear` is true, quantized linear slices are left untouched.
    pub fn update_ema_shadow(&mut self, shadow: &mut [f32], decay: f32, skip_quant_linear: bool) {
        let one_minus = 1.0 - decay;
        let mut offset = 0usize;
        for (p_slice, _use_wd, is_quant) in self.iter_params_mut() {
            let len = p_slice.len();
            if !(skip_quant_linear && is_quant) {
                let s_slice = &mut shadow[offset..offset + len];
                for i in 0..len {
                    s_slice[i] = decay * s_slice[i] + one_minus * p_slice[i];
                }
            }
            offset += len;
        }
    }

    /// Copy all weights from a flat EMA shadow buffer into the model.
    pub fn load_flat_weights(&mut self, shadow: &[f32]) {
        let mut offset = 0usize;
        for (p_slice, _use_wd, _is_quant) in self.iter_params_mut() {
            let len = p_slice.len();
            p_slice.copy_from_slice(&shadow[offset..offset + len]);
            offset += len;
        }
    }

    /// Copy only quantized linear weights (`qkv`, `out`, `gate_up`, `down`) from a flat EMA shadow buffer.
    pub fn load_quant_linear_weights(&mut self, shadow: &[f32]) {
        let mut offset = 0usize;
        for (p_slice, _use_wd, is_quant) in self.iter_params_mut() {
            let len = p_slice.len();
            if is_quant {
                p_slice.copy_from_slice(&shadow[offset..offset + len]);
            }
            offset += len;
        }
    }
}

#[derive(Debug, Clone)]
pub struct ModelGrads {
    pub patch_embed_w: Vec<f32>,
    pub cls_tok: Vec<f32>,
    pub pos_emb: Vec<f32>,
    pub layers: Vec<LayerParams>,
    pub norm_w: Vec<f32>,
    pub embed_proj_w: Option<Vec<f32>>,
    pub prototypes: Vec<f32>,
}

impl ModelGrads {
    pub fn zeros_like(model: &TrainableModel) -> Self {
        let h = model.config.hidden;
        let ffn = model.config.ffn;
        let rel_pos_len = model.config.n_heads * (2 * model.grid_size - 1);
        Self {
            patch_embed_w: vec![0.0; model.patch_embed_w.len()],
            cls_tok: vec![0.0; model.cls_tok.len()],
            pos_emb: vec![0.0; model.pos_emb.len()],
            layers: (0..model.layers.len())
                .map(|_| LayerParams::zeros(h, ffn, rel_pos_len))
                .collect(),
            norm_w: vec![0.0; model.norm_w.len()],
            embed_proj_w: model.embed_proj_w.as_ref().map(|p| vec![0.0; p.len()]),
            prototypes: vec![0.0; model.prototypes.len()],
        }
    }

    pub fn zero_in_place(&mut self) {
        self.patch_embed_w.fill(0.0);
        self.cls_tok.fill(0.0);
        self.pos_emb.fill(0.0);
        for l in &mut self.layers {
            l.zero_in_place();
        }
        self.norm_w.fill(0.0);
        if let Some(p) = &mut self.embed_proj_w {
            p.fill(0.0);
        }
        self.prototypes.fill(0.0);
    }

    pub fn iter_grads_mut(&mut self) -> Vec<&mut [f32]> {
        let mut v: Vec<&mut [f32]> = Vec::new();
        v.push(&mut self.patch_embed_w);
        v.push(&mut self.cls_tok);
        v.push(&mut self.pos_emb);
        for l in &mut self.layers {
            v.push(&mut l.n1);
            v.push(&mut l.n2);
            v.push(&mut l.qkv);
            v.push(&mut l.out);
            v.push(&mut l.gate_up);
            v.push(&mut l.down);
            v.push(&mut l.rel_pos_h);
            v.push(&mut l.rel_pos_w);
        }
        v.push(&mut self.norm_w);
        if let Some(p) = &mut self.embed_proj_w {
            v.push(p);
        }
        v.push(&mut self.prototypes);
        v
    }

    pub fn global_l2_norm(&self) -> f32 {
        let mut ss = 0.0f64;
        let add = |s: &[f32], ss: &mut f64| {
            for &v in s {
                *ss += (v as f64) * (v as f64);
            }
        };
        add(&self.patch_embed_w, &mut ss);
        add(&self.cls_tok, &mut ss);
        add(&self.pos_emb, &mut ss);
        for l in &self.layers {
            add(&l.n1, &mut ss);
            add(&l.n2, &mut ss);
            add(&l.qkv, &mut ss);
            add(&l.out, &mut ss);
            add(&l.gate_up, &mut ss);
            add(&l.down, &mut ss);
            add(&l.rel_pos_h, &mut ss);
            add(&l.rel_pos_w, &mut ss);
        }
        add(&self.norm_w, &mut ss);
        if let Some(p) = &self.embed_proj_w {
            add(p, &mut ss);
        }
        add(&self.prototypes, &mut ss);
        ss.sqrt() as f32
    }

    pub fn zero_quant_linears(&mut self) {
        for l in &mut self.layers {
            l.qkv.fill(0.0);
            l.out.fill(0.0);
            l.gate_up.fill(0.0);
            l.down.fill(0.0);
        }
    }

    pub fn scale(&mut self, factor: f32) {
        for g in self.iter_grads_mut() {
            for v in g.iter_mut() {
                *v *= factor;
            }
        }
    }
}

/// Compact AdamW optimizer state (m + v flat Vec<f32>).
pub struct AdamW {
    pub step: usize,
    pub m: Vec<f32>,
    pub v: Vec<f32>,
}

impl AdamW {
    pub fn new(model: &TrainableModel) -> Self {
        let n = model.param_count();
        Self {
            step: 0,
            m: vec![0.0; n],
            v: vec![0.0; n],
        }
    }

    pub fn byte_len(&self) -> usize {
        (self.m.len() + self.v.len()) * 4
    }

    #[allow(clippy::too_many_arguments)]
    pub fn update(
        &mut self,
        model: &mut TrainableModel,
        grads: &mut ModelGrads,
        lr: f32,
        weight_decay: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        grad_clip: f32,
        freeze_quant: bool,
    ) {
        if freeze_quant {
            grads.zero_quant_linears();
        }
        if grad_clip > 0.0 {
            let norm = grads.global_l2_norm();
            if norm > grad_clip && norm.is_finite() {
                grads.scale(grad_clip / (norm + 1e-6));
            }
        }

        self.step += 1;
        let t = self.step as i32;
        let bc1 = 1.0 - beta1.powi(t);
        let bc2 = 1.0 - beta2.powi(t);
        let step_size = lr / bc1;
        let inv_bc2_sqrt = 1.0 / bc2.sqrt();

        let mut params = model.iter_params_mut();
        let mut grad_slices = grads.iter_grads_mut();
        let mut offset = 0usize;

        for ((p_slice, use_wd, is_quant), g_slice) in params.iter_mut().zip(grad_slices.iter_mut()) {
            let len = p_slice.len();
            if !(freeze_quant && *is_quant) {
                let m_slice = &mut self.m[offset..offset + len];
                let v_slice = &mut self.v[offset..offset + len];
                let wd_mult = if *use_wd { 1.0 - lr * weight_decay } else { 1.0 };
                for i in 0..len {
                    let g = g_slice[i];
                    let mi = beta1 * m_slice[i] + (1.0 - beta1) * g;
                    let vi = beta2 * v_slice[i] + (1.0 - beta2) * g * g;
                    m_slice[i] = mi;
                    v_slice[i] = vi;
                    let p = p_slice[i] * wd_mult;
                    p_slice[i] = p - step_size * mi / (vi.sqrt() * inv_bc2_sqrt + eps);
                }
            }
            offset += len;
        }
    }
}
