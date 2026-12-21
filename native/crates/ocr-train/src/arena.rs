use crate::model::TrainableModel;

/// Per-layer saved activations for a single micro-batch `mb`.
pub struct LayerArena {
    pub cls_only: bool,
    pub x_in: Vec<f32>,       // [mb, seq, h]
    pub xn1: Vec<f32>,        // [mb, seq, h]
    pub inv_rms1: Vec<f32>,   // [mb, seq]
    pub qkv: Vec<f32>,        // full: [mb, seq, 3*h]; cls_only: [mb, h + seq*2*h]
    pub attn_probs: Vec<f32>, // full: [mb, nh, seq, seq]; cls_only: [mb, nh, seq]
    pub attn_ctx: Vec<f32>,   // full: [mb, seq, h]; cls_only: [mb, h]
    pub x_mid: Vec<f32>,      // full: [mb, seq, h]; cls_only: [mb, h]
    pub xn2: Vec<f32>,        // full: [mb, seq, h]; cls_only: [mb, h]
    pub inv_rms2: Vec<f32>,   // full: [mb, seq]; cls_only: [mb]
    pub gate_up: Vec<f32>,    // full: [mb, seq, 2*ffn]; cls_only: [mb, 2*ffn]
    pub mlp_act: Vec<f32>,    // full: [mb, seq, ffn]; cls_only: [mb, ffn]
}

impl LayerArena {
    pub fn new(mb: usize, seq: usize, h: usize, nh: usize, ffn: usize, cls_only: bool) -> Self {
        let q_rows = if cls_only { 1 } else { seq };
        let qkv_len = if cls_only {
            mb * (h + seq * 2 * h)
        } else {
            mb * seq * 3 * h
        };
        Self {
            cls_only,
            x_in: vec![0.0; mb * seq * h],
            xn1: vec![0.0; mb * seq * h],
            inv_rms1: vec![0.0; mb * seq],
            qkv: vec![0.0; qkv_len],
            attn_probs: vec![0.0; mb * nh * q_rows * seq],
            attn_ctx: vec![0.0; mb * q_rows * h],
            x_mid: vec![0.0; mb * q_rows * h],
            xn2: vec![0.0; mb * q_rows * h],
            inv_rms2: vec![0.0; mb * q_rows],
            gate_up: vec![0.0; mb * q_rows * 2 * ffn],
            mlp_act: vec![0.0; mb * q_rows * ffn],
        }
    }

    pub fn byte_len(&self) -> usize {
        (self.x_in.len()
            + self.xn1.len()
            + self.inv_rms1.len()
            + self.qkv.len()
            + self.attn_probs.len()
            + self.attn_ctx.len()
            + self.x_mid.len()
            + self.xn2.len()
            + self.inv_rms2.len()
            + self.gate_up.len()
            + self.mlp_act.len())
            * 4
    }
}

/// ONE pre-allocated training scratch arena reused across every micro-batch and step.
pub struct TrainArena {
    pub mb: usize,
    pub patches: Vec<f32>,       // [mb, n_patches, patch_dim]
    pub layers: Vec<LayerArena>,
    pub final_cls_in: Vec<f32>,  // [mb, h]
    pub final_xn: Vec<f32>,      // [mb, h]
    pub final_inv_rms: Vec<f32>, // [mb]
    pub emb_pre: Vec<f32>,       // [mb, embed_dim]
    pub emb_norm: Vec<f32>,      // [mb, embed_dim]
    pub emb_inv_norm: Vec<f32>,  // [mb]

    // Prototypes L2-normalized cache
    pub proto_norm: Vec<f32>,     // [n_classes, embed_dim]
    pub proto_inv_norm: Vec<f32>, // [n_classes]

    // Head logits / d_cos
    pub cos_sim: Vec<f32>, // [mb, n_classes]
    pub d_cos: Vec<f32>,   // [mb, n_classes]
    pub d_proto_norm: Vec<f32>, // [n_classes, embed_dim]

    // Backward scratch (reused per layer)
    pub d_emb_norm: Vec<f32>, // [mb, embed_dim]
    pub d_emb_pre: Vec<f32>,  // [mb, embed_dim]
    pub d_final_xn: Vec<f32>, // [mb, h]
    pub d_tokens: Vec<f32>,   // [mb, seq, h]
    pub d_tokens_tmp: Vec<f32>, // [mb, seq, h]
    pub d_mlp_act: Vec<f32>,  // [mb, seq, ffn]
    pub d_gate_up: Vec<f32>,  // [mb, seq, 2*ffn]
    pub d_attn_ctx: Vec<f32>, // [mb, seq, h]
    pub d_qkv: Vec<f32>,      // [mb, seq, 3*h]

    // Reusable quantized weight buffer for STE
    pub wq_buf: Vec<f32>,
}

impl TrainArena {
    pub fn new(model: &TrainableModel, mb: usize) -> Self {
        let h = model.config.hidden;
        let nh = model.config.n_heads;
        let ffn = model.config.ffn;
        let d = model.config.embed_dim;
        let seq = model.seq_len;
        let n_layers = model.layers.len();
        let n_classes = model.n_classes;

        let mut layers = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let cls_only = model.config.final_cls_only && i == n_layers - 1;
            layers.push(LayerArena::new(mb, seq, h, nh, ffn, cls_only));
        }

        let max_w_elems = (3 * h * h).max(2 * ffn * h);

        Self {
            mb,
            patches: vec![0.0; mb * model.n_patches * model.patch_dim],
            layers,
            final_cls_in: vec![0.0; mb * h],
            final_xn: vec![0.0; mb * h],
            final_inv_rms: vec![0.0; mb],
            emb_pre: vec![0.0; mb * d],
            emb_norm: vec![0.0; mb * d],
            emb_inv_norm: vec![0.0; mb],
            proto_norm: vec![0.0; n_classes * d],
            proto_inv_norm: vec![0.0; n_classes],
            cos_sim: vec![0.0; mb * n_classes],
            d_cos: vec![0.0; mb * n_classes],
            d_proto_norm: vec![0.0; n_classes * d],
            d_emb_norm: vec![0.0; mb * d],
            d_emb_pre: vec![0.0; mb * d],
            d_final_xn: vec![0.0; mb * h],
            d_tokens: vec![0.0; mb * seq * h],
            d_tokens_tmp: vec![0.0; mb * seq * h],
            d_mlp_act: vec![0.0; mb * seq * ffn],
            d_gate_up: vec![0.0; mb * seq * 2 * ffn],
            d_attn_ctx: vec![0.0; mb * seq * h],
            d_qkv: vec![0.0; mb * seq * 3 * h],
            wq_buf: vec![0.0; max_w_elems],
        }
    }

    pub fn byte_len(&self) -> usize {
        let mut total = (self.patches.len()
            + self.final_cls_in.len()
            + self.final_xn.len()
            + self.final_inv_rms.len()
            + self.emb_pre.len()
            + self.emb_norm.len()
            + self.emb_inv_norm.len()
            + self.proto_norm.len()
            + self.proto_inv_norm.len()
            + self.cos_sim.len()
            + self.d_cos.len()
            + self.d_proto_norm.len()
            + self.d_emb_norm.len()
            + self.d_emb_pre.len()
            + self.d_final_xn.len()
            + self.d_tokens.len()
            + self.d_tokens_tmp.len()
            + self.d_mlp_act.len()
            + self.d_gate_up.len()
            + self.d_attn_ctx.len()
            + self.d_qkv.len()
            + self.wq_buf.len())
            * 4;
        for l in &self.layers {
            total += l.byte_len();
        }
        total
    }
}
