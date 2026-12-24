use serde::{Deserialize, Serialize};

/// Architecture configuration for the V6 segmentation-free CTC line recogniser.
///
/// Default config:
/// - Input: `[B, 1, 32, W]` grayscale normalized to `[-1, 1]`, `W` multiple of 4.
/// - Conv-Stem: `32xW -> 16x(W/2) -> 8x(W/4) -> 4x(W/4) -> 2x(W/4) -> avgpool(2x1) -> [T, 192]`.
/// - Transformer: 2 bidirectional layers (RMSNorm + SwiGLU + 1D rel pos bias, hidden=192, heads=6, ffn=384).
/// - Projection: `[T, 192] -> [T, 128]`, L2-normalized.
/// - Head: cosine dot-product (`cos_scale = 16.0`) against `V` prototypes + learned `blank` vector + `blank_bias`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CtcConfig {
    pub img_height: usize,
    pub stem_c0: usize,
    pub stem_c1: usize,
    pub stem_c2: usize,
    pub stem_res_block: bool,
    pub hidden: usize,
    pub n_heads: usize,
    pub n_layers: usize,
    pub ffn: usize,
    pub max_rel_pos: usize,
    pub embed_dim: usize,
    pub cos_scale: f32,
    pub eps: f32,
    pub vocab_size: usize,
}

impl Default for CtcConfig {
    fn default() -> Self {
        Self {
            img_height: 32,
            stem_c0: 48,
            stem_c1: 96,
            stem_c2: 160,
            stem_res_block: true,
            hidden: 192,
            n_heads: 6,
            n_layers: 2,
            ffn: 384,
            max_rel_pos: 64,
            embed_dim: 128,
            cos_scale: 24.0,
            eps: 1e-5,
            vocab_size: 10084,
        }
    }
}

impl CtcConfig {
    pub fn head_dim(&self) -> usize {
        assert!(
            self.hidden % self.n_heads == 0,
            "hidden {} must be divisible by n_heads {}",
            self.hidden,
            self.n_heads
        );
        self.hidden / self.n_heads
    }

    pub fn rel_bias_len(&self) -> usize {
        2 * self.max_rel_pos + 1
    }

    pub fn blank_id(&self) -> usize {
        self.vocab_size
    }

    pub fn n_classes(&self) -> usize {
        self.vocab_size + 1
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.img_height != 32 {
            return Err(format!("img_height must be 32, got {}", self.img_height));
        }
        if self.hidden == 0 || self.n_heads == 0 || self.hidden % self.n_heads != 0 {
            return Err(format!(
                "hidden ({}) must be divisible by n_heads ({})",
                self.hidden, self.n_heads
            ));
        }
        if self.embed_dim == 0 || self.embed_dim % 32 != 0 {
            return Err(format!(
                "embed_dim ({}) must be divisible by 32",
                self.embed_dim
            ));
        }
        Ok(())
    }
}
