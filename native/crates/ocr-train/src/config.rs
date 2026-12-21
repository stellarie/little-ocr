use ocr_formats::LocrConfig;
use std::collections::BTreeMap;

/// Quantization mode for linear layers during training (STE) and export.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantMode {
    Fp32,
    Q8,
    T2,
}

impl QuantMode {
    pub fn from_str_lossy(s: &str) -> Self {
        match s.to_ascii_lowercase().as_str() {
            "t2" | "ternary" => QuantMode::T2,
            "q8" | "int8" => QuantMode::Q8,
            _ => QuantMode::Fp32,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            QuantMode::Fp32 => "fp32",
            QuantMode::Q8 => "q8",
            QuantMode::T2 => "t2",
        }
    }
}

/// Architecture presets for RecogniserV2.
pub fn preset_config(name: &str, quant_mode: QuantMode) -> LocrConfig {
    let (hidden, n_heads, n_layers, ffn, embed_dim) = match name {
        "tiny" => (32, 2, 2, 64, 32),
        "nano" => (128, 4, 4, 256, 128),
        "nano_wide" | "nano-wide" => (192, 6, 4, 384, 128),
        _ => (192, 6, 4, 384, 128),
    };
    LocrConfig {
        img_size: 32,
        patch_size: 6,
        stride: 4,
        padding: 1,
        hidden,
        n_heads,
        n_layers,
        ffn,
        embed_dim,
        eps: 1e-6,
        ternary: quant_mode == QuantMode::T2,
        quant_mode: quant_mode.as_str().to_string(),
        final_cls_only: true,
        cos_scale: 24.0,
        extra: BTreeMap::new(),
    }
}

/// Training hyperparameters.
#[derive(Debug, Clone)]
pub struct TrainConfig {
    pub batch_size: usize,
    pub micro_batch: usize,
    pub total_steps: usize,
    pub warmup_steps: usize,
    pub lr: f32,
    pub min_lr: f32,
    pub weight_decay: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub adam_eps: f32,
    pub grad_clip: f32,
    pub cos_scale: f32,
    pub margin_start: f32,
    pub margin_end: f32,
    pub quant_mode: QuantMode,
    pub kl_temp: f32,
    pub kl_alpha: f32,
    pub cos_weight: f32,
    pub label_smoothing: f32,
    pub ema_decay: f32,
    pub freeze_quant_frac: f32,
    pub asymmetric_distill: bool,
    pub seed: u64,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            batch_size: 64,
            micro_batch: 2,
            total_steps: 1000,
            warmup_steps: 50,
            lr: 3e-4,
            min_lr: 1e-5,
            weight_decay: 0.01,
            beta1: 0.9,
            beta2: 0.999,
            adam_eps: 1e-8,
            grad_clip: 1.0,
            cos_scale: 24.0,
            margin_start: 0.0,
            margin_end: 0.15,
            quant_mode: QuantMode::Q8,
            kl_temp: 1.2,
            kl_alpha: 0.0,
            cos_weight: 0.0,
            label_smoothing: 0.0,
            ema_decay: 0.0,
            freeze_quant_frac: 0.0,
            asymmetric_distill: false,
            seed: 42,
        }
    }
}

impl TrainConfig {
    /// Cosine learning rate schedule with linear warmup.
    pub fn lr_at(&self, step: usize) -> f32 {
        if self.total_steps == 0 {
            return self.lr;
        }
        if self.warmup_steps > 0 && step < self.warmup_steps {
            return self.lr * ((step + 1) as f32 / self.warmup_steps as f32);
        }
        let decay_steps = self.total_steps.saturating_sub(self.warmup_steps).max(1);
        let progress = ((step.saturating_sub(self.warmup_steps)) as f32 / decay_steps as f32)
            .clamp(0.0, 1.0);
        let cos_val = 0.5 * (1.0 + (std::f32::consts::PI * progress).cos());
        let min_lr = self.min_lr.min(self.lr * 0.1);
        min_lr + (self.lr - min_lr) * cos_val
    }

    /// Linear CosFace margin schedule.
    pub fn margin_at(&self, step: usize) -> f32 {
        if self.total_steps <= 1 {
            return self.margin_end;
        }
        let progress = (step as f32 / (self.total_steps - 1) as f32).clamp(0.0, 1.0);
        self.margin_start + (self.margin_end - self.margin_start) * progress
    }

    /// Step index at which quantized linear weights freeze (if `freeze_quant_frac > 0.0`).
    pub fn freeze_start_step(&self) -> Option<usize> {
        if self.freeze_quant_frac > 0.0 && self.total_steps > 0 {
            let frac = self.freeze_quant_frac.clamp(0.0, 1.0);
            Some(((1.0 - frac) * self.total_steps as f32) as usize)
        } else {
            None
        }
    }
}
