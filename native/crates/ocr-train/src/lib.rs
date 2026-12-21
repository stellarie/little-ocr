pub mod arena;
pub mod config;
pub mod model;
pub mod ops;
pub mod rss;
pub mod trainer;

pub use arena::TrainArena;
pub use config::{preset_config, QuantMode, TrainConfig};
pub use model::{AdamW, ModelGrads, TrainableModel};
pub use ops::{active_vk_device_name, compute_device, set_compute_device, ComputeDevice};
pub use rss::{current_rss_mb, peak_rss_mb};
pub use trainer::{StepMetrics, TeacherDistiller, Trainer};

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::SmallRng;
    use rand::{Rng, SeedableRng};

    /// Helper: compute scalar loss on a fixed batch without updating weights.
    fn eval_loss_only(
        model: &TrainableModel,
        arena: &mut TrainArena,
        images: &[f32],
        labels: &[u32],
        cos_scale: f32,
        margin: f32,
    ) -> f32 {
        let mut dummy_grads = ModelGrads::zeros_like(model);
        let (loss_sum, _) = Trainer::forward_backward_microbatch(
            model,
            arena,
            &mut dummy_grads,
            images,
            labels,
            None,
            None,
            labels.len(),
            cos_scale,
            margin,
            QuantMode::Fp32,
            1.2,
            0.0,
            0.0,
            0.0,
        );
        loss_sum / labels.len() as f32
    }

    #[test]
    fn finite_difference_gradient_check() {
        let mut cfg = preset_config("tiny", QuantMode::Fp32);
        cfg.img_size = 12;
        cfg.patch_size = 4;
        cfg.stride = 4;
        cfg.padding = 0;
        cfg.hidden = 16;
        cfg.n_heads = 2;
        cfg.n_layers = 2; // layer 0 full-seq, layer 1 final_cls_only
        cfg.ffn = 32;
        cfg.embed_dim = 12; // exercises embed_proj_w too!
        cfg.final_cls_only = true;

        let n_classes = 5;
        let batch = 3;
        let mut model = TrainableModel::from_random(cfg.clone(), n_classes, 1234);
        let mut arena = TrainArena::new(&model, batch);
        let mut grads = ModelGrads::zeros_like(&model);

        let mut rng = SmallRng::seed_from_u64(5678);
        let images: Vec<f32> = (0..batch * cfg.img_size * cfg.img_size)
            .map(|_| rng.gen_range(-1.0..1.0))
            .collect();
        let labels = vec![0u32, 2, 4];

        let cos_scale = 4.0;
        let margin = 0.1;

        let _ = Trainer::forward_backward_microbatch(
            &model,
            &mut arena,
            &mut grads,
            &images,
            &labels,
            None,
            None,
            batch,
            cos_scale,
            margin,
            QuantMode::Fp32,
            1.2,
            0.0,
            0.0,
            0.0,
        );

        let eps = 5e-4f32;
        let mut max_diff = 0.0f32;
        let mut checked = 0usize;

        // Check representative parameters across every single tensor group!
        macro_rules! check_param {
            ($name:expr, $p:expr, $g:expr, $indices:expr) => {
                for &idx in &$indices {
                    if idx >= $p.len() {
                        continue;
                    }
                    let orig = $p[idx];
                    $p[idx] = orig + eps;
                    let lp = eval_loss_only(&model, &mut arena, &images, &labels, cos_scale, margin);
                    $p[idx] = orig - eps;
                    let lm = eval_loss_only(&model, &mut arena, &images, &labels, cos_scale, margin);
                    $p[idx] = orig;

                    let num_g = (lp - lm) / (2.0 * eps);
                    let ana_g = $g[idx];
                    let diff = (num_g - ana_g).abs();
                    if diff > max_diff {
                        max_diff = diff;
                    }
                    assert!(
                        diff < 1e-3,
                        "Grad check failed for {}[{}]: analytic={} numeric={} diff={}",
                        $name,
                        idx,
                        ana_g,
                        num_g,
                        diff
                    );
                    checked += 1;
                }
            };
        }

        check_param!("patch_embed_w", model.patch_embed_w, grads.patch_embed_w, [0, 7, 19]);
        check_param!("cls_tok", model.cls_tok, grads.cls_tok, [0, 5, 11]);
        check_param!("pos_emb", model.pos_emb, grads.pos_emb, [0, 16, 33]);
        check_param!("layers[0].n1", model.layers[0].n1, grads.layers[0].n1, [0, 7]);
        check_param!("layers[0].n2", model.layers[0].n2, grads.layers[0].n2, [0, 7]);
        check_param!("layers[0].qkv", model.layers[0].qkv, grads.layers[0].qkv, [0, 17, 200]);
        check_param!("layers[0].out", model.layers[0].out, grads.layers[0].out, [0, 19]);
        check_param!("layers[0].gate_up", model.layers[0].gate_up, grads.layers[0].gate_up, [0, 33]);
        check_param!("layers[0].down", model.layers[0].down, grads.layers[0].down, [0, 17]);
        check_param!("layers[1].n1", model.layers[1].n1, grads.layers[1].n1, [0, 7]);
        check_param!("layers[1].n2", model.layers[1].n2, grads.layers[1].n2, [0, 7]);
        check_param!("layers[1].qkv", model.layers[1].qkv, grads.layers[1].qkv, [0, 17, 200]);
        check_param!("layers[1].out", model.layers[1].out, grads.layers[1].out, [0, 19]);
        check_param!("layers[1].gate_up", model.layers[1].gate_up, grads.layers[1].gate_up, [0, 33]);
        check_param!("layers[1].down", model.layers[1].down, grads.layers[1].down, [0, 17]);
        check_param!("norm_w", model.norm_w, grads.norm_w, [0, 7]);
        check_param!(
            "embed_proj_w",
            model.embed_proj_w.as_mut().unwrap(),
            grads.embed_proj_w.as_ref().unwrap(),
            [0, 13, 55]
        );
        check_param!("prototypes", model.prototypes, grads.prototypes, [0, 13, 47]);

        println!(
            "[grad_check] checked={checked} params, max_grad_diff={max_diff:.6e} (< 1e-3 PASS)"
        );
    }

    #[test]
    fn overfit_16_synthetic_classes_under_80mb() {
        let n_classes = 16usize;
        let locr_cfg = preset_config("nano", QuantMode::Q8);
        let model = TrainableModel::from_random(locr_cfg.clone(), n_classes, 42);

        let prev_dev = compute_device();
        set_compute_device(ComputeDevice::Cpu);
        let train_cfg = TrainConfig {
            batch_size: 16,
            micro_batch: 8,
            total_steps: 120,
            warmup_steps: 5,
            lr: 5e-3,
            min_lr: 1e-3,
            weight_decay: 0.0,
            grad_clip: 1.0,
            cos_scale: 16.0,
            margin_start: 0.0,
            margin_end: 0.0,
            quant_mode: QuantMode::Q8,
            ..Default::default()
        };

        let mut trainer = Trainer::new(model, train_cfg);

        // Build 16 distinct 32x32 synthetic patterns
        let mut images = vec![-1.0f32; n_classes * 32 * 32];
        let mut labels = Vec::with_capacity(n_classes);
        for c in 0..n_classes {
            labels.push(c as u32);
            let r0 = (c / 4) * 7 + 2;
            let c0 = (c % 4) * 7 + 2;
            for dr in 0..6 {
                for dc in 0..6 {
                    images[c * 1024 + (r0 + dr) * 32 + (c0 + dc)] = 1.0;
                }
            }
        }

        let mut last = trainer.train_step_batch(&images, &labels, None);
        for _ in 1..120 {
            last = trainer.train_step_batch(&images, &labels, None);
            if last.loss < 0.03 && last.acc >= 1.0 {
                break;
            }
        }

        let peak_mb = peak_rss_mb();
        set_compute_device(prev_dev);
        println!(
            "[overfit_16] step={} loss={:.4} acc={:.1}% smp/s={:.1} peak_rss={:.2} MB",
            last.step,
            last.loss,
            last.acc * 100.0,
            last.samples_per_sec,
            peak_mb
        );
        assert!(last.loss < 0.05, "expected loss < 0.05, got {}", last.loss);
        assert!((last.acc - 1.0).abs() < 1e-6, "expected 100% acc, got {}", last.acc);
        assert!(
            peak_mb < 80.0,
            "expected peak RSS < 80 MB, got {:.2} MB",
            peak_mb
        );
    }

    #[test]
    fn export_q8pack_tags_ascii_alphanumeric() {
        let cfg = preset_config("tiny", QuantMode::Q8);
        let model = TrainableModel::from_random(cfg, 4, 99);
        let entries = vec![
            ocr_formats::Q8PackEntry {
                prototype_id: 0,
                character_id: 0,
                ch: "A".to_string(),
                script_id: "default".to_string(),
            },
            ocr_formats::Q8PackEntry {
                prototype_id: 1,
                character_id: 1,
                ch: "7".to_string(),
                script_id: "jp".to_string(),
            },
            ocr_formats::Q8PackEntry {
                prototype_id: 2,
                character_id: 2,
                ch: "あ".to_string(),
                script_id: "jp".to_string(),
            },
            ocr_formats::Q8PackEntry {
                prototype_id: 3,
                character_id: 3,
                ch: "」".to_string(),
                script_id: "jp".to_string(),
            },
        ];
        let pack = model.export_q8pack("test", entries);
        assert_eq!(pack.entries[0].script_id, "ascii");
        assert_eq!(pack.entries[1].script_id, "ascii");
        assert_eq!(pack.entries[2].script_id, "jp");
        assert_eq!(pack.entries[3].script_id, "jp");
    }
}
