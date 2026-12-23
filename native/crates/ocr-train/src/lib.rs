pub mod arena;
pub mod config;
pub mod model;
pub mod ops;
pub mod rss;
pub mod trainer;
pub mod vk_trainer;

pub use arena::TrainArena;
pub use config::{preset_config, QuantMode, TrainConfig};
pub use model::{AdamW, ModelGrads, TrainableModel};
pub use ops::{active_vk_device_name, compute_device, set_compute_device, ComputeDevice};
pub use rss::{current_rss_mb, peak_rss_mb};
pub use trainer::{StepMetrics, TeacherDistiller, Trainer};
pub use vk_trainer::VkResidentTrainer;

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::SmallRng;
    use rand::{Rng, SeedableRng};
    use std::sync::Mutex;

    static DEVICE_TEST_LOCK: Mutex<()> = Mutex::new(());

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

        let _dev_guard = DEVICE_TEST_LOCK.lock().unwrap();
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

    #[test]
    fn ema_and_freeze_quant_frac_freezes_quant_linears_and_reduces_loss() {
        let mut locr_cfg = preset_config("tiny", QuantMode::Q8);
        locr_cfg.embed_dim = 24; // exercise embed_proj_w too
        let n_classes = 8usize;
        let model = TrainableModel::from_random(locr_cfg, n_classes, 777);

        let _dev_guard = DEVICE_TEST_LOCK.lock().unwrap();
        let prev_dev = compute_device();
        set_compute_device(ComputeDevice::Cpu);
        let total_steps = 40usize;
        let freeze_quant_frac = 0.5f32;
        let freeze_start = ((1.0 - freeze_quant_frac) * total_steps as f32) as usize; // 20

        let train_cfg = TrainConfig {
            batch_size: n_classes,
            micro_batch: 4,
            total_steps,
            warmup_steps: 2,
            lr: 5e-3,
            min_lr: 1e-3,
            weight_decay: 0.01,
            grad_clip: 1.0,
            cos_scale: 16.0,
            margin_start: 0.0,
            margin_end: 0.0,
            quant_mode: QuantMode::Q8,
            ema_decay: 0.9,
            freeze_quant_frac,
            seed: 777,
            ..Default::default()
        };

        let mut trainer = Trainer::new(model, train_cfg);

        // Build 8 distinct deterministic 32x32 patterns
        let mut images = vec![-1.0f32; n_classes * 32 * 32];
        let mut labels = Vec::with_capacity(n_classes);
        for c in 0..n_classes {
            labels.push(c as u32);
            let r0 = (c / 4) * 12 + 4;
            let c0 = (c % 4) * 7 + 2;
            for dr in 0..6 {
                for dc in 0..6 {
                    images[c * 1024 + (r0 + dr) * 32 + (c0 + dc)] = 1.0;
                }
            }
        }

        let init_qkv = trainer.model.layers[0].qkv.clone();

        // Phase 1: unfrozen steps [0..freeze_start)
        for _ in 0..freeze_start {
            let _ = trainer.train_step_batch(&images, &labels, None);
            assert!(!trainer.quant_frozen, "should not freeze before freeze_start");
        }
        assert_ne!(
            trainer.model.layers[0].qkv, init_qkv,
            "quant linears should update during unfrozen phase"
        );

        // First frozen step: snaps quant linears to EMA shadow and freezes them
        let first_frozen_metrics = trainer.train_step_batch(&images, &labels, None);
        assert!(trainer.quant_frozen, "should freeze at freeze_start");

        let frozen_qkv: Vec<Vec<f32>> = trainer.model.layers.iter().map(|l| l.qkv.clone()).collect();
        let frozen_out: Vec<Vec<f32>> = trainer.model.layers.iter().map(|l| l.out.clone()).collect();
        let frozen_gu: Vec<Vec<f32>> = trainer.model.layers.iter().map(|l| l.gate_up.clone()).collect();
        let frozen_down: Vec<Vec<f32>> = trainer.model.layers.iter().map(|l| l.down.clone()).collect();
        let pre_polish_norm = trainer.model.norm_w.clone();
        let pre_polish_proto = trainer.model.prototypes.clone();

        // Remaining frozen steps
        let mut last_metrics = first_frozen_metrics;
        for _ in (freeze_start + 1)..total_steps {
            last_metrics = trainer.train_step_batch(&images, &labels, None);
            for (li, l) in trainer.model.layers.iter().enumerate() {
                assert_eq!(l.qkv, frozen_qkv[li], "layer {li} qkv mutated while frozen");
                assert_eq!(l.out, frozen_out[li], "layer {li} out mutated while frozen");
                assert_eq!(l.gate_up, frozen_gu[li], "layer {li} gate_up mutated while frozen");
                assert_eq!(l.down, frozen_down[li], "layer {li} down mutated while frozen");
            }
        }

        // Non-quantized params must have continued polishing, and loss must decrease
        assert_ne!(trainer.model.norm_w, pre_polish_norm, "norm_w should keep polishing");
        assert_ne!(trainer.model.prototypes, pre_polish_proto, "prototypes should keep polishing");
        assert!(
            last_metrics.loss < first_frozen_metrics.loss,
            "expected loss to decrease during frozen polish phase: {} -> {}",
            first_frozen_metrics.loss,
            last_metrics.loss
        );

        // Applying EMA shadow must preserve frozen quant linears bit-exact
        trainer.apply_ema();
        for (li, l) in trainer.model.layers.iter().enumerate() {
            assert_eq!(l.qkv, frozen_qkv[li], "apply_ema altered frozen layer {li} qkv");
            assert_eq!(l.out, frozen_out[li], "apply_ema altered frozen layer {li} out");
            assert_eq!(l.gate_up, frozen_gu[li], "apply_ema altered frozen layer {li} gate_up");
            assert_eq!(l.down, frozen_down[li], "apply_ema altered frozen layer {li} down");
        }

        set_compute_device(prev_dev);
    }

    #[test]
    fn vk_resident_cpu_parity() {
        let _guard = DEVICE_TEST_LOCK.lock().unwrap();
        let prev_dev = compute_device();

        let mut cfg = preset_config("tiny", QuantMode::Fp32);
        cfg.img_size = 16;
        cfg.patch_size = 4;
        cfg.stride = 4;
        cfg.padding = 0;
        cfg.hidden = 32;
        cfg.n_heads = 2;
        cfg.n_layers = 2;
        cfg.ffn = 128;
        cfg.embed_dim = 16;
        cfg.final_cls_only = true;

        let n_classes = 8;
        let batch = 4;
        let model_cpu = TrainableModel::from_random(cfg.clone(), n_classes, 4242);
        let model_vk = model_cpu.clone();

        let mut rng = SmallRng::seed_from_u64(9999);
        let images: Vec<f32> = (0..batch * cfg.img_size * cfg.img_size)
            .map(|_| rng.gen_range(-1.0..1.0))
            .collect();
        let labels = vec![0u32, 3, 5, 7];

        let tcfg = TrainConfig {
            batch_size: batch,
            micro_batch: batch,
            total_steps: 10,
            warmup_steps: 0,
            lr: 1e-3,
            min_lr: 1e-3,
            weight_decay: 0.01,
            cos_scale: 8.0,
            margin_start: 0.1,
            margin_end: 0.1,
            quant_mode: QuantMode::Fp32,
            ema_decay: 0.99,
            ..TrainConfig::default()
        };

        // CPU reference step
        set_compute_device(ComputeDevice::Cpu);
        let mut cpu_trainer = Trainer::new(model_cpu, tcfg.clone());
        let cpu_m = cpu_trainer.train_step_batch(&images, &labels, None);

        // VK resident step
        set_compute_device(ComputeDevice::Vk);
        let mut vk_trainer = Trainer::new(model_vk, tcfg);
        if !vk_trainer.is_vk_resident() {
            set_compute_device(prev_dev);
            return; // skip cleanly on headless/no-GPU machines
        }
        let vk_m = vk_trainer.train_step_batch(&images, &labels, None);
        vk_trainer.sync_from_vk();

        let loss_diff = (cpu_m.loss - vk_m.loss).abs();
        assert!(
            loss_diff < 1e-4,
            "CPU vs VK loss mismatch: cpu={} vk={} diff={}",
            cpu_m.loss,
            vk_m.loss,
            loss_diff
        );
        assert_eq!(cpu_m.acc, vk_m.acc, "CPU vs VK acc mismatch");

        let cpu_w = cpu_trainer.model.flat_weights();
        let vk_w = vk_trainer.model.flat_weights();
        let mut max_w_diff = 0.0f32;
        for (&a, &b) in cpu_w.iter().zip(vk_w.iter()) {
            let diff = (a - b).abs();
            if diff > max_w_diff {
                max_w_diff = diff;
            }
        }
        assert!(
            max_w_diff < 1e-4,
            "CPU vs VK 1-step weight max_diff={max_w_diff} (expected < 1e-4)"
        );

        set_compute_device(prev_dev);
    }

    #[test]
    fn vk_live_teacher_cpu_parity() {
        let _guard = DEVICE_TEST_LOCK.lock().unwrap();
        let prev_dev = compute_device();

        let mut cfg = preset_config("tiny", QuantMode::Fp32);
        cfg.img_size = 16;
        cfg.patch_size = 4;
        cfg.stride = 4;
        cfg.padding = 0;
        cfg.hidden = 32;
        cfg.n_heads = 2;
        cfg.n_layers = 2;
        cfg.ffn = 128;
        cfg.embed_dim = 16;
        cfg.final_cls_only = true;
        cfg.cos_scale = 8.0;

        let n_classes = 8;
        let batch = 4;
        let model_cpu = TrainableModel::from_random(cfg.clone(), n_classes, 4242);
        let model_vk = model_cpu.clone();
        // Distinct teacher with zero rel_pos (mimics v4 -> v5 distillation)
        let teacher_model = TrainableModel::from_random(cfg.clone(), n_classes, 7777);

        let mut rng = SmallRng::seed_from_u64(8888);
        let images: Vec<f32> = (0..batch * cfg.img_size * cfg.img_size)
            .map(|_| rng.gen_range(-1.0..1.0))
            .collect();
        let labels = vec![0u32, 3, 5, 7];

        for (case_name, hard_flags) in [
            ("asymmetric", Some(vec![false, true, false, true])),
            ("all_kl", None),
        ] {
            let tcfg = TrainConfig {
                batch_size: batch,
                micro_batch: batch,
                total_steps: 10,
                warmup_steps: 0,
                lr: 1e-3,
                min_lr: 1e-3,
                weight_decay: 0.01,
                cos_scale: 8.0,
                margin_start: 0.0,
                margin_end: 0.0,
                kl_alpha: 0.5,
                kl_temp: 3.0,
                cos_weight: 0.0,
                quant_mode: QuantMode::Fp32,
                ema_decay: 0.0,
                ..TrainConfig::default()
            };

            // CPU reference
            set_compute_device(ComputeDevice::Cpu);
            let mut cpu_trainer = Trainer::new(model_cpu.clone(), tcfg.clone());
            let mut cpu_teacher = TeacherDistiller::new(teacher_model.clone(), batch, QuantMode::Fp32);
            let cpu_m = cpu_trainer.train_step_batch_with_teacher_and_flags(
                &images,
                &labels,
                hard_flags.as_deref(),
                None,
                None,
                Some(&mut cpu_teacher),
            );

            // VK resident teacher
            set_compute_device(ComputeDevice::Vk);
            let mut vk_trainer = Trainer::new(model_vk.clone(), tcfg);
            if !vk_trainer.is_vk_resident() {
                set_compute_device(prev_dev);
                return;
            }
            vk_trainer
                .attach_vk_teacher(&teacher_model)
                .expect("attach_vk_teacher failed");
            let vk_m = vk_trainer.train_step_batch_with_teacher_and_flags(
                &images,
                &labels,
                hard_flags.as_deref(),
                None,
                None,
                None,
            );
            vk_trainer.sync_from_vk();

            let loss_diff = (cpu_m.loss - vk_m.loss).abs();
            assert!(
                loss_diff < 1e-4,
                "[{case_name}] CPU vs VK live teacher loss mismatch: cpu={} vk={} diff={}",
                cpu_m.loss,
                vk_m.loss,
                loss_diff
            );
            assert_eq!(cpu_m.acc, vk_m.acc, "[{case_name}] CPU vs VK live teacher acc mismatch");

            let cpu_w = cpu_trainer.model.flat_weights();
            let vk_w = vk_trainer.model.flat_weights();
            let mut max_w_diff = 0.0f32;
            for (&a, &b) in cpu_w.iter().zip(vk_w.iter()) {
                let diff = (a - b).abs();
                if diff > max_w_diff {
                    max_w_diff = diff;
                }
            }
            assert!(
                max_w_diff < 1e-4,
                "[{case_name}] CPU vs VK live teacher weight max_diff={max_w_diff} (expected < 1e-4)"
            );
        }

        set_compute_device(prev_dev);
    }
}
