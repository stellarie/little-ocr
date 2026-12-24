//! Pure-Rust AdamW trainer for `ocr-ctc` using Rayon line rendering and cached Vulkan/CPU prototypes.

use crate::config::CtcConfig;
use crate::ctc::CerStats;
use crate::format::save_lctc;
use crate::line_render::LineRenderer;
use crate::model::{CtcModel, GradRef, ParamRef};
use crate::ops::dot_f32;
use half::f16;
use ocr_ffi::VkGemm;
use ocr_formats::{quantize_q8_matrix, Q8PackFile, BLOCK_Q8};
use serde::{Deserialize, Serialize};
use std::fs;
use std::io::Write;
use std::path::Path;
use std::time::Instant;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainConfig {
    pub steps: usize,
    pub batch_size: usize,
    pub min_line_len: usize,
    pub max_line_len: usize,
    pub lr: f32,
    #[serde(default)]
    pub train_protos: bool,
    #[serde(default)]
    pub proto_lr: Option<f32>,
    #[serde(default)]
    pub corpus: Option<String>,
    pub min_lr: f32,
    pub warmup_steps: usize,
    pub weight_decay: f32,
    pub grad_clip: f32,
    pub seed: u64,
    pub log_every: usize,
    pub eval_every: usize,
    pub eval_samples: usize,
    pub vn_heavy: bool,
    #[serde(default)]
    pub curriculum_clean_steps: usize,
    #[serde(default)]
    pub aux_weight: f32,
    #[serde(default)]
    pub aux_hold_steps: usize,
    #[serde(default)]
    pub aux_decay_steps: usize,
    #[serde(default = "default_uniform_prob")]
    pub uniform_prob: f32,
    #[serde(default = "default_bucket_lengths")]
    pub bucket_lengths: bool,
}

fn default_uniform_prob() -> f32 {
    0.15
}

fn default_bucket_lengths() -> bool {
    true
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            steps: 12000,
            batch_size: 16,
            min_line_len: 3,
            max_line_len: 32,
            lr: 2.5e-3,
            train_protos: false,
            proto_lr: None,
            corpus: None,
            min_lr: 1.0e-4,
            warmup_steps: 100,
            weight_decay: 0.01,
            grad_clip: 2.0,
            seed: 2026,
            log_every: 50,
            eval_every: 500,
            eval_samples: 96,
            vn_heavy: true,
            curriculum_clean_steps: 0,
            aux_weight: 1.0,
            aux_hold_steps: 800,
            aux_decay_steps: 700,
            uniform_prob: default_uniform_prob(),
            bucket_lengths: default_bucket_lengths(),
        }
    }
}

/// Dequantize `Q8PackFile` prototypes into L2-normalized row-major FP32 `[V, D]`.
pub fn load_proto_fp32(pack: &Q8PackFile) -> Vec<f32> {
    let n = pack.n_prototypes;
    let d = pack.embed_dim;
    let nb = d / BLOCK_Q8;
    let mut out = vec![0.0f32; n * d];
    for r in 0..n {
        let row = &mut out[r * d..(r + 1) * d];
        let mut ss = 0.0f32;
        for b in 0..nb {
            let s0 = b * BLOCK_Q8;
            let sc = f16::from_bits(pack.ws[r * nb + b]).to_f32();
            for k in 0..BLOCK_Q8 {
                let v = (pack.wq[r * d + s0 + k] as f32) * sc;
                row[s0 + k] = v;
                ss += v * v;
            }
        }
        let inv = 1.0 / ss.sqrt().max(1e-6);
        for v in row.iter_mut() {
            *v *= inv;
        }
    }
    out
}

pub struct AdamWState {
    m: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    step: usize,
    beta1: f32,
    beta2: f32,
    eps: f32,
}

impl AdamWState {
    pub fn new(model: &mut CtcModel) -> Self {
        let params = model.params_mut();
        Self::for_params(&params)
    }

    fn for_params(params: &[ParamRef<'_>]) -> Self {
        let m = params.iter().map(|p| vec![0.0; p.data.len()]).collect();
        let v = params.iter().map(|p| vec![0.0; p.data.len()]).collect();
        Self {
            m,
            v,
            step: 0,
            beta1: 0.9,
            beta2: 0.98,
            eps: 1e-8,
        }
    }

    pub fn step(
        &mut self,
        model: &mut CtcModel,
        grads: &mut CtcModel,
        lr: f32,
        weight_decay: f32,
        grad_clip: f32,
    ) -> f32 {
        self.step_params(
            &mut model.params_mut(),
            &grads.grads_mut(),
            lr,
            weight_decay,
            grad_clip,
        )
    }

    fn step_params(
        &mut self,
        params: &mut [ParamRef<'_>],
        g_refs: &[GradRef<'_>],
        lr: f32,
        weight_decay: f32,
        grad_clip: f32,
    ) -> f32 {
        assert_eq!(params.len(), g_refs.len());

        // Global L2 gradient norm clip.
        let mut sq = 0.0f64;
        for g in g_refs {
            for &x in g.data.iter() {
                sq += (x as f64) * (x as f64);
            }
        }
        let gnorm = sq.sqrt() as f32;
        let clip_scale = if grad_clip > 0.0 && gnorm > grad_clip && gnorm.is_finite() {
            grad_clip / gnorm
        } else {
            1.0
        };

        self.step += 1;
        let b1 = self.beta1;
        let b2 = self.beta2;
        let bc1 = 1.0 - b1.powi(self.step as i32);
        let bc2 = 1.0 - b2.powi(self.step as i32);
        let eps = self.eps;

        for idx in 0..params.len() {
            let p = &mut params[idx];
            let g = &g_refs[idx];
            let m = &mut self.m[idx];
            let v = &mut self.v[idx];
            let wd = if p.decay { weight_decay } else { 0.0 };
            for i in 0..p.data.len() {
                let gi = g.data[i] * clip_scale;
                if !gi.is_finite() {
                    continue;
                }
                m[i] = b1 * m[i] + (1.0 - b1) * gi;
                v[i] = b2 * v[i] + (1.0 - b2) * gi * gi;
                let m_hat = m[i] / bc1;
                let v_hat = v[i] / bc2;
                let upd = m_hat / (v_hat.sqrt() + eps);
                p.data[i] -= lr * (upd + wd * p.data[i]);
            }
        }
        gnorm
    }
}

fn proto_param(data: &mut [f32]) -> ParamRef<'_> {
    ParamRef {
        name: "prototypes",
        data,
        decay: true,
    }
}

fn normalize_rows(protos: &mut [f32], dim: usize) -> Result<(), String> {
    for row in protos.chunks_exact_mut(dim) {
        let norm = dot_f32(row, row).sqrt();
        if !norm.is_finite() || norm < 1e-6 {
            return Err("invalid prototype norm".into());
        }
        for x in row {
            *x /= norm;
        }
    }
    Ok(())
}

fn save_checkpoint(
    model: &CtcModel,
    dir: &Path,
    pack: &Q8PackFile,
    trained: Option<&[f32]>,
) -> Result<(), String> {
    save_lctc(model, dir.join("model_fp32.lctc"), false)?;
    save_lctc(model, dir.join("model_q8.lctc"), true)?;
    if let Some(protos) = trained {
        let mut updated = pack.clone();
        (updated.wq, updated.ws) = quantize_q8_matrix(protos, pack.n_prototypes, pack.embed_dim);
        updated
            .save(dir.join("pack_q8.q8pack"))
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn cosine_lr(step: usize, cfg: &TrainConfig) -> f32 {
    if step < cfg.warmup_steps {
        return cfg.lr * ((step + 1) as f32 / cfg.warmup_steps.max(1) as f32);
    }
    let progress = ((step - cfg.warmup_steps) as f32)
        / (cfg.steps.saturating_sub(cfg.warmup_steps).max(1) as f32);
    let p = progress.clamp(0.0, 1.0);
    let cos = 0.5 * (1.0 + (std::f32::consts::PI * p).cos());
    cfg.min_lr + (cfg.lr - cfg.min_lr) * cos
}

pub fn train_ctc(
    model_cfg: CtcConfig,
    train_cfg: &TrainConfig,
    pack: &Q8PackFile,
    renderer: &LineRenderer,
    out_dir: impl AsRef<Path>,
    init_model: Option<CtcModel>,
) -> Result<CtcModel, String> {
    let out_dir = out_dir.as_ref();
    fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;

    let cfg = init_model.as_ref().map_or(&model_cfg, |m| &m.cfg);
    if cfg.vocab_size != pack.n_prototypes || cfg.embed_dim != pack.embed_dim {
        return Err("model and prototype pack dimensions differ".into());
    }
    let proto_lr = train_cfg.proto_lr.unwrap_or(0.25 * train_cfg.lr);
    if train_cfg.train_protos
        && (![train_cfg.lr, proto_lr]
            .iter()
            .all(|x| x.is_finite() && *x > 0.0))
    {
        return Err("encoder and prototype learning rates must be positive and finite".into());
    }
    let mut protos = load_proto_fp32(pack);
    let mut proto_state = train_cfg.train_protos.then(|| {
        let grad = vec![0.0; protos.len()];
        (AdamWState::for_params(&[proto_param(&mut protos)]), grad)
    });
    let mut proto_vk_slot = if let Some(vk) = VkGemm::global() {
        match vk.upload_cached(None, &protos) {
            Ok(slot) => {
                println!(
                    "[ctc-train] Vulkan cached prototypes slot={slot} on {}",
                    vk.device_info().device_name()
                );
                Some(slot)
            }
            Err(rc) => {
                println!("[ctc-train] Vulkan cache failed (rc={rc}), using CPU little_gemm");
                None
            }
        }
    } else {
        println!("[ctc-train] Vulkan unavailable, using CPU little_gemm");
        None
    };

    let id_to_char: Vec<char> = pack
        .entries
        .iter()
        .map(|e| e.ch.chars().next().unwrap_or('\u{FFFD}'))
        .collect();

    let mut model = init_model.unwrap_or_else(|| CtcModel::new(model_cfg.clone(), train_cfg.seed));
    let mut grads = model.zero_grads();
    let mut opt = AdamWState::new(&mut model);
    let validation = (train_cfg.eval_every > 0).then(|| {
        renderer.validation_batch(
            train_cfg.eval_samples,
            train_cfg.min_line_len,
            train_cfg.max_line_len,
            train_cfg.vn_heavy,
        )
    });

    println!(
        "[ctc-train] encoder_params={} vocab={} fonts={} (jp={} sc={} tc={}) bgs={} steps={} bs={} len={}..={} lr={:.2e}->{:.2e} uniform={:.2} bucket={}",
        model.encoder_param_count(),
        pack.n_prototypes,
        renderer.font_count(),
        renderer.jp_font_count(),
        renderer.sc_font_count(),
        renderer.tc_font_count(),
        renderer.bg_count(),
        train_cfg.steps,
        train_cfg.batch_size,
        train_cfg.min_line_len,
        train_cfg.max_line_len,
        train_cfg.lr,
        train_cfg.min_lr,
        train_cfg.uniform_prob,
        train_cfg.bucket_lengths
    );
    let _ = std::io::stdout().flush();
    let cfg_json = serde_json::to_string_pretty(train_cfg).map_err(|e| e.to_string())?;
    fs::write(out_dir.join("train_config.json"), &cfg_json).map_err(|e| e.to_string())?;

    let t_start = Instant::now();
    let mut loss_acc = 0.0f64;
    let mut aux_acc = 0.0f64;
    let mut loss_cnt = 0usize;
    let mut log_buf = String::new();

    for step in 0..train_cfg.steps {
        let step_seed = train_cfg.seed.wrapping_mul(1_000_003).wrapping_add(step as u64 + 1);
        let in_curriculum = step < train_cfg.curriculum_clean_steps;
        let use_vn_heavy = if in_curriculum { false } else { train_cfg.vn_heavy };
        let uniform_p = if in_curriculum {
            train_cfg.uniform_prob.min(0.08)
        } else {
            train_cfg.uniform_prob
        };
        let (min_len, max_len) = if in_curriculum {
            (train_cfg.min_line_len, train_cfg.max_line_len.min(10))
        } else if train_cfg.bucket_lengths && train_cfg.max_line_len > 14 {
            // Length-bucketed batches cut right-padding waste ~2x while keeping full 3..=32 coverage.
            let b = step % 20;
            if b < 5 {
                // 25% short (3..=12)
                (train_cfg.min_line_len, train_cfg.max_line_len.min(12))
            } else if b < 12 {
                // 35% medium (10..=22)
                (train_cfg.min_line_len.max(10).min(train_cfg.max_line_len), train_cfg.max_line_len.min(22))
            } else {
                // 40% long (20..=max_line_len)
                (train_cfg.min_line_len.max(20).min(train_cfg.max_line_len), train_cfg.max_line_len)
            }
        } else {
            (train_cfg.min_line_len, train_cfg.max_line_len)
        };
        let aux_w = if train_cfg.aux_weight <= 0.0 {
            0.0
        } else if step < train_cfg.aux_hold_steps {
            train_cfg.aux_weight
        } else if step < train_cfg.aux_hold_steps + train_cfg.aux_decay_steps {
            let p = (step - train_cfg.aux_hold_steps) as f32 / train_cfg.aux_decay_steps.max(1) as f32;
            train_cfg.aux_weight * 0.5 * (1.0 + (std::f32::consts::PI * p).cos())
        } else {
            0.0
        };
        let batch = renderer.render_batch_ex(
            train_cfg.batch_size,
            min_len,
            max_len,
            step_seed,
            use_vn_heavy,
            uniform_p,
        );

        grads.zero_all();
        let (loss, aux_loss, valid) = model.forward_backward_with_protos(
            &batch.input,
            batch.batch_size,
            batch.width,
            &batch.valid_t,
            &batch.targets,
            &protos,
            proto_vk_slot,
            if aux_w > 0.0 {
                Some(&batch.char_frames)
            } else {
                None
            },
            aux_w,
            &mut grads,
            proto_state.as_mut().map(|(_, grad)| grad.as_mut_slice()),
        );
        if valid == 0 || !loss.is_finite() {
            println!("[ctc-train] step={step} skipped (valid={valid}, loss={loss})");
            continue;
        }
        let lr = cosine_lr(step, train_cfg);
        let gnorm = opt.step(&mut model, &mut grads, lr, train_cfg.weight_decay, train_cfg.grad_clip);
        if let Some((adam, grad)) = &mut proto_state {
            let norm = adam.step_params(
                &mut [proto_param(&mut protos)],
                &[GradRef { data: grad }],
                proto_lr * (lr / train_cfg.lr),
                train_cfg.weight_decay,
                train_cfg.grad_clip,
            );
            if !norm.is_finite() {
                return Err(format!(
                    "non-finite prototype gradient at step {}",
                    step + 1
                ));
            }
            normalize_rows(&mut protos, pack.embed_dim)?;
            if let Some(slot) = proto_vk_slot {
                let vk = VkGemm::global().ok_or("missing Vulkan cache")?;
                if let Err(rc) = vk.upload_cached(Some(slot), &protos) {
                    eprintln!("Vulkan refresh failed ({rc}), switching to CPU");
                    proto_vk_slot = None;
                }
            }
        }

        loss_acc += loss as f64;
        aux_acc += aux_loss as f64;
        loss_cnt += 1;

        if (step + 1) % train_cfg.log_every == 0 || step == 0 || step + 1 == train_cfg.steps {
            let avg_loss = loss_acc / loss_cnt.max(1) as f64;
            let avg_aux = aux_acc / loss_cnt.max(1) as f64;
            let elapsed = t_start.elapsed().as_secs_f64();
            let sps = (step + 1) as f64 / elapsed.max(1e-6);
            let line = format!(
                "step {:>4}/{} | ctc {:.3} | aux {:.3} (w={:.2}) | gn {:.2} | lr {:.2e} | bb {:.2} | {:.2} st/s | {:.0}s",
                step + 1,
                train_cfg.steps,
                avg_loss,
                avg_aux,
                aux_w,
                gnorm,
                lr,
                model.blank_bias,
                sps,
                elapsed
            );
            println!("{line}");
            let _ = std::io::stdout().flush();
            log_buf.push_str(&line);
            log_buf.push('\n');
            let _ = fs::write(out_dir.join("train_log.txt"), &log_buf);
            loss_acc = 0.0;
            aux_acc = 0.0;
            loss_cnt = 0;
        }

        if train_cfg.eval_every > 0 && ((step + 1) % train_cfg.eval_every == 0 || step + 1 == train_cfg.steps) {
            let eval_batch = validation.as_ref().expect("validation enabled");
            let mut stats = CerStats::default();
            for bi in 0..eval_batch.batch_size {
                let sz = 32 * eval_batch.width;
                let inp = &eval_batch.input[bi * sz..(bi + 1) * sz];
                let pred_ids = model.decode_line_fp32(inp, eval_batch.width, eval_batch.valid_t[bi], &protos);
                let pred: String = pred_ids.into_iter().map(|id| id_to_char[id]).collect();
                let gt = &eval_batch.texts[bi];
                if bi < 2 {
                    println!("  [eval] gt=\"{gt}\" | pred=\"{pred}\"");
                }
                stats.record(&pred, gt);
            }
            let eline = format!(
                "  [eval] step {} synthetic VN ({} lines): CER={:.2}% LineExact={:.2}%",
                step + 1,
                stats.total_lines,
                stats.cer_pct(),
                stats.line_exact_pct()
            );
            println!("{eline}");
            let _ = std::io::stdout().flush();
            log_buf.push_str(&eline);
            log_buf.push('\n');
            let _ = fs::write(out_dir.join("train_log.txt"), &log_buf);
            if step + 1 < train_cfg.steps {
                save_checkpoint(
                    &model,
                    out_dir,
                    pack,
                    train_cfg.train_protos.then_some(&protos),
                )?;
            }
        }
    }

    fs::write(out_dir.join("train_log.txt"), log_buf).map_err(|e| e.to_string())?;
    save_checkpoint(&model, out_dir, pack, train_cfg.train_protos.then_some(&protos))?;
    let cfg_json = serde_json::to_string_pretty(train_cfg).map_err(|e| e.to_string())?;
    fs::write(out_dir.join("train_config.json"), cfg_json).map_err(|e| e.to_string())?;
    Ok(model)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adam_updates_unit_prototypes() {
        let mut p = [1.0, 0.0, 0.0, 1.0];
        let mut grad = [0.0, 0.5, -0.5, 0.0];
        let mut adam = AdamWState::for_params(&[proto_param(&mut p)]);
        for _ in 0..3 {
            adam.step_params(
                &mut [proto_param(&mut p)],
                &[GradRef { data: &mut grad }],
                0.01,
                0.01,
                2.0,
            );
            normalize_rows(&mut p, 2).unwrap();
            assert!(p[1] < 0.0 && p[2] > 0.0);
            for row in p.chunks_exact(2) {
                assert!((dot_f32(row, row) - 1.0).abs() < 1e-6);
            }
        }
        assert!(normalize_rows(&mut [0.0; 2], 2).is_err());
        assert!(normalize_rows(&mut [f32::NAN; 2], 2).is_err());
    }
}
