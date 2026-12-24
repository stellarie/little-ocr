use ocr_ctc::{
    ctc_greedy_decode, ctc_loss_and_grad_single, edit_distance, save_lctc, CerStats, CtcConfig,
    CtcModel, CtcRuntime, LctcFile, LineRenderer,
};
use ocr_formats::Q8PackFile;
use ocr_render::{BackgroundBank, FontBank};
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use std::path::PathBuf;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("..")
}

#[test]
fn test_ctc_greedy_decode_and_cer() {
    // blank = 4
    let n_cls = 5;
    let blank = 4;
    let seq = [4usize, 1, 1, 4, 1, 2, 2, 3, 4, 3];
    let mut logits = vec![-10.0f32; seq.len() * n_cls];
    for (t, &c) in seq.iter().enumerate() {
        logits[t * n_cls + c] = 10.0;
    }
    let dec = ctc_greedy_decode(&logits, seq.len(), n_cls, blank);
    assert_eq!(dec, vec![1, 1, 2, 3, 3]);

    assert_eq!(edit_distance(&['a', 'b', 'c'], &['a', 'c']), 1);
    let mut stats = CerStats::default();
    stats.record("あいう", "あいう");
    stats.record("あえう", "あいう");
    assert_eq!(stats.exact_lines, 1);
    assert_eq!(stats.total_lines, 2);
    assert!((stats.cer_pct() - 100.0 / 6.0).abs() < 1e-6);
}

#[test]
fn test_ctc_loss_finite_difference() {
    let mut rng = SmallRng::seed_from_u64(12345);
    let t_len = 8;
    let n_cls = 6;
    let blank = 5;
    let target = [1usize, 1, 3, 0]; // includes adjacent repeat!
    let mut logits: Vec<f32> = (0..t_len * n_cls).map(|_| rng.gen_range(-1.5..1.5)).collect();
    let mut dlogits = vec![0.0f32; t_len * n_cls];
    let mut scratch = Vec::new();
    let scale = 1.0 / target.len() as f32;

    let loss = ctc_loss_and_grad_single(
        &logits,
        t_len,
        n_cls,
        blank,
        &target,
        scale,
        &mut dlogits,
        &mut scratch,
    )
    .expect("valid ctc loss");
    assert!(loss.is_finite() && loss > 0.0);

    let eps = 1e-3f32;
    let mut max_err = 0.0f32;
    for idx in 0..logits.len() {
        let orig = logits[idx];
        logits[idx] = orig + eps;
        let lp = ctc_loss_and_grad_single(
            &logits,
            t_len,
            n_cls,
            blank,
            &target,
            scale,
            &mut vec![0.0; t_len * n_cls],
            &mut scratch,
        )
        .unwrap()
            * scale;
        logits[idx] = orig - eps;
        let lm = ctc_loss_and_grad_single(
            &logits,
            t_len,
            n_cls,
            blank,
            &target,
            scale,
            &mut vec![0.0; t_len * n_cls],
            &mut scratch,
        )
        .unwrap()
            * scale;
        logits[idx] = orig;

        let num = (lp - lm) / (2.0 * eps);
        let ana = dlogits[idx];
        let err = (num - ana).abs();
        if err > max_err {
            max_err = err;
        }
    }
    assert!(
        max_err < 2e-3,
        "CTC finite-diff max_err too large: {max_err}"
    );
}

#[test]
fn test_ctc_model_end_to_end_grad_check() {
    let cfg = CtcConfig {
        img_height: 32,
        stem_c0: 4,
        stem_c1: 8,
        stem_c2: 8,
        stem_res_block: true,
        hidden: 8,
        n_heads: 2,
        n_layers: 1,
        ffn: 16,
        max_rel_pos: 4,
        embed_dim: 32,
        cos_scale: 4.0,
        eps: 1e-5,
        vocab_size: 8,
    };
    let mut rng = SmallRng::seed_from_u64(7);
    let mut model = CtcModel::new(cfg.clone(), 42);
    let w = 24;
    let b = 2;
    let valid_t = [6usize, 5usize];
    let input: Vec<f32> = (0..b * 32 * w).map(|_| rng.gen_range(-1.0..1.0)).collect();
    let targets = vec![vec![1, 2, 1], vec![0, 0]];
    let mut protos: Vec<f32> = (0..cfg.vocab_size * cfg.embed_dim)
        .map(|_| rng.gen_range(-1.0..1.0))
        .collect();
    for r in 0..cfg.vocab_size {
        let row = &mut protos[r * cfg.embed_dim..(r + 1) * cfg.embed_dim];
        let n = row.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
        for v in row {
            *v /= n;
        }
    }

    let mut grads = model.zero_grads();
    let (loss0, valid) = model.forward_backward_step(&input, b, w, &valid_t, &targets, &protos, None, &mut grads);
    assert_eq!(valid, 2);
    assert!(loss0.is_finite());

    // Spot-check gradient on a few elements of EVERY parameter tensor.
    let eps = 1e-3f32;
    let n_groups = model.params_mut().len();
    let mut dp = vec![0.0; protos.len()];
    model.forward_backward_with_protos(
        &input,
        b,
        w,
        &valid_t,
        &targets,
        &protos,
        None,
        None,
        0.0,
        &mut model.zero_grads(),
        Some(&mut dp),
    );
    for index in [0, 33, 70, 225] {
        let loss = |delta| {
            let mut p = protos.clone();
            p[index] += delta;
            let row = &mut p
                .chunks_exact_mut(cfg.embed_dim)
                .nth(index / cfg.embed_dim)
                .unwrap();
            let norm = row.iter().map(|x| x * x).sum::<f32>().sqrt();
            row.iter_mut().for_each(|x| *x /= norm);
            model
                .forward_backward_step(
                    &input,
                    b,
                    w,
                    &valid_t,
                    &targets,
                    &p,
                    None,
                    &mut model.zero_grads(),
                )
                .0
        };
        let num = (loss(eps) - loss(-eps)) / (2.0 * eps);
        assert!((dp[index] - num).abs() < 0.002, "{} vs {num}", dp[index]);
    }
    let mut worst_rel = 0.0f32;
    let mut checked = 0usize;
    for gi in 0..n_groups {
        let (name, len) = {
            let p = model.params_mut();
            (p[gi].name, p[gi].data.len())
        };
        let pi = len / 2;
        let ana = grads.grads_mut()[gi].data[pi];
        let orig = model.params_mut()[gi].data[pi];

        model.params_mut()[gi].data[pi] = orig + eps;
        let (lp, _) = model.forward_backward_step(&input, b, w, &valid_t, &targets, &protos, None, &mut model.zero_grads());
        model.params_mut()[gi].data[pi] = orig - eps;
        let (lm, _) = model.forward_backward_step(&input, b, w, &valid_t, &targets, &protos, None, &mut model.zero_grads());
        model.params_mut()[gi].data[pi] = orig;

        let num = (lp - lm) / (2.0 * eps);
        let denom = ana.abs().max(num.abs()).max(1e-2);
        let rel = (ana - num).abs() / denom;
        if rel > worst_rel {
            worst_rel = rel;
        }
        if rel >= 0.05 {
            println!("  MISMATCH {name}[{pi}]: ana={ana:.6} num={num:.6} rel={rel:.4}");
        }
        checked += 1;
    }
    assert!(
        worst_rel < 0.05,
        "worst_rel={worst_rel:.5} exceeded tolerance"
    );
    assert!(checked > 20);
    println!("[grad-check] checked {checked} param groups, worst_rel={worst_rel:.5}");
}

#[test]
fn sc3_1_check_crop_before_resize() {
    use ocr_ctc::preprocess_line_u8;

    let gray = [0, 255, 128, 64];
    for (w, h, limit) in [
        (0, 2, 32),
        (2, 0, 32),
        (3, 2, 32),
        (1, 2, 32),
        (usize::MAX, 2, 32),
        (2, 2, 0),
    ] {
        assert_eq!(preprocess_line_u8(&gray, w, h, limit), (vec![], 0, 0));
    }
    assert_eq!(preprocess_line_u8(&[], 0, 0, 32), (vec![], 0, 0));
    let (pixels, width, steps) = preprocess_line_u8(&gray, 2, 2, 32);
    assert_eq!((width, steps), (32, 8));
    let image = image::GrayImage::from_raw(2, 2, gray.to_vec()).unwrap();
    let resized = image::imageops::resize(&image, 32, 32, image::imageops::FilterType::Triangle);
    let expected: Vec<_> = resized.iter().map(|&p| p as f32 / 127.5 - 1.0).collect();
    assert_eq!(pixels, expected);
}

#[test]
fn test_lctc_save_load_q8_and_runtime() {
    let root = repo_root();
    let pack_path = root.join("runs/v5_vk_r1/pack.q8pack");
    if !pack_path.is_file() {
        return;
    }
    let pack = Q8PackFile::load(&pack_path).expect("load pack");
    let mut cfg = CtcConfig::default();
    cfg.vocab_size = pack.n_prototypes;
    cfg.embed_dim = pack.embed_dim;
    let model = CtcModel::new(cfg, 99);
    let tmp_dir = std::env::temp_dir().join("ocr_ctc_roundtrip_test");
    let fp32_path = tmp_dir.join("m_fp32.lctc");
    let q8_path = tmp_dir.join("m_q8.lctc");
    save_lctc(&model, &fp32_path, false).expect("save fp32");
    save_lctc(&model, &q8_path, true).expect("save q8");

    let fp32_bytes = std::fs::metadata(&fp32_path).unwrap().len();
    let q8_bytes = std::fs::metadata(&q8_path).unwrap().len();
    assert!(q8_bytes < fp32_bytes / 2, "expected Q8 < 50% of FP32 size");

    let loaded = LctcFile::load(&fp32_path).expect("load fp32").to_fp32_model().expect("to model");
    assert_eq!(loaded.encoder_param_count(), model.encoder_param_count());
    println!(
        "[lctc] encoder_params={} fp32={:.2} MiB q8={:.2} MiB",
        model.encoder_param_count(),
        fp32_bytes as f64 / (1024.0 * 1024.0),
        q8_bytes as f64 / (1024.0 * 1024.0)
    );

    let rt = CtcRuntime::load(&q8_path, &pack_path).expect("load Q8 runtime");
    assert!(rt.recognize_line_u8(&[], 0, 0).is_empty());
    assert!(rt.recognize_line_u8(&[0; 3], 2, 2).is_empty());
    assert!(rt.recognize_line_u8(&[0; 5], 2, 2).is_empty());
    let dummy = vec![0.0f32; 32 * 64];
    let _pred = rt.recognize_normalized(&dummy, 64, 16);
    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_line_renderer_determinism_and_shape() {
    let root = repo_root();
    let pack_path = root.join("runs/v5_vk_r1/pack.q8pack");
    let fonts_dir = root.join("data/fonts");
    let bgs_dir = root.join("runs/steam_vn_corpus/backgrounds");
    if !pack_path.is_file() || !fonts_dir.is_dir() {
        return;
    }
    let pack = Q8PackFile::load(&pack_path).unwrap();
    let fonts = FontBank::from_dir(&fonts_dir).unwrap();
    let bgs = BackgroundBank::from_dir(&bgs_dir, 64);
    let renderer = LineRenderer::new(fonts, bgs, &pack);

    let b1 = renderer.render_batch(4, 4, 12, 123, true);
    let b2 = renderer.render_batch(4, 4, 12, 123, true);
    assert_eq!(b1.width % 4, 0);
    assert_eq!(b1.input, b2.input);
    assert_eq!(b1.targets, b2.targets);
    assert_eq!(b1.valid_t, b2.valid_t);
    for &v in &b1.input {
        assert!((-1.0..=1.0).contains(&v), "pixel out of range: {v}");
    }

    // Long 32-char lines must render cleanly past 512px (up to 1024px) without clipping.
    let bl = renderer.render_batch(4, 30, 32, 456, true);
    assert_eq!(bl.width % 4, 0);
    assert!(bl.width > 512 && bl.width <= 1024, "expected 512 < width <= 1024 for 30..32 chars, got {}", bl.width);
    for &v in &bl.input {
        assert!((-1.0..=1.0).contains(&v), "long pixel out of range: {v}");
    }
}
