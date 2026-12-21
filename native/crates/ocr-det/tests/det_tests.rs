use std::path::PathBuf;
use std::time::Instant;

use ocr_det::{
    decode_orientation, extract_lines, ldet::{pack_q8_matrix, pack_t2_matrix, unpack_q8_matrix, unpack_t2_matrix},
    ExtractOptions, LdetFile, StandaloneDetector,
};

fn det_q8_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .join("runs/det_nano_q8_v3/det_q8.ldet")
}

#[test]
fn test_q8_and_t2_pack_unpack_roundtrip() {
    let out_f = 4;
    let in_f = 64;
    let mut w = vec![0.0f32; out_f * in_f];
    for (i, v) in w.iter_mut().enumerate() {
        *v = ((i as f32 * 0.37).sin()) * 1.5;
    }

    let (codes, scales, nb) = pack_q8_matrix(&w, out_f, in_f);
    assert_eq!(nb, 2);
    let recon_q8 = unpack_q8_matrix(&codes, &scales, out_f, in_f).unwrap();
    for (&a, &b) in w.iter().zip(recon_q8.iter()) {
        assert!((a - b).abs() < 0.03, "q8 error too large: {a} vs {b}");
    }

    let (packed, t2_scales) = pack_t2_matrix(&w, out_f, in_f);
    let recon_t2 = unpack_t2_matrix(&packed, &t2_scales, out_f, in_f).unwrap();
    assert_eq!(recon_t2.len(), w.len());
    assert!(recon_t2.iter().all(|v| v.is_finite()));
}

#[test]
fn test_ldet_load_and_save_roundtrip() {
    let path = det_q8_path();
    let ldet = LdetFile::load(&path).expect("failed to load det_q8.ldet");
    assert_eq!(ldet.file_bytes, 86_779);
    assert_eq!(ldet.header.version, 1);
    assert_eq!(ldet.header.config.out_stride, 2);
    assert_eq!(ldet.tensors.len(), 52);

    let tmp_path = std::env::temp_dir().join("ocr_det_roundtrip_test.ldet");
    ldet.save(&tmp_path).expect("failed to save .ldet");
    let reloaded = LdetFile::load(&tmp_path).expect("failed to reload .ldet");
    let _ = std::fs::remove_file(&tmp_path);

    assert_eq!(reloaded.tensors.len(), ldet.tensors.len());
    for (name, orig) in &ldet.tensors {
        let rt = &reloaded.tensors[name];
        assert_eq!(orig.shape, rt.shape);
        assert_eq!(orig.format, rt.format);
        for (&a, &b) in orig.data.iter().zip(rt.data.iter()) {
            assert!((a - b).abs() < 1e-4, "roundtrip mismatch on {name}: {a} vs {b}");
        }
    }
}

#[test]
fn test_bounded_oriented_bfs_expansion() {
    let h = 64usize;
    let w = 64usize;
    let mut pred = vec![-10.0f32; 4 * h * w];
    // Text mask covers the entire image (simulating noisy background)
    for i in 0..(h * w) {
        pred[i] = 10.0;
    }
    // Small horizontal kernel: 4px tall x 20px wide at y=30..34, x=20..40
    for y in 30..34 {
        for x in 20..40 {
            pred[h * w + y * w + x] = 10.0;
            pred[2 * h * w + y * w + x] = 1.0; // cos(0) = 1 -> horizontal
            pred[3 * h * w + y * w + x] = 0.0; // sin(0) = 0
        }
    }

    let regions = extract_lines(&pred, h, w, 2, &ExtractOptions::default());
    assert_eq!(regions.len(), 1);
    let r = &regions[0];
    assert!(!r.is_vertical);
    assert!(r.angle_deg.abs() < 1e-3);
    // Bounded BFS must NOT flood-fill to the entire 128x128 image!
    let bw = r.bbox_xyxy[2] - r.bbox_xyxy[0];
    let bh = r.bbox_xyxy[3] - r.bbox_xyxy[1];
    assert!(bw < 100, "BFS flooded horizontally: bw={bw}");
    assert!(bh < 40, "BFS flooded vertically: bh={bh}");

    let (ang, is_v) = decode_orientation(-1.0, 0.0);
    assert!(is_v);
    assert!((ang.to_degrees().abs() - 90.0).abs() < 1e-3);
}

#[test]
fn test_standalone_detector_forward_and_zero_fp() {
    let mut det = StandaloneDetector::load(det_q8_path()).expect("failed to load detector");

    // Blank white, light gray, mid-gray, and dark-gray hard-negative inputs -> 0 false positives
    let w = 160usize;
    let h = 96usize;
    for fill in [16u8, 128u8, 220u8, 255u8] {
        let rgb = vec![fill; w * h * 3];
        let regions = det.detect_lines(&rgb, w, h).expect("detect_lines rgb failed");
        assert!(
            regions.is_empty(),
            "expected 0 false positives on solid {fill} RGB, got {}",
            regions.len()
        );

        let gray = vec![fill; w * h];
        let regions_g = det.detect_lines(&gray, w, h).expect("detect_lines gray failed");
        assert!(
            regions_g.is_empty(),
            "expected 0 false positives on solid {fill} gray, got {}",
            regions_g.len()
        );
    }

    // Verify finite outputs on a smooth gradient hard-negative
    let mut grad = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let v = ((x * 255) / w) as u8;
            let idx = (y * w + x) * 3;
            grad[idx] = v;
            grad[idx + 1] = v;
            grad[idx + 2] = v;
        }
    }
    let (logits, oh, ow) = det.predict_chw(&vec![0.5f32; 3 * h * w], h, w);
    assert_eq!(oh, h / 2);
    assert_eq!(ow, w / 2);
    assert_eq!(logits.len(), 4 * oh * ow);
    assert!(logits.iter().all(|v| v.is_finite()));

    let grad_regions = det.detect_lines(&grad, w, h).expect("detect_lines grad failed");
    assert!(
        grad_regions.is_empty(),
        "expected 0 false positives on smooth gradient, got {}",
        grad_regions.len()
    );
}

#[test]
fn test_latency_benchmark_640x360() {
    let mut det = StandaloneDetector::load(det_q8_path()).expect("failed to load detector");
    let w = 640usize;
    let h = 360usize;
    let img = vec![240u8; w * h * 3];

    // Warmup
    let _ = det.detect_lines(&img, w, h).unwrap();

    let iters = 5;
    let t0 = Instant::now();
    for _ in 0..iters {
        let _ = det.detect_lines(&img, w, h).unwrap();
    }
    let mean_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
    let fp = det.memory_footprint();
    println!(
        "[ocr-det bench 640x360] mean_ms={mean_ms:.2} ms | file={} B | weights={} B | scratch={} B | total_ram={} B",
        fp.file_bytes, fp.unpacked_weights_bytes, fp.scratch_bytes, fp.total_ram_bytes
    );

    if !cfg!(debug_assertions) {
        assert!(
            mean_ms < 50.0,
            "release 640x360 latency {mean_ms:.2} ms exceeded 50 ms target"
        );
    }
}
