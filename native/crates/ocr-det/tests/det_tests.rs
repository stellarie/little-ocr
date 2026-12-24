use std::path::PathBuf;
use std::time::Instant;

use ocr_det::{
    crop_polygon_masked_gray, decode_orientation, dedup_contained_boxes, extract_lines,
    ldet::{pack_q8_matrix, pack_t2_matrix, unpack_q8_matrix, unpack_t2_matrix},
    merge_tiled_regions, unclip_box, DetectedLineRegion, ExtractOptions, LdetFile,
    StandaloneDetector,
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
    let (logits, oh, ow) = det.predict_chw(&vec![0.5f32; 3 * h * w], h, w).unwrap();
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
fn sc2_1_reject_invalid_shapes_before_allocation() {
    let mut det = StandaloneDetector::load(det_q8_path()).unwrap();
    let opts = ExtractOptions::default();
    for (w, h) in [(0, 4), (4, 0), (0, 0)] {
        assert!(det.detect_lines(&[], w, h).unwrap().is_empty());
        assert!(det.detect_tiled(&[], w, h, &opts, 1, 4).unwrap().is_empty());
    }
    for (w, h, len) in [
        (4, 4, 15),
        (4, 4, 49),
        (2000, 1080, 4),
        (0, 1, 1),
        (usize::MAX, 2, 0),
    ] {
        assert!(det.detect_lines(&vec![0; len], w, h).is_err());
        assert!(det.detect_tiled(&vec![0; len], w, h, &opts, 1, 4).is_err());
    }
    for (w, h, len) in [
        (0, 4, 0),
        (4, 4, 16),
        (4, 4, 47),
        (4, 4, 49),
        (usize::MAX, 2, 0),
    ] {
        assert!(det.predict_chw(&vec![0.0; len], h, w).is_err());
    }
    assert_eq!(det.memory_footprint().scratch_bytes, 0);
}

#[test]
fn sc2_3_mixed_sizes_reuse_scratch() {
    let mut det = StandaloneDetector::load(det_q8_path()).unwrap();
    let input = |w, h| {
        (0..3 * h * w)
            .map(|i| (i % 251) as f32 / 250.0)
            .collect::<Vec<_>>()
    };
    let small = input(641, 359);
    let first = det.predict_chw(&small, 359, 641).unwrap();
    det.predict_chw(&input(800, 450), 450, 800).unwrap();
    assert!(det.memory_footprint().scratch_bytes <= 12 * 1024 * 1024);
    assert_eq!(first, det.predict_chw(&small, 359, 641).unwrap());
    det.detect_lines(&vec![0; 960 * 640], 960, 640).unwrap();
    assert!(det.memory_footprint().scratch_bytes <= 16 * 1024 * 1024);
}

#[test]
fn test_latency_benchmark_640x360() {
    let mut det = StandaloneDetector::load(det_q8_path()).expect("failed to load detector");
    let w = 640usize;
    let h = 360usize;
    let img = vec![240u8; w * h * 3];

    // Warmup
    let _ = det.detect_lines(&img, w, h).unwrap();

    let iters = 10;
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
            mean_ms < 65.0,
            "release 640x360 latency {mean_ms:.2} ms exceeded 65 ms target"
        );
    }
}

fn make_region(bbox: [i32; 4], score: f32) -> DetectedLineRegion {
    let w = (bbox[2] - bbox[0]).max(0) as usize;
    let h = (bbox[3] - bbox[1]).max(0) as usize;
    DetectedLineRegion {
        bbox_xyxy: bbox,
        center_xy: [
            0.5 * (bbox[0] + bbox[2]) as f32,
            0.5 * (bbox[1] + bbox[3]) as f32,
        ],
        angle_rad: 0.0,
        angle_deg: 0.0,
        is_vertical: false,
        deskew_deg: 0.0,
        score,
        area_px: w * h,
    }
}

#[test]
fn sc1_1_tighten_ink_only() {
    use ocr_det::postprocess::tighten_box_vertical;

    let mut gray = [0; 8 * 32];
    for row in gray.chunks_mut(8).take(18).skip(8) {
        row[4..].fill(255);
    }
    let rgb: Vec<_> = gray.iter().flat_map(|&v| [v; 3]).collect();
    let original = make_region([-2, -3, 10, 35], 0.9);
    for (pixels, channels) in [(&gray[..], 1), (&rgb[..], 3)] {
        let mut r = original.clone();
        tighten_box_vertical(&mut r, pixels, 8, 32, channels);
        assert_eq!(r, make_region([0, 6, 8, 20], 0.9));
    }
    for (pixels, channels) in [
        (&gray[..255], 1),
        (&rgb[..], 1),
        (&gray[..], 0),
        (&gray[..], 2),
        (&[0; 256][..], 1),
    ] {
        let mut r = original.clone();
        tighten_box_vertical(&mut r, pixels, 8, 32, channels);
        assert_eq!(r, original);
    }
    for angle in [f32::NAN, f32::INFINITY, -16.0] {
        let mut r = original.clone();
        r.angle_deg = angle;
        tighten_box_vertical(&mut r, &gray, 8, 32, 1);
        assert_eq!(r.bbox_xyxy, original.bbox_xyxy);
    }
}

#[test]
fn sc1_2_stitch_thresholds_on_both_axes() {
    for vertical in [false, true] {
        let line = |x, y| {
            let mut r = make_region([x, y, x + 40, y + 20], 0.9);
            if vertical {
                r.bbox_xyxy = [y, x, y + 20, x + 40];
                r.is_vertical = true;
            }
            r
        };
        for (gap, shift, count) in [(17, 7, 1), (18, 0, 2), (0, 8, 2)] {
            let boxes = vec![line(0, 0), line(40 + gap, shift)];
            assert_eq!(ocr_det::stitch_split_lines(boxes).len(), count);
        }
    }
}

#[test]
fn dialogue_ignores_speaker_and_ui_but_keeps_short_tail() {
    let lines = [
        [20, 40, 620, 72],
        [144, 492, 244, 522],
        [140, 540, 970, 570],
        [155, 586, 210, 616],
        [1000, 585, 1230, 608],
    ]
    .map(|b| make_region(b, 0.9));
    assert_eq!(
        ocr_det::select_dialogue_regions(&lines, 1280, 720),
        lines[2..4]
    );
    for slice in [&lines[..1], &lines[3..4], &lines[..0]] {
        assert_eq!(ocr_det::select_dialogue_regions(slice, 1280, 720), slice);
    }
}

#[test]
fn dialogue_preserves_full_page_and_short_reply() {
    let page: Vec<_> = (2..=12)
        .map(|i| make_region([100, 50 * i, 790, 50 * i + 30], 0.95))
        .collect();
    assert_eq!(ocr_det::select_dialogue_regions(&page, 1280, 720), page);
    let short = [[120, 485, 240, 515], [132, 530, 177, 560]].map(|b| make_region(b, 0.9));
    assert!(ocr_det::select_dialogue_regions(&short, 1280, 720).contains(&short[1]));
    for right in [190, 230] {
        let lead = [[140, 540, right, 570], [140, 586, 970, 616]].map(|b| make_region(b, 0.9));
        assert_eq!(ocr_det::select_dialogue_regions(&lead, 1280, 720), lead);
    }
}

#[test]
fn adaptive_margin_respects_nearby_rows() {
    let line = make_region([20, 40, 120, 60], 0.9);
    let neighbors =
        [[0, 10, 19, 38], [100, 62, 170, 82], [125, 60, 200, 80]].map(|b| make_region(b, 0.9));
    assert_eq!(
        ocr_det::unclip_box_adaptive(&line, &[], 200, 100),
        [18, 36, 122, 64]
    );
    assert_eq!(
        ocr_det::unclip_box_adaptive(&line, &neighbors, 200, 100),
        [18, 39, 122, 61]
    );
}

#[test]
fn test_dedup_contained_boxes() {
    // Inner fragment box (lower score) contained in outer box -> dropped
    let outer = make_region([10, 10, 110, 50], 0.90);
    let inner_frag = make_region([20, 15, 60, 45], 0.75);
    // Distinct higher-scoring inner box (score > outer + 0.05 and low IoU) -> kept
    let outer_weak = make_region([200, 10, 400, 90], 0.60);
    let inner_strong = make_region([220, 20, 270, 50], 0.92);
    // Non-overlapping box -> kept
    let separate = make_region([10, 100, 110, 140], 0.85);

    let res = dedup_contained_boxes(
        vec![
            outer.clone(),
            inner_frag,
            outer_weak.clone(),
            inner_strong.clone(),
            separate.clone(),
        ],
        0.8,
    );
    assert_eq!(res.len(), 4);
    assert!(res.iter().any(|r| r.bbox_xyxy == outer.bbox_xyxy));
    assert!(res.iter().any(|r| r.bbox_xyxy == outer_weak.bbox_xyxy));
    assert!(res.iter().any(|r| r.bbox_xyxy == inner_strong.bbox_xyxy));
    assert!(res.iter().any(|r| r.bbox_xyxy == separate.bbox_xyxy));
}

#[test]
fn test_unclip_box_center_anchored_and_clamped() {
    // Center-anchored expansion: [10, 20, 30, 40] (20x20, center 20,30) -> 1.5x w, 2.0x h -> 30x40 -> [5, 10, 35, 50]
    let expanded = unclip_box([10, 20, 30, 40], 1.5, 2.0, 100, 100);
    assert_eq!(expanded, [5, 10, 35, 50]);

    // Clamped to image bounds [0, img_w] x [0, img_h]
    let clamped = unclip_box([0, 0, 20, 20], 3.0, 3.0, 25, 25);
    assert_eq!(clamped, [0, 0, 25, 25]);
}

#[test]
fn test_crop_polygon_masked_gray() {
    // 10x10 image filled with 100, diamond polygon inside [2..8, 2..8]
    let img_w = 10u32;
    let img_h = 10u32;
    let img = vec![100u8; (img_w * img_h) as usize];
    let diamond = [(5.0, 2.0), (8.0, 5.0), (5.0, 8.0), (2.0, 5.0)];
    let fill = 255u8;

    let (crop, cw, ch) = crop_polygon_masked_gray(&img, img_w, img_h, &diamond, fill);
    assert_eq!((cw, ch), (6, 6));
    assert_eq!(crop.len(), 36);
    // Center pixel (3, 3) in crop -> global (5.5, 5.5) is inside diamond -> 100
    assert_eq!(crop[3 * 6 + 3], 100);
    // Corner pixel (0, 0) in crop -> global (2.5, 2.5) is outside diamond -> fill (255)
    assert_eq!(crop[0], fill);
    assert_eq!(crop[5], fill);
    assert_eq!(crop[5 * 6], fill);
    assert_eq!(crop[5 * 6 + 5], fill);
}

#[test]
fn test_tiled_merge() {

    // Tiled merge: global box + overlapping tile box + contained fragment + separate tile box
    let global_box = make_region([100, 100, 300, 140], 0.85);
    let tile_dup = make_region([102, 101, 298, 139], 0.92); // high IoU with global_box
    let tile_frag = make_region([120, 105, 180, 135], 0.70); // contained in global/tile_dup
    let tile_other = make_region([500, 100, 700, 140], 0.88);

    let merged = merge_tiled_regions(
        vec![global_box, tile_dup.clone(), tile_frag, tile_other.clone()],
        0.8,
        0.5,
    );
    assert_eq!(merged.len(), 2);
    assert_eq!(merged[0].bbox_xyxy, tile_dup.bbox_xyxy);
    assert_eq!(merged[1].bbox_xyxy, tile_other.bbox_xyxy);

    // Smoke test StandaloneDetector::detect_tiled on a large blank image (>768) -> 0 FP
    let mut det = StandaloneDetector::load(det_q8_path()).expect("failed to load detector");
    let big_w = 960usize;
    let big_h = 480usize;
    let blank = vec![240u8; big_w * big_h];
    let regs = det
        .detect_tiled(&blank, big_w, big_h, &ExtractOptions::default(), 1, 4)
        .expect("detect_tiled failed");
    assert!(regs.is_empty(), "expected 0 FP on blank 960x480 tiled image");
}

#[test]
fn test_det_v4_trainer_single_step_and_e2e_metrics() {
    use ocr_det::e2e_bench::levenshtein_chars;
    use ocr_det::train::{DetTrainConfig, TrainableDetector};

    assert_eq!(levenshtein_chars("一期一会", "一期一会"), 0);
    assert_eq!(levenshtein_chars("一期一会", "一期一"), 1);

    let mut model =
        TrainableDetector::from_ldet_path(det_q8_path()).expect("failed to load warm-start");
    let h = 64usize;
    let w = 64usize;
    let oh = h / 2;
    let ow = w / 2;
    let x = vec![0.5f32; 3 * h * w];
    let mut tgt = vec![0.0f32; 4 * oh * ow];
    for y in 12..20 {
        for xx in 6..26 {
            let idx = y * ow + xx;
            tgt[idx] = 1.0;
            if (14..18).contains(&y) && (8..24).contains(&xx) {
                tgt[oh * ow + idx] = 1.0;
                tgt[2 * oh * ow + idx] = 1.0;
            }
        }
    }
    let cfg = DetTrainConfig::default();
    let mut g1 = model.zero_grads();
    let loss1 = model.forward_backward_sample(&x, h, w, &tgt, &cfg, &mut g1);
    assert!(loss1.total.is_finite());
    model.adamw_step(&g1, 1.0, 1e-3, 0.0, 2.0);
    let mut g2 = model.zero_grads();
    let loss2 = model.forward_backward_sample(&x, h, w, &tgt, &cfg, &mut g2);
    assert!(loss2.total.is_finite());
    assert!(
        loss2.total < loss1.total,
        "expected loss to decrease after 1 AdamW step: {} -> {}",
        loss1.total,
        loss2.total
    );
}
