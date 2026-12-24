use std::path::PathBuf;
use std::time::Instant;

use ab_glyph::{point, Font, FontVec, PxScale, ScaleFont};
use ocr_det::{
    merge_tiled_regions, DetectedLineRegion, ExtractOptions, StandaloneDetector,
};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..")
}

fn det_q8_path() -> PathBuf {
    repo_root().join("runs/det_nano_q8_v3/det_q8.ldet")
}

fn font_path() -> PathBuf {
    repo_root().join("data/fonts/NotoSansJP-Regular.ttf")
}

/// Render a single horizontal line of text onto an RGB buffer and return its tight GT bbox [x0, y0, x1, y1].
fn render_line(
    rgb: &mut [u8],
    img_w: usize,
    img_h: usize,
    font: &FontVec,
    px: f32,
    start_x: f32,
    baseline_y: f32,
    text: &str,
    fg: [u8; 3],
) -> [i32; 4] {
    let scale = PxScale::from(px);
    let scaled = font.as_scaled(scale);
    let mut pen_x = start_x;
    let mut min_x = i32::MAX;
    let mut min_y = i32::MAX;
    let mut max_x = i32::MIN;
    let mut max_y = i32::MIN;

    for ch in text.chars() {
        let gid = scaled.glyph_id(ch);
        let glyph = gid.with_scale_and_position(scale, point(pen_x, baseline_y));
        if let Some(outlined) = font.outline_glyph(glyph) {
            let bb = outlined.px_bounds();
            let gx0 = bb.min.x.floor() as i32;
            let gy0 = bb.min.y.floor() as i32;
            outlined.draw(|lx, ly, cov| {
                let x = gx0 + lx as i32;
                let y = gy0 + ly as i32;
                if x < 0 || y < 0 || x >= img_w as i32 || y >= img_h as i32 {
                    return;
                }
                let a = cov.clamp(0.0, 1.0);
                if a > 0.05 {
                    min_x = min_x.min(x);
                    min_y = min_y.min(y);
                    max_x = max_x.max(x + 1);
                    max_y = max_y.max(y + 1);
                }
                let idx = (y as usize * img_w + x as usize) * 3;
                for c in 0..3 {
                    let bg = rgb[idx + c] as f32;
                    let blended = bg * (1.0 - a) + fg[c] as f32 * a;
                    rgb[idx + c] = blended.round().clamp(0.0, 255.0) as u8;
                }
            });
        }
        pen_x += scaled.h_advance(gid);
    }
    [min_x, min_y, max_x, max_y]
}

fn resize_bilinear_rgb(src: &[u8], src_w: usize, src_h: usize, dst_w: usize, dst_h: usize) -> Vec<u8> {
    let mut out = vec![0u8; dst_w * dst_h * 3];
    let sx = src_w as f32 / dst_w as f32;
    let sy = src_h as f32 / dst_h as f32;
    for dy in 0..dst_h {
        let y = ((dy as f32 + 0.5) * sy - 0.5).clamp(0.0, (src_h - 1) as f32);
        let y0 = y.floor() as usize;
        let y1 = (y0 + 1).min(src_h - 1);
        let fy = y - y0 as f32;
        for dx in 0..dst_w {
            let x = ((dx as f32 + 0.5) * sx - 0.5).clamp(0.0, (src_w - 1) as f32);
            let x0 = x.floor() as usize;
            let x1 = (x0 + 1).min(src_w - 1);
            let fx = x - x0 as f32;
            let dst_base = (dy * dst_w + dx) * 3;
            for c in 0..3 {
                let p00 = src[(y0 * src_w + x0) * 3 + c] as f32;
                let p01 = src[(y0 * src_w + x1) * 3 + c] as f32;
                let p10 = src[(y1 * src_w + x0) * 3 + c] as f32;
                let p11 = src[(y1 * src_w + x1) * 3 + c] as f32;
                let top = p00 + fx * (p01 - p00);
                let bot = p10 + fx * (p11 - p10);
                out[dst_base + c] = (top + fy * (bot - top)).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

fn crop_rgb(src: &[u8], src_w: usize, x0: usize, y0: usize, cw: usize, ch: usize) -> Vec<u8> {
    let mut out = vec![0u8; cw * ch * 3];
    let row_bytes = cw * 3;
    for y in 0..ch {
        let src_off = ((y0 + y) * src_w + x0) * 3;
        let dst_off = y * row_bytes;
        out[dst_off..dst_off + row_bytes].copy_from_slice(&src[src_off..src_off + row_bytes]);
    }
    out
}

fn sliding_window_starts(dim: usize, tile: usize, overlap: usize) -> Vec<usize> {
    if dim <= tile {
        return vec![0];
    }
    let stride = tile.saturating_sub(overlap).max(1);
    let mut starts = Vec::new();
    let mut pos = 0usize;
    while pos + tile < dim {
        starts.push(pos);
        pos += stride;
    }
    let last = dim - tile;
    if starts.last().copied() != Some(last) {
        starts.push(last);
    }
    starts
}

/// Overlapping sliding-window detection at 1:1 native scale (no downscaling).
fn detect_sliding_window(
    det: &mut StandaloneDetector,
    rgb: &[u8],
    w: usize,
    h: usize,
    opts: &ExtractOptions,
    tile_size: usize,
    overlap: usize,
) -> (Vec<DetectedLineRegion>, usize) {
    let xs = sliding_window_starts(w, tile_size, overlap);
    let ys = sliding_window_starts(h, tile_size, overlap);
    let mut all = Vec::new();
    let mut n_tiles = 0usize;

    for &y0 in &ys {
        let th = tile_size.min(h - y0);
        for &x0 in &xs {
            let tw = tile_size.min(w - x0);
            let tile = crop_rgb(rgb, w, x0, y0, tw, th);
            let regs = det.detect_lines_with_options(&tile, tw, th, opts).unwrap();
            for mut r in regs {
                r.bbox_xyxy[0] = (r.bbox_xyxy[0] + x0 as i32).clamp(0, w as i32);
                r.bbox_xyxy[1] = (r.bbox_xyxy[1] + y0 as i32).clamp(0, h as i32);
                r.bbox_xyxy[2] = (r.bbox_xyxy[2] + x0 as i32).clamp(0, w as i32);
                r.bbox_xyxy[3] = (r.bbox_xyxy[3] + y0 as i32).clamp(0, h as i32);
                r.center_xy[0] += x0 as f32;
                r.center_xy[1] += y0 as f32;
                all.push(r);
            }
            n_tiles += 1;
        }
    }
    (merge_tiled_regions(all, 0.8, 0.5), n_tiles)
}

/// A GT line is considered recalled if the union of matching predicted boxes covers >= 50% of its width
/// (with vertical overlap >= 40% of GT height), OR a single box has IoU >= 0.30.
fn measure_recall(gt_boxes: &[[i32; 4]], preds: &[DetectedLineRegion]) -> (usize, usize) {
    let mut matched = 0usize;
    for &gt in gt_boxes {
        let gt_w = (gt[2] - gt[0]).max(1) as f32;
        let gt_h = (gt[3] - gt[1]).max(1) as f32;

        // Collect x-intervals of predictions that overlap this GT line vertically.
        let mut intervals: Vec<(i32, i32)> = Vec::new();
        for p in preds {
            let pb = p.bbox_xyxy;
            let iy0 = gt[1].max(pb[1]);
            let iy1 = gt[3].min(pb[3]);
            let iv = (iy1 - iy0).max(0) as f32;
            if iv / gt_h < 0.4 {
                continue;
            }
            let ix0 = gt[0].max(pb[0]);
            let ix1 = gt[2].min(pb[2]);
            if ix1 > ix0 {
                intervals.push((ix0, ix1));
            }
        }
        intervals.sort_unstable();
        let mut covered_w = 0i32;
        let mut cur_l = 0i32;
        let mut cur_r = -1i32;
        for (l, r) in intervals {
            if cur_r < 0 {
                cur_l = l;
                cur_r = r;
            } else if l <= cur_r {
                cur_r = cur_r.max(r);
            } else {
                covered_w += cur_r - cur_l;
                cur_l = l;
                cur_r = r;
            }
        }
        if cur_r >= 0 {
            covered_w += cur_r - cur_l;
        }
        if (covered_w as f32 / gt_w) >= 0.5 {
            matched += 1;
        }
    }
    (matched, gt_boxes.len())
}

fn run_case(
    det: &mut StandaloneDetector,
    name: &str,
    rgb: &[u8],
    w: usize,
    h: usize,
    gt: &[[i32; 4]],
) {
    let opts = ExtractOptions::default();
    println!("\n=== {name} ({w}x{h}, {} GT lines) ===", gt.len());

    // (a1) Single-pass downscaled to max_side=768 (what detect_tiled's global view does)
    let g_scale = 768.0f32 / (w.max(h) as f32);
    let gw = ((w as f32 * g_scale).round() as usize).max(16);
    let gh = ((h as f32 * g_scale).round() as usize).max(16);
    let t0 = Instant::now();
    let down = resize_bilinear_rgb(rgb, w, h, gw, gh);
    let mut regs_down = det.detect_lines_with_options(&down, gw, gh, &opts).unwrap();
    let sx = w as f32 / gw as f32;
    let sy = h as f32 / gh as f32;
    for r in &mut regs_down {
        r.bbox_xyxy = [
            (r.bbox_xyxy[0] as f32 * sx).round() as i32,
            (r.bbox_xyxy[1] as f32 * sy).round() as i32,
            (r.bbox_xyxy[2] as f32 * sx).round() as i32,
            (r.bbox_xyxy[3] as f32 * sy).round() as i32,
        ];
    }
    let ms_down = t0.elapsed().as_secs_f64() * 1000.0;
    let (m_down, tot) = measure_recall(gt, &regs_down);
    println!(
        "  (a1) Single-pass downscaled ({gw}x{gh}): recall = {m_down}/{tot} ({:.1}%), boxes = {}, latency = {ms_down:.1} ms",
        100.0 * m_down as f64 / tot as f64,
        regs_down.len()
    );

    // (a2) Single-pass full native resolution (no downscaling, no tiling)
    let t0 = Instant::now();
    let regs_full = det.detect_lines_with_options(rgb, w, h, &opts).unwrap();
    let ms_full = t0.elapsed().as_secs_f64() * 1000.0;
    let (m_full, _) = measure_recall(gt, &regs_full);
    println!(
        "  (a2) Single-pass full-res ({w}x{h}):   recall = {m_full}/{tot} ({:.1}%), boxes = {}, latency = {ms_full:.1} ms",
        100.0 * m_full as f64 / tot as f64,
        regs_full.len()
    );

    // (b) Upgraded detect_tiled(rgb, w, h, &opts, 1, 4)
    let t0 = Instant::now();
    let regs_tiled = det.detect_tiled(rgb, w, h, &opts, 1, 4).unwrap();
    let ms_tiled = t0.elapsed().as_secs_f64() * 1000.0;
    let (m_tiled, _) = measure_recall(gt, &regs_tiled);
    println!(
        "  (b)  Upgraded detect_tiled(1, 4):       recall = {m_tiled}/{tot} ({:.1}%), boxes = {}, latency = {ms_tiled:.1} ms",
        100.0 * m_tiled as f64 / tot as f64,
        regs_tiled.len()
    );

    assert_eq!(
        m_tiled, tot,
        "{name}: detect_tiled expected 100% recall ({tot}/{tot}), got {m_tiled}/{tot} (boxes={})\n  gt={gt:?}\n  preds={:?}",
        regs_tiled.len(),
        regs_tiled.iter().map(|r| r.bbox_xyxy).collect::<Vec<_>>()
    );

    // (c) Overlapping sliding-window 768x768 tiles, 128px overlap, 1:1 native scale
    let t0 = Instant::now();
    let (regs_sw, n_tiles) = detect_sliding_window(det, rgb, w, h, &opts, 768, 128);
    let ms_sw = t0.elapsed().as_secs_f64() * 1000.0;
    let (m_sw, _) = measure_recall(gt, &regs_sw);
    println!(
        "  (c)  Sliding-window 768x768 (ov=128, {n_tiles} tiles): recall = {m_sw}/{tot} ({:.1}%), boxes = {}, latency = {ms_sw:.1} ms",
        100.0 * m_sw as f64 / tot as f64,
        regs_sw.len()
    );
}

#[test]
#[ignore]
fn repro_large_image_downscale_failure() {
    let mut det = StandaloneDetector::load(det_q8_path()).expect("failed to load det_q8.ldet");
    let font_bytes = std::fs::read(font_path()).expect("failed to read NotoSansJP-Regular.ttf");
    let font = FontVec::try_from_vec(font_bytes).expect("failed to parse font");

    // Warmup
    let warmup = vec![240u8; 320 * 180 * 3];
    let _ = det.detect_lines(&warmup, 320, 180).unwrap();

    // Case 1: 2000 x 2800 A4 document page with 12 lines of 26px Japanese/Chinese body text
    let a4_w = 2000usize;
    let a4_h = 2800usize;
    let mut a4_rgb = vec![248u8; a4_w * a4_h * 3];
    let a4_lines = [
        "第一章 高解像度文書における文字検出の課題について",
        "現代の光学文字認識システムでは、入力画像の解像度が非常に重要です。",
        "大きなページ画像をそのまま縮小すると、小さな文字が潰れてしまいます。",
        "特に日本語や中国語の漢字は画数が多く、縮小による劣化が顕著に現れます。",
        "本実験では二千掛ける二千八百画素の文書画像を用いて検出率を検証します。",
        "一括縮小処理では文字の高さが十画素未満になり、検出器が見失う原因になります。",
        "一方で適切なタイル分割を行うことで、元の解像度を維持したまま処理できます。",
        "タイル境界で文字が分断されないよう、重複領域を設けることが効果的です。",
        "各タイルから得られた検出結果を元の座標系へ戻し、重複を統合します。",
        "包含関係の除去と非最大抑制を組み合わせることで、綺麗な行領域が得られます。",
        "この手法により、高精細な資料でも高い再現率と実用的な速度を両立できます。",
        "最後に、異なる画面解像度での挙動を比較し、最適なパラメータを決定します。",
    ];
    let mut a4_gt = Vec::new();
    for (i, line) in a4_lines.iter().enumerate() {
        let y = 260.0 + i as f32 * 200.0;
        let bbox = render_line(&mut a4_rgb, a4_w, a4_h, &font, 26.0, 200.0, y, line, [24, 24, 24]);
        a4_gt.push(bbox);
    }
    run_case(&mut det, "Case 1: A4 Document (26px JP)", &a4_rgb, a4_w, a4_h, &a4_gt);

    // Case 2: 2560 x 1440 1440p desktop/VN screenshot with 6 lines of 20px Japanese text
    let vn_w = 2560usize;
    let vn_h = 1440usize;
    let mut vn_rgb = vec![0u8; vn_w * vn_h * 3];
    // Subtle dark slate background
    for px in vn_rgb.chunks_exact_mut(3) {
        px[0] = 26;
        px[1] = 30;
        px[2] = 40;
    }
    let vn_lines = [
        ("システム設定：解像度二五六〇掛ける一四四〇", 120.0, 120.0),
        ("現在の進行状況：第三章「夜の図書館」", 120.0, 180.0),
        ("「お兄ちゃん、こんな夜遅くまで画面を見続けて大丈夫？」", 360.0, 1080.0),
        ("「大きい画面のスクリーンショットだと、小さい文字が潰れちゃうんだよ」", 360.0, 1140.0),
        ("「なるほど、それならタイル分割で等倍のまま読めば解決だね！」", 360.0, 1200.0),
        ("オート再生：オフ　スキップ：既読のみ　履歴を見る", 360.0, 1290.0),
    ];
    let mut vn_gt = Vec::new();
    for &(line, x, y) in &vn_lines {
        let bbox = render_line(&mut vn_rgb, vn_w, vn_h, &font, 20.0, x, y, line, [238, 240, 244]);
        vn_gt.push(bbox);
    }
    run_case(&mut det, "Case 2: 1440p VN/Desktop (20px JP)", &vn_rgb, vn_w, vn_h, &vn_gt);

    // Case 3: 3440 x 220 ultrawide strip with 2 lines of 24px Japanese text
    let uw_w = 3440usize;
    let uw_h = 220usize;
    let mut uw_rgb = vec![248u8; uw_w * uw_h * 3];
    let uw_lines = [
        (
            "ウルトラワイド画面の横長ウィンドウでも縮小せずに等倍タイリングで文字を綺麗に検出できます。境界の結合処理も正常に動作します。",
            120.0,
            78.0,
        ),
        (
            "第二行目のテキストも同様に三千四百四十掛ける二百二十の極端なアスペクト比で高い再現率を維持します。",
            120.0,
            158.0,
        ),
    ];
    let mut uw_gt = Vec::new();
    for &(line, x, y) in &uw_lines {
        let bbox = render_line(&mut uw_rgb, uw_w, uw_h, &font, 24.0, x, y, line, [24, 24, 24]);
        uw_gt.push(bbox);
    }
    run_case(&mut det, "Case 3: Ultrawide Strip 3440x220 (24px JP)", &uw_rgb, uw_w, uw_h, &uw_gt);

    // Case 4: 220 x 2400 tall narrow strip with 6 stacked lines of 22px text
    let tn_w = 220usize;
    let tn_h = 2400usize;
    let mut tn_rgb = vec![248u8; tn_w * tn_h * 3];
    let tn_lines = [
        ("縦長ウィンドウ", 20.0, 180.0),
        ("等倍スライド", 20.0, 560.0),
        ("第三項目確認", 20.0, 960.0),
        ("第四項目確認", 20.0, 1360.0),
        ("第五項目確認", 20.0, 1760.0),
        ("最終行テスト", 20.0, 2160.0),
    ];
    let mut tn_gt = Vec::new();
    for &(line, x, y) in &tn_lines {
        let bbox = render_line(&mut tn_rgb, tn_w, tn_h, &font, 22.0, x, y, line, [24, 24, 24]);
        tn_gt.push(bbox);
    }
    run_case(&mut det, "Case 4: Tall Narrow 220x2400 (22px JP)", &tn_rgb, tn_w, tn_h, &tn_gt);

    // Case 5: 1366 x 768 odd-sized laptop screen with 4 lines of 22px text
    let odd_w = 1366usize;
    let odd_h = 768usize;
    let mut odd_rgb = vec![248u8; odd_w * odd_h * 3];
    let odd_lines = [
        ("ノートパソコンの標準解像度千三百六十六掛ける七百六十八の検証", 80.0, 140.0),
        ("十六の倍数ではない幅でもパディング誤差なく正確に検出されます。", 80.0, 300.0),
        ("タイル境界を跨ぐ長い文章もシームレスに一本の行として結合されます。", 80.0, 460.0),
        ("テスト完了：全四行の再現率百パーセントを確認します。", 80.0, 620.0),
    ];
    let mut odd_gt = Vec::new();
    for &(line, x, y) in &odd_lines {
        let bbox = render_line(&mut odd_rgb, odd_w, odd_h, &font, 22.0, x, y, line, [24, 24, 24]);
        odd_gt.push(bbox);
    }
    run_case(&mut det, "Case 5: Odd-Sized 1366x768 (22px JP)", &odd_rgb, odd_w, odd_h, &odd_gt);
}
