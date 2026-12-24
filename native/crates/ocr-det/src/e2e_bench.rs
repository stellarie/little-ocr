use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::time::Instant;

use image::GrayImage;
use ocr_infer::StandaloneRecogniser;
use serde::Deserialize;

use crate::postprocess::{dedup_contained_boxes, unclip_box, DetectedLineRegion, ExtractOptions};
use crate::runtime::StandaloneDetector;

#[derive(Debug, Deserialize)]
pub struct BenchItem {
    pub image_path: String,
    pub text: String,
    pub category: String,
    #[serde(default)]
    pub subtype: String,
    #[serde(default)]
    pub orientation: String,
    #[serde(default)]
    pub char_boxes: Vec<[f32; 4]>,
}

#[derive(Debug, Default, Clone)]
pub struct BucketStats {
    pub items: usize,
    pub exact_lines: usize,
    pub gt_chars: usize,
    pub edit_dist: usize,
    pub det_hits: usize,
    pub iou_sum: f64,
}

impl BucketStats {
    pub fn char_acc(&self) -> f64 {
        if self.gt_chars == 0 {
            0.0
        } else {
            let err = self.edit_dist.min(self.gt_chars) as f64 / self.gt_chars as f64;
            (1.0 - err) * 100.0
        }
    }

    pub fn line_exact(&self) -> f64 {
        if self.items == 0 {
            0.0
        } else {
            self.exact_lines as f64 * 100.0 / self.items as f64
        }
    }

    pub fn det_recall(&self) -> f64 {
        if self.items == 0 {
            0.0
        } else {
            self.det_hits as f64 * 100.0 / self.items as f64
        }
    }

    pub fn mean_iou(&self) -> f64 {
        if self.items == 0 {
            0.0
        } else {
            self.iou_sum / self.items as f64
        }
    }
}

#[derive(Debug, Default, Clone)]
pub struct E2eBenchReport {
    pub overall: BucketStats,
    pub per_category: BTreeMap<String, BucketStats>,
    pub per_subtype: BTreeMap<String, BucketStats>,
    pub elapsed_secs: f64,
}

impl E2eBenchReport {
    pub fn print_summary(&self, label: &str) {
        println!(
            "=== E2E Benchmark [{label}] ({} imgs, {:.2}s) ===",
            self.overall.items, self.elapsed_secs
        );
        println!(
            "OVERALL: CharAcc={:.2}% | LineExact={:.2}% ({}/{}) | DetRecall={:.2}% | MeanIoU={:.3}",
            self.overall.char_acc(),
            self.overall.line_exact(),
            self.overall.exact_lines,
            self.overall.items,
            self.overall.det_recall(),
            self.overall.mean_iou(),
        );
        println!("Per-category:");
        for (cat, st) in &self.per_category {
            println!(
                "  {:<20} n={:<4} CharAcc={:6.2}% | LineExact={:6.2}% | DetRec={:6.2}% | IoU={:.3}",
                cat,
                st.items,
                st.char_acc(),
                st.line_exact(),
                st.det_recall(),
                st.mean_iou()
            );
        }
        println!("Key subtypes:");
        for (sub, st) in &self.per_subtype {
            if sub.contains("tilted") || sub.contains("vertical") || sub.contains("vn") {
                println!(
                    "  {:<32} n={:<4} CharAcc={:6.2}% | LineExact={:6.2}% | DetRec={:6.2}%",
                    sub,
                    st.items,
                    st.char_acc(),
                    st.line_exact(),
                    st.det_recall(),
                );
            }
        }
    }
}

pub fn levenshtein_chars(a: &str, b: &str) -> usize {
    let av: Vec<char> = a.chars().collect();
    let bv: Vec<char> = b.chars().collect();
    let m = av.len();
    let n = bv.len();
    if m == 0 {
        return n;
    }
    if n == 0 {
        return m;
    }
    let mut prev: Vec<usize> = (0..=n).collect();
    let mut curr = vec![0usize; n + 1];
    for i in 1..=m {
        curr[0] = i;
        for j in 1..=n {
            let cost = if av[i - 1] == bv[j - 1] { 0 } else { 1 };
            curr[j] = (prev[j] + 1).min(curr[j - 1] + 1).min(prev[j - 1] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[n]
}

fn border_median_u8(img: &GrayImage) -> u8 {
    let w = img.width();
    let h = img.height();
    if w == 0 || h == 0 {
        return 255;
    }
    let mut vals = Vec::with_capacity((2 * (w + h)) as usize);
    for x in 0..w {
        vals.push(img.get_pixel(x, 0)[0]);
        vals.push(img.get_pixel(x, h - 1)[0]);
    }
    for y in 1..h.saturating_sub(1) {
        vals.push(img.get_pixel(0, y)[0]);
        vals.push(img.get_pixel(w - 1, y)[0]);
    }
    if vals.is_empty() {
        return 255;
    }
    vals.sort_unstable();
    vals[vals.len() / 2]
}

fn rotate_gray_bilinear(src: &GrayImage, angle_deg: f32, fill: u8) -> GrayImage {
    let w = src.width() as usize;
    let h = src.height() as usize;
    if w == 0 || h == 0 || angle_deg.abs() < 0.5 {
        return src.clone();
    }
    let rad = -angle_deg.to_radians();
    let cos_a = rad.cos();
    let sin_a = rad.sin();
    let cx = (w as f32 - 1.0) * 0.5;
    let cy = (h as f32 - 1.0) * 0.5;

    let mut out = GrayImage::from_pixel(w as u32, h as u32, image::Luma([fill]));
    let raw = src.as_raw();
    for y in 0..h {
        let dy = y as f32 - cy;
        for x in 0..w {
            let dx = x as f32 - cx;
            let sx = dx * cos_a - dy * sin_a + cx;
            let sy = dx * sin_a + dy * cos_a + cy;
            if sx < 0.0 || sy < 0.0 || sx > (w - 1) as f32 || sy > (h - 1) as f32 {
                continue;
            }
            let x0 = sx.floor() as usize;
            let y0 = sy.floor() as usize;
            let x1 = (x0 + 1).min(w - 1);
            let y1 = (y0 + 1).min(h - 1);
            let fx = sx - x0 as f32;
            let fy = sy - y0 as f32;
            let p00 = raw[y0 * w + x0] as f32;
            let p01 = raw[y0 * w + x1] as f32;
            let p10 = raw[y1 * w + x0] as f32;
            let p11 = raw[y1 * w + x1] as f32;
            let top = p00 + fx * (p01 - p00);
            let bot = p10 + fx * (p11 - p10);
            let v = (top + fy * (bot - top)).round().clamp(0.0, 255.0) as u8;
            out.put_pixel(x as u32, y as u32, image::Luma([v]));
        }
    }
    out
}

/// Compute an adaptive Otsu threshold on a 0..=255 deviation map.
fn otsu_threshold_f32(values: &[f32]) -> f32 {
    let mut hist = [0u32; 256];
    let mut total = 0u32;
    for &v in values {
        let bin = v.round().clamp(0.0, 255.0) as usize;
        hist[bin] += 1;
        total += 1;
    }
    if total == 0 {
        return 16.0;
    }
    let total_f = total as f64;
    let mut sum_all = 0.0f64;
    for (i, &c) in hist.iter().enumerate() {
        sum_all += (i as f64) * (c as f64);
    }

    let mut sum_b = 0.0f64;
    let mut w_b = 0.0f64;
    let mut best_var = -1.0f64;
    let mut best_t = 16usize;

    for (t, &c) in hist.iter().enumerate() {
        w_b += c as f64;
        if w_b <= 0.0 {
            continue;
        }
        let w_f = total_f - w_b;
        if w_f <= 0.0 {
            break;
        }
        sum_b += (t as f64) * (c as f64);
        let m_b = sum_b / w_b;
        let m_f = (sum_all - sum_b) / w_f;
        let diff = m_b - m_f;
        let var_between = w_b * w_f * diff * diff;
        if var_between > best_var {
            best_var = var_between;
            best_t = t;
        }
    }
    best_t as f32
}

/// Segment a single deskewed line crop into 32x32 u8 character cells using adaptive ink projection.
pub fn segment_line_crop_to_cells(crop: &GrayImage, is_vertical: bool) -> Vec<[u8; 1024]> {
    let w = crop.width() as usize;
    let h = crop.height() as usize;
    if w < 4 || h < 4 {
        return Vec::new();
    }
    let bg = border_median_u8(crop) as f32;
    let raw = crop.as_raw();

    // 1. Compute ink deviation map from border background (handles both dark-on-light and light-on-dark)
    let mut ink = vec![0.0f32; w * h];
    let mut max_dev = 0.0f32;
    for i in 0..(w * h) {
        let d = (raw[i] as f32 - bg).abs();
        ink[i] = d;
        if d > max_dev {
            max_dev = d;
        }
    }
    if max_dev < 18.0 {
        return Vec::new();
    }
    let otsu_t = otsu_threshold_f32(&ink);
    let thresh = otsu_t.clamp(16.0, (max_dev * 0.65).max(16.0));

    let (major_len, minor_len) = if is_vertical { (h, w) } else { (w, h) };
    // Tighten minor-axis bounds to actual ink span so tilted/padded crops have accurate em pitch
    let mut minor_proj = vec![0.0f32; minor_len];
    for n in 0..minor_len {
        let mut s = 0.0f32;
        for m in 0..major_len {
            let v = if is_vertical {
                ink[m * w + n]
            } else {
                ink[n * w + m]
            };
            if v >= thresh {
                s += v;
            }
        }
        minor_proj[n] = s;
    }
    let max_minor = minor_proj.iter().copied().fold(0.0f32, f32::max);
    let m_cut = max_minor * 0.08;
    let m_lo = minor_proj.iter().position(|&v| v > m_cut).unwrap_or(0);
    let m_hi = minor_proj
        .iter()
        .rposition(|&v| v > m_cut)
        .map(|i| i + 1)
        .unwrap_or(minor_len)
        .max(m_lo + 1);
    let tight_minor = (m_hi - m_lo).max(4);

    // 2. Extract ink projection along the reading axis
    let mut proj = vec![0.0f32; major_len];
    for m in 0..major_len {
        let mut s = 0.0f32;
        for n in m_lo..m_hi {
            let v = if is_vertical {
                ink[m * w + n]
            } else {
                ink[n * w + m]
            };
            if v >= thresh {
                s += v;
            }
        }
        proj[m] = s;
    }

    let max_proj = proj.iter().copied().fold(0.0f32, f32::max);
    if max_proj <= 0.0 {
        return Vec::new();
    }
    let cut_thresh = max_proj * 0.05;

    // Extract raw ink runs along major axis
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut in_run = false;
    let mut start = 0usize;
    for (i, &p) in proj.iter().enumerate() {
        if p > cut_thresh {
            if !in_run {
                start = i;
                in_run = true;
            }
        } else if in_run {
            runs.push((start, i));
            in_run = false;
        }
    }
    if in_run {
        runs.push((start, major_len));
    }
    if runs.is_empty() {
        return Vec::new();
    }

    // 3. Estimate nominal character pitch `em` from the line's ink thickness
    let em = (tight_minor as f32).max(6.0);

    // 4. Merge adjacent narrow radical fragments (e.g. left/right radicals like 氵+毎 or 亻+尔)
    //    so split kanji stay together before splitting wide touching blobs.
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(runs.len());
    for (r0, r1) in runs {
        if let Some(last) = merged.last_mut() {
            let last_w = (last.1 - last.0) as f32;
            let cur_w = (r1 - r0) as f32;
            let gap = r0.saturating_sub(last.1) as f32;
            let combined = (r1 - last.0) as f32;
            if (last_w < 0.65 * em || cur_w < 0.65 * em)
                && gap <= 0.30 * em
                && combined <= 1.25 * em
            {
                last.1 = r1;
                continue;
            }
        }
        merged.push((r0, r1));
    }

    // 5. Split wide touching blobs (span_w > 1.45 * em) into k = round(span_w / em) pieces
    //    at the lowest ink-projection valley near each expected em boundary.
    let mut final_runs: Vec<(usize, usize)> = Vec::with_capacity(merged.len());
    for (r0, r1) in merged {
        let span = r1 - r0;
        if (span as f32) > 1.45 * em {
            let k = ((span as f32 / em).round() as usize).max(2);
            let mut prev = r0;
            for p in 1..k {
                let ideal = r0 + (span * p) / k;
                let win = ((em * 0.32) as usize).max(2);
                let lo = ideal.saturating_sub(win).max(prev + 2);
                let hi = (ideal + win).min(r1.saturating_sub(2));
                if lo < hi {
                    let mut best_idx = ideal;
                    let mut best_val = f32::INFINITY;
                    for idx in lo..=hi {
                        if proj[idx] < best_val {
                            best_val = proj[idx];
                            best_idx = idx;
                        }
                    }
                    if best_idx > prev {
                        final_runs.push((prev, best_idx));
                        prev = best_idx;
                    }
                }
            }
            if r1 > prev {
                final_runs.push((prev, r1));
            }
        } else {
            final_runs.push((r0, r1));
        }
    }

    // 6. Frame each cell cleanly with em_side so ocr-infer sees crisp centered 32x32 glyphs.
    let em_side = ((tight_minor as f32) * (32.0 / 26.0)).round().max(8.0) as u32;
    let bg_u8 = bg.round().clamp(0.0, 255.0) as u8;
    let mut cells = Vec::with_capacity(final_runs.len());

    for (r0, r1) in final_runs {
        let span = r1 - r0;
        if span < 2 {
            continue;
        }
        let sub = if is_vertical {
            image::imageops::crop_imm(
                crop,
                m_lo as u32,
                r0 as u32,
                tight_minor as u32,
                span as u32,
            )
            .to_image()
        } else {
            image::imageops::crop_imm(
                crop,
                r0 as u32,
                m_lo as u32,
                span as u32,
                tight_minor as u32,
            )
            .to_image()
        };
        let cw = sub.width();
        let ch = sub.height();
        let canvas_side = em_side.max(cw).max(ch);
        let mut canvas = GrayImage::from_pixel(canvas_side, canvas_side, image::Luma([bg_u8]));
        let px = ((canvas_side - cw) / 2) as i64;
        let py = ((canvas_side - ch) / 2) as i64;
        image::imageops::replace(&mut canvas, &sub, px, py);
        let resized =
            image::imageops::resize(&canvas, 32, 32, image::imageops::FilterType::Lanczos3);
        let mut cell = [0u8; 1024];
        cell.copy_from_slice(resized.as_raw());
        cells.push(cell);
    }

    cells
}

fn recognize_region(
    gray: &GrayImage,
    reg: &DetectedLineRegion,
    rec: &mut StandaloneRecogniser,
) -> String {
    let img_w = gray.width() as i32;
    let img_h = gray.height() as i32;
    let (sx, sy) = if reg.is_vertical {
        (1.12, 1.04)
    } else {
        (1.04, 1.12)
    };
    let [x0, y0, x1, y1] = unclip_box(reg.bbox_xyxy, sx, sy, img_w, img_h);
    let cw = (x1 - x0).max(1) as u32;
    let ch = (y1 - y0).max(1) as u32;
    let mut crop = image::imageops::crop_imm(gray, x0 as u32, y0 as u32, cw, ch).to_image();
    if reg.deskew_deg.abs() > 1.5 {
        let fill = border_median_u8(&crop);
        crop = rotate_gray_bilinear(&crop, reg.deskew_deg, fill);
    }
    let cells = segment_line_crop_to_cells(&crop, reg.is_vertical);
    if cells.is_empty() {
        return String::new();
    }
    let preds = rec.predict_topk_batch(&cells, 3);
    let mut out = String::with_capacity(preds.len() * 3);
    for p in preds {
        if let Some(top) = p.first() {
            out.push_str(&top.ch);
        }
    }
    out
}

fn gt_union_box(char_boxes: &[[f32; 4]]) -> Option<[i32; 4]> {
    if char_boxes.is_empty() {
        return None;
    }
    let mut x0 = f32::INFINITY;
    let mut y0 = f32::INFINITY;
    let mut x1 = f32::NEG_INFINITY;
    let mut y1 = f32::NEG_INFINITY;
    for b in char_boxes {
        x0 = x0.min(b[0]);
        y0 = y0.min(b[1]);
        x1 = x1.max(b[2]);
        y1 = y1.max(b[3]);
    }
    Some([
        x0.floor() as i32,
        y0.floor() as i32,
        x1.ceil() as i32,
        y1.ceil() as i32,
    ])
}

fn boxes_union_iou(det_regions: &[DetectedLineRegion], gt: [i32; 4]) -> f64 {
    if det_regions.is_empty() {
        return 0.0;
    }
    let mut dx0 = i32::MAX;
    let mut dy0 = i32::MAX;
    let mut dx1 = i32::MIN;
    let mut dy1 = i32::MIN;
    for r in det_regions {
        dx0 = dx0.min(r.bbox_xyxy[0]);
        dy0 = dy0.min(r.bbox_xyxy[1]);
        dx1 = dx1.max(r.bbox_xyxy[2]);
        dy1 = dy1.max(r.bbox_xyxy[3]);
    }
    let ix0 = dx0.max(gt[0]);
    let iy0 = dy0.max(gt[1]);
    let ix1 = dx1.min(gt[2]);
    let iy1 = dy1.min(gt[3]);
    let inter = ((ix1 - ix0).max(0) as f64) * ((iy1 - iy0).max(0) as f64);
    let area_d = ((dx1 - dx0).max(0) as f64) * ((dy1 - dy0).max(0) as f64);
    let area_g = ((gt[2] - gt[0]).max(0) as f64) * ((gt[3] - gt[1]).max(0) as f64);
    let union = area_d + area_g - inter;
    if union <= 0.0 {
        0.0
    } else {
        inter / union
    }
}

/// Run full end-to-end (no oracle boxes) detection + recognition benchmark on `manifest_path`.
pub fn run_e2e_benchmark(
    det_path: impl AsRef<Path>,
    locr_path: impl AsRef<Path>,
    q8pack_path: impl AsRef<Path>,
    manifest_path: impl AsRef<Path>,
    limit: Option<usize>,
) -> Result<E2eBenchReport, String> {
    let mut det = StandaloneDetector::load(det_path.as_ref())
        .map_err(|e| format!("Failed to load detector: {e}"))?;
    let mut rec = StandaloneRecogniser::load(locr_path.as_ref(), &[q8pack_path.as_ref()])
        .map_err(|e| format!("Failed to load recogniser: {e}"))?;

    let raw = fs::read_to_string(manifest_path.as_ref())
        .map_err(|e| format!("Failed to read manifest: {e}"))?;
    let mut items: Vec<BenchItem> = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
    if let Some(n) = limit {
        items.truncate(n);
    }
    let base_dir = manifest_path
        .as_ref()
        .parent()
        .unwrap_or_else(|| Path::new("."));

    let opts = ExtractOptions::default();
    let t0 = Instant::now();
    let mut report = E2eBenchReport::default();

    for item in &items {
        let img_path = base_dir.join(&item.image_path);
        let dyn_img = image::open(&img_path)
            .map_err(|e| format!("Failed to open {}: {e}", img_path.display()))?;
        let rgb = dyn_img.to_rgb8();
        let gray = dyn_img.to_luma8();
        let w = rgb.width() as usize;
        let h = rgb.height() as usize;

        let raw_regions = det
            .detect_tiled(rgb.as_raw(), w, h, &opts, 1, 4)
            .map_err(|e| format!("detect_tiled failed: {e}"))?;
        let regions = dedup_contained_boxes(raw_regions, 0.8);

        let mut pred_text = String::new();
        for reg in &regions {
            pred_text.push_str(&recognize_region(&gray, reg, &mut rec));
        }

        let gt_text: String = item.text.chars().filter(|c| !c.is_whitespace()).collect();
        let pred_clean: String = pred_text.chars().filter(|c| !c.is_whitespace()).collect();
        let gt_len = gt_text.chars().count();
        let ed = levenshtein_chars(&gt_text, &pred_clean);
        let exact = gt_text == pred_clean;

        let iou = gt_union_box(&item.char_boxes)
            .map(|gt_box| boxes_union_iou(&regions, gt_box))
            .unwrap_or(if regions.is_empty() { 0.0 } else { 1.0 });
        let det_hit = iou >= 0.45;

        let update = |st: &mut BucketStats| {
            st.items += 1;
            if exact {
                st.exact_lines += 1;
            }
            st.gt_chars += gt_len;
            st.edit_dist += ed;
            if det_hit {
                st.det_hits += 1;
            }
            st.iou_sum += iou;
        };

        update(&mut report.overall);
        update(report.per_category.entry(item.category.clone()).or_default());
        let sub_key = if item.subtype.is_empty() {
            item.category.clone()
        } else {
            format!("{}/{}", item.category, item.subtype)
        };
        update(report.per_subtype.entry(sub_key).or_default());
    }

    report.elapsed_secs = t0.elapsed().as_secs_f64();
    Ok(report)
}
