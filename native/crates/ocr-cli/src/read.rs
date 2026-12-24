//! Standalone `little-ocr read` CLI subcommand: detect text lines, segment characters,
//! encode + apply optional ContextAdapter (auto-loaded by default), classify, and print.

use crate::context_adapter::ContextAdapter;
use crate::{apply_jp_heuristics, next_arg};
use image::{GrayImage, Rgb, RgbImage};
use ocr_det::e2e_bench::segment_line_crop_to_cells;
use ocr_det::{
    dedup_contained_boxes, unclip_box, DetectedLineRegion, ExtractOptions, StandaloneDetector,
};
use ocr_infer::{clamp_repeated_punct, StandaloneRecogniser};
use serde::Serialize;
use std::path::{Path, PathBuf};

#[derive(Debug, Serialize)]
struct ReadLineOut {
    text: String,
    bbox: [i32; 4],
    orientation: &'static str,
    score: f32,
}

#[derive(Debug, Serialize)]
struct ReadJsonOut {
    image: String,
    context_adapter: Option<String>,
    lines: Vec<ReadLineOut>,
}

fn read_usage() {
    eprintln!(
        "USAGE:\n\
         \tlittle-ocr read <IMAGE> --det <det_q8.ldet> --locr <model.locr> --q8pack <pack.q8pack> [OPTIONS]\n\n\
         OPTIONS:\n\
         \t--det <PATH>              Line detector .ldet file\n\
         \t--locr <PATH>             Recogniser backbone .locr file\n\
         \t--q8pack <PATH>           Recogniser .q8pack prototypes (repeatable)\n\
         \t--context-adapter <PATH>  Explicit ContextAdapter .bin (default: auto-load context_adapter.bin or context_adapter_v2.bin next to --locr)\n\
         \t--no-context-adapter      Disable ContextAdapter auto-loading\n\
         \t--overlay <OUT.PNG>       Save image copy with #e0679a boxes around detected lines\n\
         \t--json                    Emit structured JSON to stdout\n"
    );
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

fn sort_reading_order(regions: &mut [DetectedLineRegion]) {
    if regions.len() <= 1 {
        return;
    }
    let n_vert = regions.iter().filter(|r| r.is_vertical).count();
    let predominantly_vertical = n_vert * 2 > regions.len();
    if predominantly_vertical {
        regions.sort_by(|a, b| {
            b.center_xy[0]
                .total_cmp(&a.center_xy[0])
                .then_with(|| a.center_xy[1].total_cmp(&b.center_xy[1]))
                .then_with(|| a.bbox_xyxy[1].cmp(&b.bbox_xyxy[1]))
        });
        let mut start = 0;
        while start < regions.len() {
            let mut col_x0 = regions[start].bbox_xyxy[0];
            let mut col_x1 = regions[start].bbox_xyxy[2];
            let mut end = start + 1;
            while end < regions.len() {
                let rx0 = regions[end].bbox_xyxy[0];
                let rx1 = regions[end].bbox_xyxy[2];
                let overlap_x = (col_x1.min(rx1) - col_x0.max(rx0)).max(0);
                let min_w = ((col_x1 - col_x0).min(rx1 - rx0)).max(1);
                if overlap_x * 2 >= min_w {
                    col_x0 = col_x0.min(rx0);
                    col_x1 = col_x1.max(rx1);
                    end += 1;
                } else {
                    break;
                }
            }
            regions[start..end].sort_by(|a, b| {
                a.center_xy[1]
                    .total_cmp(&b.center_xy[1])
                    .then_with(|| a.bbox_xyxy[1].cmp(&b.bbox_xyxy[1]))
                    .then_with(|| b.center_xy[0].total_cmp(&a.center_xy[0]))
            });
            start = end;
        }
    } else {
        regions.sort_by(|a, b| {
            a.center_xy[1]
                .total_cmp(&b.center_xy[1])
                .then_with(|| a.bbox_xyxy[0].cmp(&b.bbox_xyxy[0]))
                .then_with(|| a.bbox_xyxy[1].cmp(&b.bbox_xyxy[1]))
        });
        let mut start = 0;
        while start < regions.len() {
            let mut row_y0 = regions[start].bbox_xyxy[1];
            let mut row_y1 = regions[start].bbox_xyxy[3];
            let mut end = start + 1;
            while end < regions.len() {
                let ry0 = regions[end].bbox_xyxy[1];
                let ry1 = regions[end].bbox_xyxy[3];
                let overlap_y = (row_y1.min(ry1) - row_y0.max(ry0)).max(0);
                let min_h = ((row_y1 - row_y0).min(ry1 - ry0)).max(1);
                if overlap_y * 2 >= min_h {
                    row_y0 = row_y0.min(ry0);
                    row_y1 = row_y1.max(ry1);
                    end += 1;
                } else {
                    break;
                }
            }
            regions[start..end].sort_by(|a, b| {
                a.bbox_xyxy[0]
                    .cmp(&b.bbox_xyxy[0])
                    .then_with(|| a.center_xy[1].total_cmp(&b.center_xy[1]))
                    .then_with(|| a.bbox_xyxy[1].cmp(&b.bbox_xyxy[1]))
            });
            start = end;
        }
    }
}

fn draw_rect_thick(img: &mut RgbImage, bbox: [i32; 4], color: Rgb<u8>, thickness: i32) {
    let w = img.width() as i32;
    let h = img.height() as i32;
    let x0 = bbox[0].clamp(0, w - 1);
    let y0 = bbox[1].clamp(0, h - 1);
    let x1 = bbox[2].clamp(0, w - 1);
    let y1 = bbox[3].clamp(0, h - 1);
    for t in 0..thickness {
        let yt = (y0 + t).clamp(0, h - 1);
        let yb = (y1 - t).clamp(0, h - 1);
        for x in x0..=x1 {
            img.put_pixel(x as u32, yt as u32, color);
            img.put_pixel(x as u32, yb as u32, color);
        }
        let xl = (x0 + t).clamp(0, w - 1);
        let xr = (x1 - t).clamp(0, w - 1);
        for y in y0..=y1 {
            img.put_pixel(xl as u32, y as u32, color);
            img.put_pixel(xr as u32, y as u32, color);
        }
    }
}

fn resolve_context_adapter_path(
    explicit: Option<&Path>,
    no_adapter: bool,
    locr_path: &Path,
) -> Option<PathBuf> {
    if no_adapter {
        return None;
    }
    if let Some(p) = explicit {
        return Some(p.to_path_buf());
    }
    let dir = locr_path.parent().unwrap_or_else(|| Path::new("."));
    for name in ["context_adapter.bin", "context_adapter_v2.bin"] {
        let candidate = dir.join(name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

pub fn cmd_read(args: &[String]) -> Result<(), String> {
    let mut image_path: Option<PathBuf> = None;
    let mut det_path: Option<PathBuf> = None;
    let mut locr_path: Option<PathBuf> = None;
    let mut q8pack_paths: Vec<PathBuf> = Vec::new();
    let mut context_adapter_path: Option<PathBuf> = None;
    let mut no_context_adapter = false;
    let mut overlay_path: Option<PathBuf> = None;
    let mut json_out = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                read_usage();
                return Ok(());
            }
            "--det" => det_path = Some(PathBuf::from(next_arg(args, &mut i, "--det")?)),
            "--locr" => locr_path = Some(PathBuf::from(next_arg(args, &mut i, "--locr")?)),
            "--q8pack" => q8pack_paths.push(PathBuf::from(next_arg(args, &mut i, "--q8pack")?)),
            "--context-adapter" => {
                context_adapter_path =
                    Some(PathBuf::from(next_arg(args, &mut i, "--context-adapter")?))
            }
            "--no-context-adapter" => no_context_adapter = true,
            "--overlay" => {
                overlay_path = Some(PathBuf::from(next_arg(args, &mut i, "--overlay")?))
            }
            "--json" => json_out = true,
            flag if flag.starts_with('-') => return Err(format!("Unknown read flag: {flag}")),
            positional => {
                if image_path.is_none() {
                    image_path = Some(PathBuf::from(positional));
                } else {
                    return Err(format!("Unexpected extra positional argument: {positional}"));
                }
            }
        }
        i += 1;
    }

    let image_path = image_path.ok_or("Missing <IMAGE> path")?;
    let det_path = det_path.ok_or("Missing --det <det_q8.ldet>")?;
    let locr_path = locr_path.ok_or("Missing --locr <model.locr>")?;
    if q8pack_paths.is_empty() {
        return Err("Missing --q8pack <pack.q8pack>".into());
    }

    let rgb = image::open(&image_path)
        .map_err(|e| format!("Failed to open {}: {e}", image_path.display()))?
        .into_rgb8();
    let w = rgb.width() as usize;
    let h = rgb.height() as usize;

    let opts = ExtractOptions::default();
    let raw_regions = {
        let mut det = StandaloneDetector::load(&det_path)
            .map_err(|e| format!("Failed to load detector {}: {e}", det_path.display()))?;
        det.detect_tiled(rgb.as_raw(), w, h, &opts, 1, 4)
            .map_err(|e| format!("detect_tiled failed: {e}"))?
    };
    let mut regions = dedup_contained_boxes(raw_regions, 0.8);
    sort_reading_order(&mut regions);

    // Convert RGB -> Gray once, then free RGB immediately unless --overlay needs it.
    let gray = {
        let raw = rgb.as_raw();
        let mut luma = Vec::with_capacity(w * h);
        for px in raw.chunks_exact(3) {
            let y = ((px[0] as u32 * 77 + px[1] as u32 * 150 + px[2] as u32 * 29) >> 8) as u8;
            luma.push(y);
        }
        GrayImage::from_raw(w as u32, h as u32, luma)
            .ok_or_else(|| "Failed to build grayscale image".to_string())?
    };
    let mut overlay_rgb = if overlay_path.is_some() {
        Some(rgb)
    } else {
        drop(rgb);
        None
    };

    let resolved_adapter =
        resolve_context_adapter_path(context_adapter_path.as_deref(), no_context_adapter, &locr_path);
    let adapter = match &resolved_adapter {
        Some(p) => {
            let loaded = ContextAdapter::load(p)?;
            eprintln!("[little-ocr] loaded context adapter: {}", p.display());
            Some(loaded)
        }
        None => None,
    };

    let pack_refs: Vec<&Path> = q8pack_paths.iter().map(|p| p.as_path()).collect();
    let mut rec = StandaloneRecogniser::load(&locr_path, &pack_refs)
        .map_err(|e| format!("Failed to load recogniser {}: {e}", locr_path.display()))?;

    let img_w = gray.width() as i32;
    let img_h = gray.height() as i32;
    let mut lines_out: Vec<ReadLineOut> = Vec::with_capacity(regions.len());

    for reg in &regions {
        if reg.score < 0.65 {
            continue;
        }
        let (sx, sy) = if reg.is_vertical {
            (1.12, 1.04)
        } else {
            (1.04, 1.12)
        };
        let [x0, y0, x1, y1] = unclip_box(reg.bbox_xyxy, sx, sy, img_w, img_h);
        let cw = (x1 - x0).max(1) as u32;
        let ch = (y1 - y0).max(1) as u32;
        let mut crop = image::imageops::crop_imm(&gray, x0 as u32, y0 as u32, cw, ch).to_image();
        if reg.deskew_deg.abs() > 1.5 {
            let fill = border_median_u8(&crop);
            crop = rotate_gray_bilinear(&crop, reg.deskew_deg, fill);
        }

        let cells = segment_line_crop_to_cells(&crop, reg.is_vertical);
        if cells.is_empty() {
            continue;
        }

        let embs = rec.encode_batch(&cells);
        let mut batch_preds: Vec<Vec<ocr_infer::Prediction>> = if let Some(ref ca) = adapter {
            let len = embs.len();
            if len > 0 && embs[0].len() == ca.d {
                let mut flat = Vec::with_capacity(len * ca.d);
                for e in &embs {
                    flat.extend_from_slice(e);
                }
                let adapted = ca.forward(&flat, len);
                (0..len)
                    .map(|idx| rec.predict_topk_from_embedding(&adapted[idx * ca.d..(idx + 1) * ca.d], 5))
                    .collect()
            } else {
                embs.iter()
                    .map(|e| rec.predict_topk_from_embedding(e, 5))
                    .collect()
            }
        } else {
            embs.iter()
                .map(|e| rec.predict_topk_from_embedding(e, 5))
                .collect()
        };

        apply_jp_heuristics(&mut batch_preds);

        let mut raw_text = String::with_capacity(batch_preds.len() * 3);
        let mut sum_cos = 0.0f32;
        let mut n_top = 0usize;
        for preds in &batch_preds {
            if let Some(top) = preds.first() {
                raw_text.push_str(&top.ch);
                sum_cos += top.score;
                n_top += 1;
            }
        }
        let text = clamp_repeated_punct(&raw_text);
        let n_chars = text.chars().count();
        let mean_cos = if n_top > 0 {
            sum_cos / n_top as f32
        } else {
            0.0
        };
        if !text.is_empty() && !(n_chars <= 3 && mean_cos < 0.52) {
            lines_out.push(ReadLineOut {
                text,
                bbox: reg.bbox_xyxy,
                orientation: if reg.is_vertical {
                    "vertical"
                } else {
                    "horizontal"
                },
                score: reg.score,
            });
        }
    }

    if let (Some(ref out_path), Some(ref mut rgb)) = (&overlay_path, &mut overlay_rgb) {
        let pink = Rgb([0xe0, 0x67, 0x9a]);
        for line in &lines_out {
            draw_rect_thick(rgb, line.bbox, pink, 2);
        }
        rgb.save(out_path)
            .map_err(|e| format!("Failed to save overlay {}: {e}", out_path.display()))?;
    }

    if json_out {
        let payload = ReadJsonOut {
            image: image_path.display().to_string(),
            context_adapter: resolved_adapter.map(|p| p.display().to_string()),
            lines: lines_out,
        };
        let s = serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?;
        println!("{s}");
    } else {
        for line in &lines_out {
            println!("{}", line.text);
        }
    }

    Ok(())
}
