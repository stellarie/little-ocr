use crate::mixed_bench_corpus::{
    AOZORA_CLASSICAL, AOZORA_LITERARY, HARD_MIXED_ASCII, HARD_RARE_CJK, HARD_TRAD_SIMP_ZH,
    KANKEN_1, KANKEN_10_5, KANKEN_4_2, KANKEN_JUN1, VN_DIALOGUE, VN_TRICKY, WIKI_JA_ENCYCLOPEDIA,
    WIKI_JA_SCITECH, WIKI_ZH_SC, WIKI_ZH_TC,
};
use crate::BenchItem;
use ab_glyph::{point, Font, FontVec, PxScale, ScaleFont};
use image::codecs::jpeg::JpegEncoder;
use image::imageops::FilterType;
use image::{ExtendedColorType, ImageFormat, Rgb, RgbImage};
use ocr_formats::Q8PackFile;
use ocr_render::image_ops::gaussian_blur;
use ocr_render::map_vertical_punct;
use rand::rngs::SmallRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

struct NamedFont {
    name: String,
    name_lower: String,
    font: Arc<FontVec>,
}

struct FontCatalog {
    fonts: Vec<NamedFont>,
}

impl FontCatalog {
    fn load(fonts_dir: &Path) -> Result<Self, String> {
        let mut paths: Vec<(String, PathBuf)> = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();

        let curated_data = [
            "BIZUDMincho-Bold.ttf",
            "BIZUDMincho-Regular.ttf",
            "HinaMincho-Regular.ttf",
            "KaiseiDecol-Regular.ttf",
            "KaiseiTokumin-Bold.ttf",
            "KaiseiTokumin-Regular.ttf",
            "KleeOne-Regular.ttf",
            "KleeOne-SemiBold.ttf",
            "LXGWWenKaiTC-Regular.ttf",
            "NotoSansJP-Regular.ttf",
            "NotoSansSC-Regular.ttf",
            "NotoSansTC-Regular.ttf",
            "NotoSerifJP-Regular.ttf",
            "NotoSerifSC-Regular.ttf",
            "NotoSerifTC-Regular.ttf",
            "ShipporiMincho-Bold.ttf",
            "ShipporiMincho-Regular.ttf",
            "Yomogi-Regular.ttf",
            "YujiBoku-Regular.ttf",
            "YujiMai-Regular.ttf",
            "YujiSyuku-Regular.ttf",
            "ZenKurenaido-Regular.ttf",
            "ZenMaruGothic-Regular.ttf",
        ];
        for name in curated_data {
            let p = fonts_dir.join(name);
            if p.is_file() {
                let key = name.to_ascii_lowercase();
                if seen.insert(key) {
                    paths.push((name.to_string(), p));
                }
            }
        }

        let win_fonts = Path::new(r"C:\Windows\Fonts");
        if win_fonts.is_dir() {
            let curated_win = [
                "YuGothR.ttc",
                "YuGothM.ttc",
                "YuGothB.ttc",
                "YuGothL.ttc",
                "msgothic.ttc",
                "msyh.ttc",
                "msyhbd.ttc",
                "msjh.ttc",
                "msjhbd.ttc",
                "simsun.ttc",
                "mingliub.ttc",
            ];
            for name in curated_win {
                let p = win_fonts.join(name);
                if p.is_file() {
                    let key = name.to_ascii_lowercase();
                    if seen.insert(key) {
                        paths.push((name.to_string(), p));
                    }
                }
            }
        }

        let mut fonts = Vec::with_capacity(paths.len());
        for (name, path) in paths {
            let Ok(bytes) = fs::read(&path) else {
                continue;
            };
            let is_ttc = path
                .extension()
                .and_then(|s| s.to_str())
                .map(|ext| ext.eq_ignore_ascii_case("ttc"))
                .unwrap_or(false);
            let parsed = if is_ttc {
                FontVec::try_from_vec_and_index(bytes, 0)
            } else {
                FontVec::try_from_vec(bytes)
            };
            if let Ok(font) = parsed {
                fonts.push(NamedFont {
                    name_lower: name.to_ascii_lowercase(),
                    name,
                    font: Arc::new(font),
                });
            }
        }

        if fonts.is_empty() {
            return Err(format!(
                "No usable CJK fonts found in {} (or C:\\Windows\\Fonts)",
                fonts_dir.display()
            ));
        }
        Ok(Self { fonts })
    }

    fn supports_text(font: &FontVec, text: &str) -> bool {
        text.chars().all(|ch| font.glyph_id(ch).0 != 0)
    }

    fn pick<'a>(
        &'a self,
        preferred: &[&str],
        text: &str,
        rng: &mut SmallRng,
    ) -> Result<&'a NamedFont, String> {
        let mut pref_indices: Vec<usize> = self
            .fonts
            .iter()
            .enumerate()
            .filter(|(_, nf)| preferred.iter().any(|p| nf.name_lower == *p))
            .map(|(i, _)| i)
            .collect();
        pref_indices.shuffle(rng);
        for idx in pref_indices {
            if Self::supports_text(&self.fonts[idx].font, text) {
                return Ok(&self.fonts[idx]);
            }
        }

        let mut all_indices: Vec<usize> = (0..self.fonts.len()).collect();
        all_indices.shuffle(rng);
        for idx in all_indices {
            if Self::supports_text(&self.fonts[idx].font, text) {
                return Ok(&self.fonts[idx]);
            }
        }
        Err(format!("No loaded font supports all glyphs in: {text}"))
    }
}

fn load_real_backgrounds(dir: &Path, max_bgs: usize, seed: u64) -> Vec<RgbImage> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut paths: Vec<PathBuf> = entries
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .and_then(|s| s.to_str())
                    .map(|ext| matches!(ext.to_ascii_lowercase().as_str(), "jpg" | "jpeg" | "png"))
                    .unwrap_or(false)
        })
        .collect();
    paths.sort();
    let mut rng = SmallRng::seed_from_u64(seed ^ 0xB9B9_5EED);
    paths.shuffle(&mut rng);
    paths.truncate(max_bgs);

    paths
        .par_iter()
        .filter_map(|p| {
            let img = image::open(p).ok()?.to_rgb8();
            if img.width() < 64 || img.height() < 64 {
                return None;
            }
            if img.width() > 640 {
                let new_h = ((img.height() as f32) * (640.0 / img.width() as f32))
                    .round()
                    .max(64.0) as u32;
                Some(image::imageops::resize(&img, 640, new_h, FilterType::Triangle))
            } else {
                Some(img)
            }
        })
        .collect()
}

fn filter_in_vocab<'a>(
    name: &str,
    pool: &'a [&'a str],
    vocab: &HashSet<char>,
) -> Vec<&'a str> {
    let mut kept = Vec::with_capacity(pool.len());
    let mut dropped = 0usize;
    let mut oov_chars: HashSet<char> = HashSet::new();
    for &line in pool {
        let mut ok = true;
        for ch in line.chars() {
            if ch.is_whitespace() || !vocab.contains(&ch) {
                ok = false;
                oov_chars.insert(ch);
            }
        }
        if ok && !line.is_empty() {
            kept.push(line);
        } else {
            dropped += 1;
        }
    }
    if dropped > 0 {
        let mut list: Vec<char> = oov_chars.into_iter().collect();
        list.sort();
        eprintln!(
            "  [vocab-filter] {name}: kept {}/{} (dropped {dropped}; OOV/ws: {:?})",
            kept.len(),
            pool.len(),
            list
        );
    }
    kept
}

#[inline]
fn blend_pixel(img: &mut RgbImage, x: i32, y: i32, color: [u8; 3], alpha: f32) {
    if alpha <= 0.001 {
        return;
    }
    if x < 0 || y < 0 || x >= img.width() as i32 || y >= img.height() as i32 {
        return;
    }
    let px = img.get_pixel_mut(x as u32, y as u32);
    let a = alpha.clamp(0.0, 1.0);
    let inv = 1.0 - a;
    px[0] = (px[0] as f32 * inv + color[0] as f32 * a).round().clamp(0.0, 255.0) as u8;
    px[1] = (px[1] as f32 * inv + color[1] as f32 * a).round().clamp(0.0, 255.0) as u8;
    px[2] = (px[2] as f32 * inv + color[2] as f32 * a).round().clamp(0.0, 255.0) as u8;
}

fn fill_gradient(img: &mut RgbImage, c1: [u8; 3], c2: [u8; 3], vertical: bool) {
    let w = img.width();
    let h = img.height();
    for y in 0..h {
        let ty = if h > 1 { y as f32 / (h - 1) as f32 } else { 0.0 };
        for x in 0..w {
            let t = if vertical {
                ty
            } else if w > 1 {
                x as f32 / (w - 1) as f32
            } else {
                0.0
            };
            let r = (c1[0] as f32 + (c2[0] as f32 - c1[0] as f32) * t).round() as u8;
            let g = (c1[1] as f32 + (c2[1] as f32 - c1[1] as f32) * t).round() as u8;
            let b = (c1[2] as f32 + (c2[2] as f32 - c1[2] as f32) * t).round() as u8;
            img.put_pixel(x, y, Rgb([r, g, b]));
        }
    }
}

fn make_bg_canvas(
    w: u32,
    h: u32,
    bgs: &[RgbImage],
    rng: &mut SmallRng,
    fallback_c1: [u8; 3],
    fallback_c2: [u8; 3],
) -> RgbImage {
    if bgs.is_empty() {
        let mut img = RgbImage::new(w, h);
        fill_gradient(&mut img, fallback_c1, fallback_c2, rng.gen_bool(0.5));
        return img;
    }
    let bg = &bgs[rng.gen_range(0..bgs.len())];
    let bw = bg.width();
    let bh = bg.height();
    if bw <= w || bh <= h {
        let scale = (w as f32 / bw as f32).max(h as f32 / bh as f32) * 1.15;
        let nw = (bw as f32 * scale).ceil().max(w as f32) as u32;
        let nh = (bh as f32 * scale).ceil().max(h as f32) as u32;
        let resized = image::imageops::resize(bg, nw, nh, FilterType::Triangle);
        let ox = if nw > w { rng.gen_range(0..=(nw - w)) } else { 0 };
        let oy = if nh > h { rng.gen_range(0..=(nh - h)) } else { 0 };
        image::imageops::crop_imm(&resized, ox, oy, w, h).to_image()
    } else {
        // Random aspect-compatible crop window, resized to (w, h) for varied framing.
        let max_scale = ((bw as f32) / (w as f32)).min((bh as f32) / (h as f32));
        let pick_scale = rng.gen_range(1.0_f32..=max_scale.min(1.8));
        let cw = ((w as f32 * pick_scale).round() as u32).min(bw);
        let ch = ((h as f32 * pick_scale).round() as u32).min(bh);
        let ox = rng.gen_range(0..=(bw - cw));
        let oy = rng.gen_range(0..=(bh - ch));
        let crop = image::imageops::crop_imm(bg, ox, oy, cw, ch).to_image();
        if cw == w && ch == h {
            crop
        } else {
            image::imageops::resize(&crop, w, h, FilterType::Triangle)
        }
    }
}

fn draw_rect_outline(img: &mut RgbImage, x0: i32, y0: i32, x1: i32, y1: i32, color: [u8; 3], width: i32) {
    for t in 0..width {
        let lx0 = x0 + t;
        let ly0 = y0 + t;
        let lx1 = x1 - t;
        let ly1 = y1 - t;
        for x in lx0..=lx1 {
            blend_pixel(img, x, ly0, color, 1.0);
            blend_pixel(img, x, ly1, color, 1.0);
        }
        for y in ly0..=ly1 {
            blend_pixel(img, lx0, y, color, 1.0);
            blend_pixel(img, lx1, y, color, 1.0);
        }
    }
}

fn draw_rounded_panel(
    img: &mut RgbImage,
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
    radius: f32,
    fill_rgba: [u8; 4],
    border_rgb: [u8; 3],
    border_alpha: f32,
    border_w: f32,
) {
    let fa = fill_rgba[3] as f32 / 255.0;
    let fcol = [fill_rgba[0], fill_rgba[1], fill_rgba[2]];
    let w = img.width() as i32;
    let h = img.height() as i32;
    let min_x = x0.max(0);
    let min_y = y0.max(0);
    let max_x = x1.min(w - 1);
    let max_y = y1.min(h - 1);
    let r = radius.max(1.0);

    for y in min_y..=max_y {
        let dy = if (y as f32) < (y0 as f32 + r) {
            (y0 as f32 + r) - y as f32
        } else if (y as f32) > (y1 as f32 - r) {
            y as f32 - (y1 as f32 - r)
        } else {
            0.0
        };
        for x in min_x..=max_x {
            let dx = if (x as f32) < (x0 as f32 + r) {
                (x0 as f32 + r) - x as f32
            } else if (x as f32) > (x1 as f32 - r) {
                x as f32 - (x1 as f32 - r)
            } else {
                0.0
            };
            let dist = if dx > 0.0 && dy > 0.0 {
                (dx * dx + dy * dy).sqrt() - r
            } else {
                let d_left = x as f32 - x0 as f32;
                let d_right = x1 as f32 - x as f32;
                let d_top = y as f32 - y0 as f32;
                let d_bot = y1 as f32 - y as f32;
                -d_left.min(d_right).min(d_top).min(d_bot)
            };
            if dist <= 0.0 {
                if dist >= -border_w {
                    blend_pixel(img, x, y, border_rgb, border_alpha);
                } else {
                    blend_pixel(img, x, y, fcol, fa);
                }
            }
        }
    }
}

fn px_scale_for_em(font: &FontVec, font_size: f32) -> PxScale {
    let units_per_em = font.units_per_em().unwrap_or(1000.0);
    PxScale::from(font_size * font.height_unscaled() / units_per_em)
}

fn measure_horiz(font: &FontVec, text: &str, font_size: f32, tracking: f32) -> (f32, f32, f32) {
    let scale = px_scale_for_em(font, font_size);
    let scaled = font.as_scaled(scale);
    let ascent = scaled.ascent().max(font_size * 0.7);
    let descent = (-scaled.descent()).max(font_size * 0.15);
    let mut x = 0.0f32;
    for ch in text.chars() {
        let gid = font.glyph_id(ch);
        let adv = scaled.h_advance(gid);
        x += if adv > 0.0 { adv } else { font_size } + tracking;
    }
    let total_w = (x - tracking).max(font_size);
    (total_w, ascent + descent, ascent)
}

#[allow(clippy::too_many_arguments)]
fn draw_horiz_text(
    img: &mut RgbImage,
    font: &FontVec,
    text: &str,
    origin_x: f32,
    baseline_y: f32,
    font_size: f32,
    tracking: f32,
    fill: [u8; 3],
    stroke_w: i32,
    stroke_fill: [u8; 3],
    shadow_off: Option<(i32, i32)>,
    shadow_fill: [u8; 3],
) -> Vec<[f32; 4]> {
    let scale = px_scale_for_em(font, font_size);
    let scaled = font.as_scaled(scale);
    let w_img = img.width() as i32;
    let h_img = img.height() as i32;
    let mut x = origin_x;
    let mut boxes = Vec::with_capacity(text.chars().count());

    for ch in text.chars() {
        let gid = font.glyph_id(ch);
        let adv = {
            let a = scaled.h_advance(gid);
            if a > 0.0 { a } else { font_size }
        };
        let glyph = gid.with_scale_and_position(scale, point(x, baseline_y));
        if let Some(outlined) = font.outline_glyph(glyph) {
            let bb = outlined.px_bounds();
            let bx0 = bb.min.x.floor() as i32;
            let by0 = bb.min.y.floor() as i32;

            if let Some((sdx, sdy)) = shadow_off {
                outlined.draw(|gx, gy, cov| {
                    blend_pixel(img, bx0 + gx as i32 + sdx, by0 + gy as i32 + sdy, shadow_fill, cov * 0.72);
                });
            }
            if stroke_w > 0 {
                outlined.draw(|gx, gy, cov| {
                    if cov < 0.08 {
                        return;
                    }
                    let px = bx0 + gx as i32;
                    let py = by0 + gy as i32;
                    for dy in -stroke_w..=stroke_w {
                        for dx in -stroke_w..=stroke_w {
                            if dx * dx + dy * dy <= stroke_w * stroke_w + 1 {
                                blend_pixel(img, px + dx, py + dy, stroke_fill, cov * 0.92);
                            }
                        }
                    }
                });
            }
            outlined.draw(|gx, gy, cov| {
                blend_pixel(img, bx0 + gx as i32, by0 + gy as i32, fill, cov);
            });

            // Use the font's horizontal advance span so sidebearings on punctuation
            // (「, 」, 『, 』, 。, 、, （, ）, ！） match em-box framing used by
            // `ocr-render` and `vn_benchmark_v2` (Pillow `font.getbbox`).
            let x0 = x.floor().clamp(0.0, (w_img - 1) as f32);
            let x1 = (x + adv).ceil().clamp(x0 + 1.0, w_img as f32);
            let y0 = (by0 - stroke_w).clamp(0, h_img - 1) as f32;
            let y1 = (bb.max.y.ceil() as i32 + stroke_w).clamp(y0 as i32 + 1, h_img) as f32;
            boxes.push([x0, y0, x1, y1]);
        } else {
            let x0 = x.floor().clamp(0.0, (w_img - 1) as f32);
            let y0 = (baseline_y - font_size * 0.8).floor().clamp(0.0, (h_img - 1) as f32);
            let x1 = (x + adv).ceil().clamp(x0 + 1.0, w_img as f32);
            let y1 = (baseline_y + font_size * 0.2).ceil().clamp(y0 + 1.0, h_img as f32);
            boxes.push([x0, y0, x1, y1]);
        }
        x += adv + tracking;
    }

    boxes
}

fn draw_vertical_tategaki(
    font: &FontVec,
    text: &str,
    font_size: f32,
    paper_bg: [u8; 3],
    ink: [u8; 3],
    rule_col: [u8; 3],
) -> (RgbImage, Vec<[f32; 4]>) {
    let chars: Vec<char> = text.chars().collect();
    let cell_w = (font_size * 1.32).round() as u32;
    let cell_h = (font_size * 1.18).round() as u32;
    let pad_x = 28u32;
    let pad_y = 26u32;
    let w = cell_w + pad_x * 2;
    let h = cell_h * chars.len() as u32 + pad_y * 2;
    let mut img = RgbImage::from_pixel(w, h, Rgb(paper_bg));

    let rule_x = (w - 14) as i32;
    for y in 16..(h as i32 - 16) {
        blend_pixel(&mut img, rule_x, y, rule_col, 0.85);
    }

    let scale = px_scale_for_em(font, font_size);
    let cx = w as f32 * 0.5;
    let mut y = pad_y as f32;
    let mut boxes = Vec::with_capacity(chars.len());
    let wi = w as i32;
    let hi = h as i32;

    for &ch in &chars {
        let mut draw_ch = map_vertical_punct(ch);
        if draw_ch != ch && font.glyph_id(draw_ch).0 == 0 {
            draw_ch = ch;
        }
        let gid = font.glyph_id(draw_ch);
        let probe = gid.with_scale_and_position(scale, point(0.0, 0.0));
        if let Some(p_out) = font.outline_glyph(probe) {
            let pbb = p_out.px_bounds();
            let gw = pbb.max.x - pbb.min.x;
            let gh = pbb.max.y - pbb.min.y;
            let (target_x, target_y) = if ch == '。' || ch == '、' {
                (cx + cell_w as f32 * 0.16 - pbb.min.x, y + cell_h as f32 * 0.14 - pbb.min.y)
            } else {
                (cx - gw * 0.5 - pbb.min.x, y + (cell_h as f32 - gh) * 0.5 - pbb.min.y)
            };
            let glyph = gid.with_scale_and_position(scale, point(target_x, target_y));
            if let Some(outlined) = font.outline_glyph(glyph) {
                let bb = outlined.px_bounds();
                let bx0 = bb.min.x.floor() as i32;
                let by0 = bb.min.y.floor() as i32;
                outlined.draw(|gx, gy, cov| {
                    blend_pixel(&mut img, bx0 + gx as i32, by0 + gy as i32, ink, cov);
                });
                // Preserve vertical cell span for punctuation sidebearings (。, 、, ﹁, ﹂).
                let x0 = bx0.clamp(0, wi - 1) as f32;
                let x1 = (bb.max.x.ceil() as i32).clamp(x0 as i32 + 1, wi) as f32;
                let y0 = y.floor().clamp(0.0, (hi - 1) as f32);
                let y1 = (y + cell_h as f32).ceil().clamp(y0 + 1.0, hi as f32);
                boxes.push([x0, y0, x1, y1]);
            } else {
                boxes.push([cx - font_size * 0.4, y, cx + font_size * 0.4, y + cell_h as f32]);
            }
        } else {
            boxes.push([cx - font_size * 0.4, y, cx + font_size * 0.4, y + cell_h as f32]);
        }
        y += cell_h as f32;
    }

    (img, boxes)
}

fn add_paper_grain(img: &mut RgbImage, amp: i32, rng: &mut SmallRng) {
    if amp <= 0 {
        return;
    }
    for px in img.pixels_mut() {
        let d = rng.gen_range(-amp..=amp);
        px[0] = (px[0] as i32 + d).clamp(0, 255) as u8;
        px[1] = (px[1] as i32 + d).clamp(0, 255) as u8;
        px[2] = (px[2] as i32 + d).clamp(0, 255) as u8;
    }
}

fn add_aged_mottle(img: &mut RgbImage, rng: &mut SmallRng) {
    let w = img.width() as f32;
    let h = img.height() as f32;
    let cx = rng.gen_range(0.2..0.8) * w;
    let cy = rng.gen_range(0.2..0.8) * h;
    let rad = (w.max(h) * rng.gen_range(0.45..0.85)).max(1.0);
    let shade = rng.gen_range(8.0..20.0);
    for (x, y, px) in img.enumerate_pixels_mut() {
        let dx = x as f32 - cx;
        let dy = y as f32 - cy;
        let dist = ((dx * dx + dy * dy).sqrt() / rad).clamp(0.0, 1.0);
        let d = (dist * shade).round() as i32;
        px[0] = (px[0] as i32 - d / 2).clamp(0, 255) as u8;
        px[1] = (px[1] as i32 - d).clamp(0, 255) as u8;
        px[2] = (px[2] as i32 - (d * 3) / 2).clamp(0, 255) as u8;
    }
}

fn blur_rgb(img: &RgbImage, sigma: f32) -> RgbImage {
    if sigma <= 0.05 {
        return img.clone();
    }
    let w = img.width() as usize;
    let h = img.height() as usize;
    let n = w * h;
    let mut r = Vec::with_capacity(n);
    let mut g = Vec::with_capacity(n);
    let mut b = Vec::with_capacity(n);
    for px in img.pixels() {
        r.push(px[0] as f32);
        g.push(px[1] as f32);
        b.push(px[2] as f32);
    }
    let rb = gaussian_blur(&r, w, h, sigma);
    let gb = gaussian_blur(&g, w, h, sigma);
    let bb = gaussian_blur(&b, w, h, sigma);
    let mut out = RgbImage::new(img.width(), img.height());
    for (i, px) in out.pixels_mut().enumerate() {
        px[0] = rb[i].round().clamp(0.0, 255.0) as u8;
        px[1] = gb[i].round().clamp(0.0, 255.0) as u8;
        px[2] = bb[i].round().clamp(0.0, 255.0) as u8;
    }
    out
}

fn jpeg_roundtrip_rgb(img: &RgbImage, quality: u8) -> RgbImage {
    let w = img.width();
    let h = img.height();
    let mut buf = Vec::with_capacity((w * h * 2) as usize);
    let mut enc = JpegEncoder::new_with_quality(&mut buf, quality);
    if enc.encode(img.as_raw(), w, h, ExtendedColorType::Rgb8).is_err() {
        return img.clone();
    }
    match image::load_from_memory_with_format(&buf, ImageFormat::Jpeg) {
        Ok(decoded) => decoded.to_rgb8(),
        Err(_) => img.clone(),
    }
}

fn rotate_rgb_and_boxes(
    img: &RgbImage,
    boxes: &[[f32; 4]],
    angle_deg: f32,
    fill: [u8; 3],
) -> (RgbImage, Vec<[f32; 4]>) {
    let w = img.width() as f32;
    let h = img.height() as f32;
    let rad = angle_deg.to_radians();
    let cos_a = rad.cos();
    let sin_a = rad.sin();
    let rw = (w * cos_a.abs() + h * sin_a.abs()).ceil().max(1.0) as u32;
    let rh = (w * sin_a.abs() + h * cos_a.abs()).ceil().max(1.0) as u32;
    let mut out = RgbImage::from_pixel(rw, rh, Rgb(fill));

    let cx = w * 0.5;
    let cy = h * 0.5;
    let ncx = rw as f32 * 0.5;
    let ncy = rh as f32 * 0.5;

    for y in 0..rh {
        let dy = y as f32 - ncy;
        for x in 0..rw {
            let dx = x as f32 - ncx;
            // Inverse mapping for CCW positive rotation
            let sx = dx * cos_a - dy * sin_a + cx;
            let sy = dx * sin_a + dy * cos_a + cy;
            if sx >= 0.0 && sy >= 0.0 && sx <= w - 1.0 && sy <= h - 1.0 {
                let x0 = sx.floor() as u32;
                let y0 = sy.floor() as u32;
                let x1 = (x0 + 1).min(img.width() - 1);
                let y1 = (y0 + 1).min(img.height() - 1);
                let fx = sx - x0 as f32;
                let fy = sy - y0 as f32;
                let p00 = img.get_pixel(x0, y0);
                let p10 = img.get_pixel(x1, y0);
                let p01 = img.get_pixel(x0, y1);
                let p11 = img.get_pixel(x1, y1);
                let mut rgb = [0u8; 3];
                for c in 0..3 {
                    let top = p00[c] as f32 + (p10[c] as f32 - p00[c] as f32) * fx;
                    let bot = p01[c] as f32 + (p11[c] as f32 - p01[c] as f32) * fx;
                    rgb[c] = (top + (bot - top) * fy).round().clamp(0.0, 255.0) as u8;
                }
                out.put_pixel(x, y, Rgb(rgb));
            }
        }
    }

    // Forward mapping for boxes (matches inverse mapping sign above: sx = dx*cos - dy*sin -> x = dx*cos + dy*sin)
    let mut new_boxes = Vec::with_capacity(boxes.len());
    for &[x0, y0, x1, y1] in boxes {
        let corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)];
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for (px, py) in corners {
            let dx = px - cx;
            let dy = py - cy;
            let nx = dx * cos_a + dy * sin_a + ncx;
            let ny = -dx * sin_a + dy * cos_a + ncy;
            min_x = min_x.min(nx);
            min_y = min_y.min(ny);
            max_x = max_x.max(nx);
            max_y = max_y.max(ny);
        }
        let bx0 = min_x.floor().clamp(0.0, (rw - 1) as f32);
        let by0 = min_y.floor().clamp(0.0, (rh - 1) as f32);
        let bx1 = max_x.ceil().clamp(bx0 + 1.0, rw as f32);
        let by1 = max_y.ceil().clamp(by0 + 1.0, rh as f32);
        new_boxes.push([bx0, by0, bx1, by1]);
    }

    (out, new_boxes)
}

#[derive(Clone)]
struct JobSpec {
    id: String,
    category: &'static str,
    subtype: &'static str,
    text: String,
    rel_path: String,
    idx: usize,
    seed: u64,
}

fn save_png(img: &RgbImage, path: &Path) -> Result<(), String> {
    let mut bytes = Vec::new();
    img.write_to(&mut Cursor::new(&mut bytes), ImageFormat::Png)
        .map_err(|e| format!("PNG encode failed for {}: {e}", path.display()))?;
    fs::write(path, bytes).map_err(|e| format!("Write failed for {}: {e}", path.display()))
}

const KANKEN_FONTS: &[&str] = &[
    // Mincho
    "shipporimincho-regular.ttf",
    "shipporimincho-bold.ttf",
    "bizudmincho-regular.ttf",
    "bizudmincho-bold.ttf",
    "kaisetokumin-regular.ttf",
    "kaisetokumin-bold.ttf",
    "kaisedecol-regular.ttf",
    "hinamincho-regular.ttf",
    "notoserifjp-regular.ttf",
    "notoserifsc-regular.ttf",
    "notoseriftc-regular.ttf",
    "simsun.ttc",
    "mingliub.ttc",
    // Gothic
    "notosansjp-regular.ttf",
    "yugothr.ttc",
    "yugothm.ttc",
    "yugothb.ttc",
    "msgothic.ttc",
    "zenmarugothic-regular.ttf",
    // Kyokasho / textbook
    "kleeone-regular.ttf",
    "kleeone-semibold.ttf",
    "lxgwwenkaitc-regular.ttf",
];

const VN_FONTS: &[&str] = &[
    "shipporimincho-regular.ttf",
    "shipporimincho-bold.ttf",
    "bizudmincho-regular.ttf",
    "bizudmincho-bold.ttf",
    "notoserifjp-regular.ttf",
    "notosansjp-regular.ttf",
    "zenmarugothic-regular.ttf",
    "kleeone-regular.ttf",
    "kleeone-semibold.ttf",
    "yomogi-regular.ttf",
    "hinamincho-regular.ttf",
    "kaisetokumin-regular.ttf",
    "kaisedecol-regular.ttf",
    "yugothr.ttc",
    "yugothm.ttc",
    "yugothb.ttc",
    "yugothl.ttc",
    "msgothic.ttc",
];

const WIKI_JA_FONTS: &[&str] = &[
    "notosansjp-regular.ttf",
    "notoserifjp-regular.ttf",
    "bizudmincho-regular.ttf",
    "shipporimincho-regular.ttf",
    "yugothr.ttc",
    "yugothm.ttc",
    "yugothb.ttc",
    "msgothic.ttc",
];

const WIKI_SC_FONTS: &[&str] = &[
    "notosanssc-regular.ttf",
    "notoserifsc-regular.ttf",
    "msyh.ttc",
    "msyhbd.ttc",
    "simsun.ttc",
];

const WIKI_TC_FONTS: &[&str] = &[
    "notosanstc-regular.ttf",
    "notoseriftc-regular.ttf",
    "msjh.ttc",
    "msjhbd.ttc",
    "mingliub.ttc",
    "lxgwwenkaitc-regular.ttf",
];

const AOZORA_FONTS: &[&str] = &[
    "shipporimincho-regular.ttf",
    "shipporimincho-bold.ttf",
    "bizudmincho-regular.ttf",
    "bizudmincho-bold.ttf",
    "hinamincho-regular.ttf",
    "kaisetokumin-regular.ttf",
    "kaisetokumin-bold.ttf",
    "notoserifjp-regular.ttf",
    "kaisedecol-regular.ttf",
];

const HARD_FONTS: &[&str] = &[
    "shipporimincho-regular.ttf",
    "bizudmincho-regular.ttf",
    "notosansjp-regular.ttf",
    "notoserifjp-regular.ttf",
    "notosanssc-regular.ttf",
    "notoserifsc-regular.ttf",
    "notosanstc-regular.ttf",
    "notoseriftc-regular.ttf",
    "kleeone-regular.ttf",
    "lxgwwenkaitc-regular.ttf",
    "yugothr.ttc",
    "yugothm.ttc",
    "msyh.ttc",
    "msjh.ttc",
    "simsun.ttc",
    "mingliub.ttc",
    "yujisyuku-regular.ttf",
    "zenkurenaido-regular.ttf",
    "hinamincho-regular.ttf",
];

fn render_job(
    job: &JobSpec,
    out_dir: &Path,
    fonts: &FontCatalog,
    bgs: &[RgbImage],
) -> Result<BenchItem, String> {
    let mut rng = SmallRng::seed_from_u64(job.seed);
    let out_path = out_dir.join(&job.rel_path);

    let (img, orientation, font_name, char_boxes) = match job.category {
        "kanken" => {
            let nf = fonts.pick(KANKEN_FONTS, &job.text, &mut rng)?;
            let font_size = rng.gen_range(30.0_f32..=46.0);
            let tracking = rng.gen_range(2.5_f32..=6.0);
            let (tw, th, asc) = measure_horiz(&nf.font, &job.text, font_size, tracking);
            let w = (tw.ceil() as u32 + 88).max(260);
            let h = (th.ceil() as u32 + 64).max(116);
            let papers = [
                [250, 248, 242],
                [247, 245, 238],
                [252, 250, 245],
                [244, 242, 236],
                [248, 246, 240],
            ];
            let bg = papers[rng.gen_range(0..papers.len())];
            let mut img = RgbImage::from_pixel(w, h, Rgb(bg));
            draw_rect_outline(&mut img, 8, 8, w as i32 - 9, h as i32 - 9, [75, 72, 68], 2);
            draw_rect_outline(&mut img, 12, 12, w as i32 - 13, h as i32 - 13, [165, 160, 152], 1);
            draw_rect_outline(&mut img, 20, h as i32 / 2 - 5, 30, h as i32 / 2 + 5, [60, 58, 55], 1);
            let ox = (w as f32 - tw) * 0.5 + 4.0;
            let by = (h as f32 - th) * 0.5 + asc;
            let ink = if rng.gen_bool(0.15) { [48, 44, 40] } else { [24, 22, 20] };
            let boxes = draw_horiz_text(
                &mut img,
                &nf.font,
                &job.text,
                ox,
                by,
                font_size,
                tracking,
                ink,
                0,
                ink,
                None,
                ink,
            );
            add_paper_grain(&mut img, rng.gen_range(2..=5), &mut rng);
            if job.idx % 7 == 0 {
                img = blur_rgb(&img, rng.gen_range(0.35_f32..=0.6));
            }
            (img, "horizontal", nf.name.clone(), boxes)
        }
        "vn" => {
            let nf = fonts.pick(VN_FONTS, &job.text, &mut rng)?;
            let is_lowres = job.subtype == "lowres_jpeg";
            let is_pastel = job.subtype == "pastel_panel"
                || (job.subtype == "tricky_kana_punct" && job.idx % 2 == 1);
            let font_size = if is_lowres {
                rng.gen_range(14.5_f32..=19.0)
            } else {
                rng.gen_range(21.0_f32..=32.0)
            };
            let tracking = 1.0_f32;
            let (tw, th, asc) = measure_horiz(&nf.font, &job.text, font_size, tracking);
            let pad_x = if is_lowres { 20u32 } else { 38u32 };
            let pad_y = if is_lowres { 14u32 } else { 28u32 };
            let w = (tw.ceil() as u32 + pad_x * 2 + 28).max(if is_lowres { 300 } else { 520 });
            let h = (th.ceil() as u32 + pad_y * 2 + 44).max(if is_lowres { 90 } else { 150 });

            let dark_palettes: &[([u8; 4], [u8; 3], [u8; 3], [u8; 3])] = &[
                ([14, 20, 42, 208], [185, 212, 255], [30, 50, 95], [120, 75, 130]),
                ([18, 18, 28, 214], [230, 200, 140], [25, 65, 85], [210, 135, 95]),
                ([24, 14, 34, 206], [245, 195, 220], [55, 35, 85], [175, 95, 135]),
                ([10, 26, 40, 212], [140, 215, 240], [20, 40, 60], [60, 120, 150]),
                ([12, 12, 24, 200], [168, 132, 255], [15, 15, 30], [65, 25, 75]),
                ([28, 16, 16, 208], [240, 172, 122], [45, 25, 25], [140, 65, 45]),
            ];
            let pastel_palettes: &[([u8; 4], [u8; 3], [u8; 3], [u8; 3])] = &[
                ([255, 244, 249, 218], [235, 130, 175], [255, 210, 225], [190, 220, 255]),
                ([244, 249, 255, 218], [120, 175, 235], [215, 240, 255], [255, 235, 210]),
                ([249, 244, 255, 218], [175, 130, 225], [235, 220, 255], [255, 215, 230]),
                ([247, 255, 250, 214], [110, 195, 155], [220, 250, 235], [245, 250, 215]),
                ([255, 248, 240, 218], [230, 155, 110], [255, 230, 205], [255, 210, 220]),
            ];

            let (panel_rgba, border_rgb, fb1, fb2) = if is_pastel {
                pastel_palettes[rng.gen_range(0..pastel_palettes.len())]
            } else {
                dark_palettes[rng.gen_range(0..dark_palettes.len())]
            };

            let mut img = make_bg_canvas(w, h, bgs, &mut rng, fb1, fb2);
            let m = if is_lowres { 8i32 } else { 14i32 };
            let panel_top = m + 12;
            draw_rounded_panel(
                &mut img,
                m,
                panel_top,
                w as i32 - m - 1,
                h as i32 - m - 1,
                10.0,
                panel_rgba,
                border_rgb,
                0.92,
                2.0,
            );
            // Speaker nameplate tab
            draw_rounded_panel(
                &mut img,
                m + 18,
                m + 2,
                (m + 96).min(w as i32 - m - 10),
                panel_top + 4,
                4.0,
                [border_rgb[0], border_rgb[1], border_rgb[2], 215],
                border_rgb,
                0.9,
                1.0,
            );

            let (fill, stroke_w, stroke_fill, shadow_off, shadow_fill) = if is_pastel {
                let fills = [[42, 32, 58], [30, 45, 65], [58, 34, 48]];
                (
                    fills[rng.gen_range(0..fills.len())],
                    1,
                    [255, 255, 255],
                    Some((1, 1)),
                    [210, 195, 215],
                )
            } else {
                let fills = [[252, 252, 255], [255, 248, 235], [235, 248, 255]];
                let sw = if is_lowres { 0 } else if rng.gen_bool(0.5) { 1 } else { 2 };
                let sh = if is_lowres { (1, 1) } else { (2, 2) };
                (
                    fills[rng.gen_range(0..fills.len())],
                    sw,
                    [15, 18, 30],
                    Some(sh),
                    [8, 10, 18],
                )
            };

            let ox = (w as f32 - tw) * 0.5;
            let box_mid_y = (panel_top as f32 + (h as f32 - m as f32)) * 0.5;
            let by = box_mid_y - th * 0.5 + asc;
            let boxes = draw_horiz_text(
                &mut img,
                &nf.font,
                &job.text,
                ox,
                by,
                font_size,
                tracking,
                fill,
                stroke_w,
                stroke_fill,
                shadow_off,
                shadow_fill,
            );

            if is_lowres {
                if job.idx % 2 == 0 {
                    img = blur_rgb(&img, rng.gen_range(0.42_f32..=0.75));
                }
                img = jpeg_roundtrip_rgb(&img, rng.gen_range(38..=66));
            } else if job.subtype == "tricky_kana_punct" && job.idx % 5 < 2 {
                img = jpeg_roundtrip_rgb(&img, rng.gen_range(48..=76));
            }
            (img, "horizontal", nf.name.clone(), boxes)
        }
        "hard" => {
            let preferred = match job.subtype {
                "trad_simp_zh" if job.idx % 2 == 0 => WIKI_SC_FONTS,
                "trad_simp_zh" => WIKI_TC_FONTS,
                _ => HARD_FONTS,
            };
            let nf = fonts.pick(preferred, &job.text, &mut rng)?;
            let is_degraded = job.subtype == "degraded_tilt_blur";
            let font_size = rng.gen_range(20.0_f32..=31.0);
            let tracking = rng.gen_range(1.0_f32..=2.5);
            let (tw, th, asc) = measure_horiz(&nf.font, &job.text, font_size, tracking);
            let w = (tw.ceil() as u32 + 64).max(380);
            let h = (th.ceil() as u32 + 52).max(104);

            let (bg, ink) = if is_degraded {
                if rng.gen_bool(0.5) {
                    // Low-contrast light background
                    let b = rng.gen_range(205u8..=238);
                    let fg = rng.gen_range(120u8..=165);
                    ([b, b, b.saturating_sub(4)], [fg, fg.saturating_add(2), fg.saturating_add(5)])
                } else {
                    // Low-contrast dark background
                    let b = rng.gen_range(38u8..=68);
                    let fg = rng.gen_range(110u8..=152);
                    ([b, b.saturating_add(3), b.saturating_add(8)], [fg, fg.saturating_add(4), fg.saturating_add(8)])
                }
            } else {
                let bgs_hard = [
                    ([250, 250, 248], [26, 26, 30]),
                    ([244, 246, 250], [28, 32, 42]),
                    ([248, 245, 238], [32, 28, 24]),
                    ([32, 34, 42], [236, 238, 244]),
                ];
                bgs_hard[rng.gen_range(0..bgs_hard.len())]
            };

            let mut img = RgbImage::from_pixel(w, h, Rgb(bg));
            let ox = (w as f32 - tw) * 0.5;
            let by = (h as f32 - th) * 0.5 + asc;
            let boxes = draw_horiz_text(
                &mut img,
                &nf.font,
                &job.text,
                ox,
                by,
                font_size,
                tracking,
                ink,
                0,
                ink,
                None,
                ink,
            );

            if is_degraded {
                let sign = if job.idx % 2 == 0 { 1.0 } else { -1.0 };
                let angle = sign * rng.gen_range(2.5_f32..=11.5);
                let (rot_img, rot_boxes) = rotate_rgb_and_boxes(&img, &boxes, angle, bg);
                let mut deg = rot_img;
                if rng.gen_bool(0.75) {
                    deg = blur_rgb(&deg, rng.gen_range(0.45_f32..=0.95));
                }
                add_paper_grain(&mut deg, rng.gen_range(4..=10), &mut rng);
                if rng.gen_bool(0.4) {
                    deg = jpeg_roundtrip_rgb(&deg, rng.gen_range(42..=72));
                }
                (deg, "tilted", nf.name.clone(), rot_boxes)
            } else {
                add_paper_grain(&mut img, rng.gen_range(1..=4), &mut rng);
                (img, "horizontal", nf.name.clone(), boxes)
            }
        }
        "wiki" => {
            let preferred = match job.subtype {
                "zh_sc_wiki" => WIKI_SC_FONTS,
                "zh_tc_wiki" => WIKI_TC_FONTS,
                _ => WIKI_JA_FONTS,
            };
            let nf = fonts.pick(preferred, &job.text, &mut rng)?;
            let font_size = rng.gen_range(19.0_f32..=28.0);
            let tracking = rng.gen_range(0.5_f32..=1.5);
            let (tw, th, asc) = measure_horiz(&nf.font, &job.text, font_size, tracking);
            let w = (tw.ceil() as u32 + 64).max(460);
            let h = (th.ceil() as u32 + 52).max(98);
            let bgs_wiki = [
                [255, 255, 255],
                [248, 249, 250],
                [244, 246, 248],
                [252, 252, 250],
            ];
            let bg = bgs_wiki[rng.gen_range(0..bgs_wiki.len())];
            let mut img = RgbImage::from_pixel(w, h, Rgb(bg));
            // Subtle Wikipedia-like hairline rule + accent bar
            for x in 16..(w as i32 - 16) {
                blend_pixel(&mut img, x, h as i32 - 14, [200, 204, 210], 1.0);
            }
            for y in 16..(h as i32 - 22) {
                blend_pixel(&mut img, 12, y, [51, 102, 204], 0.45);
                blend_pixel(&mut img, 13, y, [51, 102, 204], 0.45);
            }
            let ox = (w as f32 - tw) * 0.5 + 4.0;
            let by = (h as f32 - th) * 0.5 + asc - 2.0;
            let ink = [32, 33, 36];
            let boxes = draw_horiz_text(
                &mut img,
                &nf.font,
                &job.text,
                ox,
                by,
                font_size,
                tracking,
                ink,
                0,
                ink,
                None,
                ink,
            );
            if job.idx % 4 == 0 {
                img = jpeg_roundtrip_rgb(&img, rng.gen_range(58..=85));
            }
            (img, "horizontal", nf.name.clone(), boxes)
        }
        "aozora" => {
            let nf = fonts.pick(AOZORA_FONTS, &job.text, &mut rng)?;
            let is_vertical = match job.subtype {
                "tategaki_literary" => true,
                "yokogaki_literary" => false,
                _ => job.idx % 2 == 0,
            };
            let is_aged = job.subtype == "aged_book_scan";
            let papers = if is_aged {
                [[236, 224, 196], [230, 216, 184], [240, 228, 202], [225, 210, 178]]
            } else {
                [[248, 243, 230], [244, 238, 222], [250, 246, 236], [241, 234, 216]]
            };
            let paper = papers[rng.gen_range(0..papers.len())];
            let ink = if is_aged {
                [rng.gen_range(54..=78), rng.gen_range(46..=68), rng.gen_range(38..=56)]
            } else {
                [28, 24, 22]
            };

            let (mut img, boxes, orient) = if is_vertical {
                let font_size = rng.gen_range(23.0_f32..=33.0);
                let (vimg, vboxes) =
                    draw_vertical_tategaki(&nf.font, &job.text, font_size, paper, ink, [196, 186, 166]);
                (vimg, vboxes, "vertical")
            } else {
                let font_size = rng.gen_range(22.0_f32..=31.0);
                let tracking = rng.gen_range(1.2_f32..=2.8);
                let (tw, th, asc) = measure_horiz(&nf.font, &job.text, font_size, tracking);
                let w = (tw.ceil() as u32 + 68).max(400);
                let h = (th.ceil() as u32 + 58).max(108);
                let mut himg = RgbImage::from_pixel(w, h, Rgb(paper));
                for x in 18..(w as i32 - 18) {
                    blend_pixel(&mut himg, x, 14, [192, 180, 158], 0.8);
                    blend_pixel(&mut himg, x, h as i32 - 15, [192, 180, 158], 0.8);
                }
                let ox = (w as f32 - tw) * 0.5;
                let by = (h as f32 - th) * 0.5 + asc;
                let hboxes = draw_horiz_text(
                    &mut himg,
                    &nf.font,
                    &job.text,
                    ox,
                    by,
                    font_size,
                    tracking,
                    ink,
                    0,
                    ink,
                    None,
                    ink,
                );
                (himg, hboxes, "horizontal")
            };

            if is_aged {
                add_aged_mottle(&mut img, &mut rng);
                add_paper_grain(&mut img, rng.gen_range(4..=9), &mut rng);
                img = blur_rgb(&img, rng.gen_range(0.35_f32..=0.68));
                if rng.gen_bool(0.45) {
                    img = jpeg_roundtrip_rgb(&img, rng.gen_range(48..=76));
                }
            } else {
                add_paper_grain(&mut img, rng.gen_range(2..=4), &mut rng);
            }
            (img, orient, nf.name.clone(), boxes)
        }
        other => return Err(format!("Unknown category: {other}")),
    };

    if char_boxes.len() != job.text.chars().count() {
        return Err(format!(
            "char_boxes len {} != text len {} for {}",
            char_boxes.len(),
            job.text.chars().count(),
            job.id
        ));
    }

    save_png(&img, &out_path)?;
    Ok(BenchItem {
        id: job.id.clone(),
        category: job.category.to_string(),
        subtype: job.subtype.to_string(),
        image_path: job.rel_path.clone(),
        text: job.text.clone(),
        orientation: orientation.to_string(),
        font: font_name,
        char_boxes,
    })
}

fn push_subtype_jobs(
    jobs: &mut Vec<JobSpec>,
    category: &'static str,
    subtype: &'static str,
    pool: &[&str],
    count: usize,
    cat_counter: &mut usize,
    base_seed: u64,
    rng: &mut SmallRng,
) -> Result<(), String> {
    if pool.is_empty() {
        return Err(format!("Empty in-vocab pool for {category}/{subtype}"));
    }
    let mut order: Vec<&str> = Vec::with_capacity(count);
    while order.len() < count {
        let mut batch = pool.to_vec();
        batch.shuffle(rng);
        for s in batch {
            if order.len() == count {
                break;
            }
            order.push(s);
        }
    }
    for text in order {
        let idx = *cat_counter;
        *cat_counter += 1;
        let id = format!("{category}_{idx:03}");
        let rel_path = format!("images/{category}/{id}.png");
        let seed = base_seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(rng.gen::<u64>());
        jobs.push(JobSpec {
            id,
            category,
            subtype,
            text: text.to_string(),
            rel_path,
            idx,
            seed,
        });
    }
    Ok(())
}

pub fn cmd_gen_mixed_bench(args: &[String]) -> Result<(), String> {
    let mut out_dir = PathBuf::from("runs/mixed_benchmark_pool");
    let mut q8pack_path = PathBuf::from("runs/v3_vn_climb_r4/pack.q8pack");
    let mut fonts_dir = PathBuf::from("data/fonts");
    let mut bgs_dir = PathBuf::from("runs/steam_vn_corpus/backgrounds");
    let mut per_cat = 300usize;
    let mut seed = 20261222u64;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => out_dir = PathBuf::from(crate::next_arg(args, &mut i, "--out")?),
            "--q8pack" => q8pack_path = PathBuf::from(crate::next_arg(args, &mut i, "--q8pack")?),
            "--fonts" => fonts_dir = PathBuf::from(crate::next_arg(args, &mut i, "--fonts")?),
            "--bgs" => bgs_dir = PathBuf::from(crate::next_arg(args, &mut i, "--bgs")?),
            "--per-category" => {
                per_cat = crate::next_arg(args, &mut i, "--per-category")?
                    .parse()
                    .map_err(|_| "Invalid --per-category")?
            }
            "--seed" => {
                seed = crate::next_arg(args, &mut i, "--seed")?
                    .parse()
                    .map_err(|_| "Invalid --seed")?
            }
            other => return Err(format!("Unknown gen-mixed-bench flag: {other}")),
        }
        i += 1;
    }

    if per_cat < 4 {
        return Err("--per-category must be >= 4".into());
    }

    let t0 = Instant::now();
    let pack = Q8PackFile::load(&q8pack_path)
        .map_err(|e| format!("Failed to load {}: {e}", q8pack_path.display()))?;
    let vocab: HashSet<char> = pack
        .entries
        .iter()
        .filter_map(|e| e.ch.chars().next())
        .collect();
    println!(
        "Loaded vocab: {} unique chars from {}",
        vocab.len(),
        q8pack_path.display()
    );

    let fonts = FontCatalog::load(&fonts_dir)?;
    let bgs = load_real_backgrounds(&bgs_dir, 160, seed);
    println!(
        "Loaded {} fonts and {} real VN backgrounds (from {})",
        fonts.fonts.len(),
        bgs.len(),
        bgs_dir.display()
    );

    let cats = ["kanken", "vn", "hard", "wiki", "aozora"];
    for c in cats {
        fs::create_dir_all(out_dir.join("images").join(c))
            .map_err(|e| format!("Failed to create image dir for {c}: {e}"))?;
    }

    // Strict vocab filtering of every text pool
    let k10 = filter_in_vocab("kanken/kyu_10_5", KANKEN_10_5, &vocab);
    let k42 = filter_in_vocab("kanken/kyu_4_2", KANKEN_4_2, &vocab);
    let kj1 = filter_in_vocab("kanken/jun1_kyu", KANKEN_JUN1, &vocab);
    let k1 = filter_in_vocab("kanken/kyu_1", KANKEN_1, &vocab);

    let vn_dlg = filter_in_vocab("vn/dialogue", VN_DIALOGUE, &vocab);
    let vn_trk = filter_in_vocab("vn/tricky", VN_TRICKY, &vocab);

    let h_rare = filter_in_vocab("hard/rare_cjk", HARD_RARE_CJK, &vocab);
    let h_zh = filter_in_vocab("hard/trad_simp_zh", HARD_TRAD_SIMP_ZH, &vocab);
    let h_mix = filter_in_vocab("hard/mixed_cjk_ascii", HARD_MIXED_ASCII, &vocab);

    let w_ja = filter_in_vocab("wiki/ja_encyclopedia", WIKI_JA_ENCYCLOPEDIA, &vocab);
    let w_sci = filter_in_vocab("wiki/ja_science_tech", WIKI_JA_SCITECH, &vocab);
    let w_sc = filter_in_vocab("wiki/zh_sc_wiki", WIKI_ZH_SC, &vocab);
    let w_tc = filter_in_vocab("wiki/zh_tc_wiki", WIKI_ZH_TC, &vocab);

    let a_lit = filter_in_vocab("aozora/literary", AOZORA_LITERARY, &vocab);
    let a_cls = filter_in_vocab("aozora/classical", AOZORA_CLASSICAL, &vocab);

    let mut h_deg = Vec::with_capacity(h_rare.len() + h_mix.len());
    h_deg.extend_from_slice(&h_rare);
    h_deg.extend_from_slice(&h_mix);

    let mut a_aged = Vec::with_capacity(a_lit.len() + a_cls.len());
    a_aged.extend_from_slice(&a_lit);
    a_aged.extend_from_slice(&a_cls);

    let q0 = per_cat / 4;
    let q1 = per_cat / 4;
    let q2 = per_cat / 4;
    let q3 = per_cat - q0 - q1 - q2;

    let mut rng = SmallRng::seed_from_u64(seed);
    let mut jobs = Vec::with_capacity(per_cat * 5);

    let mut ck = 0usize;
    push_subtype_jobs(&mut jobs, "kanken", "kyu_10_5", &k10, q0, &mut ck, seed, &mut rng)?;
    push_subtype_jobs(&mut jobs, "kanken", "kyu_4_2", &k42, q1, &mut ck, seed, &mut rng)?;
    push_subtype_jobs(&mut jobs, "kanken", "jun1_kyu", &kj1, q2, &mut ck, seed, &mut rng)?;
    push_subtype_jobs(&mut jobs, "kanken", "kyu_1", &k1, q3, &mut ck, seed, &mut rng)?;

    let mut cv = 0usize;
    push_subtype_jobs(&mut jobs, "vn", "dark_panel", &vn_dlg, q0, &mut cv, seed, &mut rng)?;
    push_subtype_jobs(&mut jobs, "vn", "pastel_panel", &vn_dlg, q1, &mut cv, seed, &mut rng)?;
    push_subtype_jobs(&mut jobs, "vn", "lowres_jpeg", &vn_dlg, q2, &mut cv, seed, &mut rng)?;
    push_subtype_jobs(&mut jobs, "vn", "tricky_kana_punct", &vn_trk, q3, &mut cv, seed, &mut rng)?;

    let mut ch = 0usize;
    push_subtype_jobs(&mut jobs, "hard", "rare_cjk", &h_rare, q0, &mut ch, seed, &mut rng)?;
    push_subtype_jobs(&mut jobs, "hard", "trad_simp_zh", &h_zh, q1, &mut ch, seed, &mut rng)?;
    push_subtype_jobs(&mut jobs, "hard", "mixed_cjk_ascii", &h_mix, q2, &mut ch, seed, &mut rng)?;
    push_subtype_jobs(&mut jobs, "hard", "degraded_tilt_blur", &h_deg, q3, &mut ch, seed, &mut rng)?;

    let mut cw = 0usize;
    push_subtype_jobs(&mut jobs, "wiki", "ja_encyclopedia", &w_ja, q0, &mut cw, seed, &mut rng)?;
    push_subtype_jobs(&mut jobs, "wiki", "ja_science_tech", &w_sci, q1, &mut cw, seed, &mut rng)?;
    push_subtype_jobs(&mut jobs, "wiki", "zh_sc_wiki", &w_sc, q2, &mut cw, seed, &mut rng)?;
    push_subtype_jobs(&mut jobs, "wiki", "zh_tc_wiki", &w_tc, q3, &mut cw, seed, &mut rng)?;

    let mut ca = 0usize;
    push_subtype_jobs(&mut jobs, "aozora", "tategaki_literary", &a_lit, q0, &mut ca, seed, &mut rng)?;
    push_subtype_jobs(&mut jobs, "aozora", "yokogaki_literary", &a_lit, q1, &mut ca, seed, &mut rng)?;
    push_subtype_jobs(&mut jobs, "aozora", "kyukana_classical", &a_cls, q2, &mut ca, seed, &mut rng)?;
    push_subtype_jobs(&mut jobs, "aozora", "aged_book_scan", &a_aged, q3, &mut ca, seed, &mut rng)?;

    let results: Result<Vec<BenchItem>, String> = jobs
        .par_iter()
        .map(|job| render_job(job, &out_dir, &fonts, &bgs))
        .collect();
    let items = results?;

    // Final invariant verification: 0 OOV chars, 1:1 boxes, category counts
    let mut oov = 0usize;
    let mut total_chars = 0usize;
    let mut unique_fonts: HashSet<String> = HashSet::new();
    let mut cat_counts: BTreeMap<String, usize> = BTreeMap::new();
    for item in &items {
        *cat_counts.entry(item.category.clone()).or_insert(0) += 1;
        unique_fonts.insert(item.font.clone());
        for ch in item.text.chars() {
            total_chars += 1;
            if !vocab.contains(&ch) {
                oov += 1;
            }
        }
    }
    if oov != 0 {
        return Err(format!("Invariant failed: {oov} OOV chars in generated manifest"));
    }

    let manifest_path = out_dir.join("manifest.json");
    let json = serde_json::to_string_pretty(&items).map_err(|e| e.to_string())?;
    fs::write(&manifest_path, json).map_err(|e| e.to_string())?;

    println!(
        "Generated {} items ({} chars, {} unique fonts, 0 OOV) in {:.2}s -> {}",
        items.len(),
        total_chars,
        unique_fonts.len(),
        t0.elapsed().as_secs_f64(),
        manifest_path.display()
    );
    for (cat, cnt) in &cat_counts {
        println!("  {cat:<12} {cnt}");
    }
    Ok(())
}
