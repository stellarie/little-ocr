use crate::image_ops::{
    downsample_lanczos, gaussian_blur, jpeg_roundtrip, max_filter, min_filter, resize_area,
    resize_bilinear, rotate_bilinear, sample_normal,
};
use crate::punct::map_vertical_punct;
use ab_glyph::{point, Font, FontVec, PxScale, ScaleFont};
use image::imageops::FilterType;
use image::GrayImage;
use rand::Rng;
use std::sync::Arc;

/// Grayscale background image stored in RAM for lock-free parallel cropping.
#[derive(Clone, Debug)]
pub struct GrayBackground {
    pub width: usize,
    pub height: usize,
    pub pixels: Vec<u8>,
}

/// Five rendering profiles matching `little_ocr/v2/render.py`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VnProfile {
    CleanBow,
    CleanWob,
    MildBow,
    MildWob,
    VnComposite,
}

/// Sampling probabilities for the 5-profile VN compositor.
#[derive(Clone, Copy, Debug)]
pub struct VnProfileProbs {
    pub clean_bow: f32,
    pub clean_wob: f32,
    pub mild_bow: f32,
    pub mild_wob: f32,
    pub vn_composite: f32,
}

impl Default for VnProfileProbs {
    fn default() -> Self {
        Self {
            clean_bow: 0.35,
            clean_wob: 0.15,
            mild_bow: 0.15,
            mild_wob: 0.10,
            vn_composite: 0.25,
        }
    }
}

impl VnProfileProbs {
    /// VN-heavy profile mix: 50% clean/mild + 50% realistic VN panels.
    pub fn vn_heavy() -> Self {
        Self {
            clean_bow: 0.25,
            clean_wob: 0.10,
            mild_bow: 0.10,
            mild_wob: 0.05,
            vn_composite: 0.50,
        }
    }

    pub fn sample<R: Rng>(&self, rng: &mut R) -> VnProfile {
        let weights = [
            self.clean_bow.max(0.0),
            self.clean_wob.max(0.0),
            self.mild_bow.max(0.0),
            self.mild_wob.max(0.0),
            self.vn_composite.max(0.0),
        ];
        let total: f32 = weights.iter().sum();
        if total <= 0.0 {
            return VnProfile::CleanBow;
        }
        let mut r = rng.gen_range(0.0_f32..total);
        let profiles = [
            VnProfile::CleanBow,
            VnProfile::CleanWob,
            VnProfile::MildBow,
            VnProfile::MildWob,
            VnProfile::VnComposite,
        ];
        for (p, w) in profiles.iter().zip(weights.iter()) {
            if r < *w {
                return *p;
            }
            r -= *w;
        }
        VnProfile::VnComposite
    }
}

/// Stroke morphological operation for mild augmentation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StrokeOp {
    Erode,
    None,
    Dilate,
}

/// Glyph augmentation parameters matching `AugmentConfig` in `little_ocr/v2/render.py`.
#[derive(Clone, Debug)]
pub struct AugmentConfig {
    pub size: usize,
    pub max_rotation_deg: f32,
    pub blur_p: f32,
    pub noise_std: f32,
    pub outline_p: f32,
    pub lowres_p: f32,
    pub lowres_min_px: usize,
    pub lowres_max_px: usize,
    pub jpeg_p: f32,
    pub jpeg_quality_min: u8,
    pub jpeg_quality_max: u8,
    pub jitter_px: f32,
    pub vertical_p: f32,
    pub crop_shift_p: f32,
    pub crop_shift_max_px: i32,
    pub profile_probs: VnProfileProbs,
    pub vn_heavy: bool,
}

impl Default for AugmentConfig {
    fn default() -> Self {
        Self {
            size: 32,
            max_rotation_deg: 8.0,
            blur_p: 0.25,
            noise_std: 6.0,
            outline_p: 0.20,
            lowres_p: 0.25,
            lowres_min_px: 14,
            lowres_max_px: 18,
            jpeg_p: 0.20,
            jpeg_quality_min: 45,
            jpeg_quality_max: 85,
            jitter_px: 1.0,
            vertical_p: 0.25,
            crop_shift_p: 0.0,
            crop_shift_max_px: 0,
            profile_probs: VnProfileProbs::default(),
            vn_heavy: false,
        }
    }
}

impl AugmentConfig {
    /// VN-heavy augmentation profile: 50% clean/mild + 50% realistic VN panels
    /// (both dark translucent and pastel sakura/cream/sky panels) with elevated
    /// low-resolution and JPEG degradation rates.
    pub fn vn_heavy() -> Self {
        Self {
            max_rotation_deg: 12.0,
            blur_p: 0.35,
            noise_std: 7.5,
            lowres_p: 0.35,
            jpeg_p: 0.30,
            vertical_p: 0.30,
            crop_shift_p: 0.30,
            crop_shift_max_px: 2,
            profile_probs: VnProfileProbs::vn_heavy(),
            vn_heavy: true,
            ..Self::default()
        }
    }
}

/// Render glyph at 4x resolution in an em-relative box (26x26 em + 3px margin at 32x32).
pub fn render_em_framed<R: Rng>(
    ch: char,
    font: &FontVec,
    size: usize,
    jitter_px: f32,
    vertical: bool,
    rng: &mut R,
) -> (Vec<f32>, usize) {
    let scale = 4usize;
    let canvas_size = size * scale;
    let margin = ((canvas_size as f32) * (3.0 / 32.0)).round() as f32;
    let em_px = (canvas_size as f32 - 2.0 * margin).max(1.0);

    let glyph_char = if vertical { map_vertical_punct(ch) } else { ch };
    let units_per_em = font.units_per_em().unwrap_or(1000.0);
    let px_scale = PxScale::from(em_px * font.height_unscaled() / units_per_em);
    let scaled = font.as_scaled(px_scale);
    let gid = font.glyph_id(glyph_char);

    let jx = if jitter_px > 0.0 {
        rng.gen_range(-(jitter_px * scale as f32)..=(jitter_px * scale as f32))
    } else {
        0.0
    };
    let jy = if jitter_px > 0.0 {
        rng.gen_range(-(jitter_px * scale as f32)..=(jitter_px * scale as f32))
    } else {
        0.0
    };

    let ascent = scaled.ascent();
    let descent = -scaled.descent();
    let (ascent, descent) = if ascent + descent > 0.0 {
        (ascent, descent)
    } else {
        (em_px * 0.8, em_px * 0.2)
    };
    let line_h = (ascent + descent).max(1.0);
    let baseline_y = margin + (em_px - line_h) * 0.5 + ascent + jy;
    let advance = {
        let adv = scaled.h_advance(gid);
        if adv > 0.0 { adv } else { em_px }
    };
    let origin_x = (canvas_size as f32 - advance) * 0.5 + jx;

    let mut canvas = vec![0.0f32; canvas_size * canvas_size];
    let glyph = gid.with_scale_and_position(px_scale, point(origin_x, baseline_y));
    if let Some(outlined) = font.outline_glyph(glyph) {
        let bb = outlined.px_bounds();
        let x0 = bb.min.x.floor() as isize;
        let y0 = bb.min.y.floor() as isize;
        outlined.draw(|gx, gy, cov| {
            let cx = x0 + gx as isize;
            let cy = y0 + gy as isize;
            if cx >= 0 && cx < canvas_size as isize && cy >= 0 && cy < canvas_size as isize {
                canvas[(cy as usize) * canvas_size + (cx as usize)] =
                    (cov * 255.0).round_ties_even().clamp(0.0, 255.0);
            }
        });
    }

    // Shift 。 and 、 to top-right when rendering vertical text.
    if vertical && (ch == '。' || ch == '、') {
        if let Some((x0, y0, x1, y1)) = find_bbox(&canvas, canvas_size, canvas_size) {
            let bw = x1 - x0;
            let bh = y1 - y0;
            let dst_x = (canvas_size.saturating_sub(x1)).min(canvas_size.saturating_sub(bw));
            let dst_y = (canvas_size.saturating_sub(y1)).min(canvas_size.saturating_sub(bh));
            let mut shifted = vec![0.0f32; canvas_size * canvas_size];
            for y in 0..bh {
                for x in 0..bw {
                    shifted[(dst_y + y) * canvas_size + (dst_x + x)] =
                        canvas[(y0 + y) * canvas_size + (x0 + x)];
                }
            }
            canvas = shifted;
        }
    }

    (canvas, scale)
}

fn find_bbox(buf: &[f32], w: usize, h: usize) -> Option<(usize, usize, usize, usize)> {
    let mut x0 = w;
    let mut y0 = h;
    let mut x1 = 0usize;
    let mut y1 = 0usize;
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            if buf[row + x] > 0.0 {
                if x < x0 {
                    x0 = x;
                }
                if y < y0 {
                    y0 = y;
                }
                if x + 1 > x1 {
                    x1 = x + 1;
                }
                if y + 1 > y1 {
                    y1 = y + 1;
                }
            }
        }
    }
    if x0 < x1 && y0 < y1 {
        Some((x0, y0, x1, y1))
    } else {
        None
    }
}

fn apply_mild_ops<R: Rng>(
    mut canvas: Vec<f32>,
    w: usize,
    h: usize,
    cfg: &AugmentConfig,
    rng: &mut R,
) -> Vec<f32> {
    // 1. Stroke width op (erode / none / dilate)
    match rng.gen_range(0..3) {
        0 => canvas = min_filter(&canvas, w, h, 1),
        2 => canvas = max_filter(&canvas, w, h, 1),
        _ => {}
    }

    // 2. Small upright rotation
    if cfg.max_rotation_deg > 0.0 {
        let angle = rng.gen_range(-cfg.max_rotation_deg..=cfg.max_rotation_deg);
        canvas = rotate_bilinear(&canvas, w, h, angle, 0.0);
    }

    // 3. Optional Gaussian blur
    if cfg.blur_p > 0.0 && rng.gen::<f32>() < cfg.blur_p {
        let sigma = rng.gen_range(0.4_f32..=1.0_f32);
        canvas = gaussian_blur(&canvas, w, h, sigma);
    }

    canvas
}

fn composite_filled_outline<R: Rng>(
    glyph_mask: &[f32],
    size: usize,
    scale: usize,
    rng: &mut R,
) -> Vec<f32> {
    let dim = size * scale;
    let dilate_px = (rng.gen_range(0.75_f32..=1.5_f32) * scale as f32)
        .round()
        .max(1.0) as usize;
    let outline_mask = max_filter(glyph_mask, dim, dim, dilate_px);

    let bg_lum = rng.gen_range(65.0_f32..=145.0_f32);
    let outline_lum = rng.gen_range(0.0_f32..=35.0_f32);
    let outline_alpha = rng.gen_range(0.85_f32..=1.0_f32);
    let fill_lum = rng.gen_range(225.0_f32..=255.0_f32);

    let mut comp = vec![bg_lum; dim * dim];
    for i in 0..comp.len() {
        let oa = (outline_mask[i] / 255.0) * outline_alpha;
        let ga = glyph_mask[i] / 255.0;
        let c = bg_lum * (1.0 - oa) + outline_lum * oa;
        comp[i] = c * (1.0 - ga) + fill_lum * ga;
    }

    downsample_lanczos(&comp, size, size, scale)
}

fn crop_or_gradient_scene<R: Rng>(
    backgrounds: &[Arc<GrayBackground>],
    w: usize,
    h: usize,
    rng: &mut R,
) -> Vec<f32> {
    if !backgrounds.is_empty() {
        let bg = &backgrounds[rng.gen_range(0..backgrounds.len())];
        if bg.width >= w && bg.height >= h {
            let x0 = if bg.width > w {
                rng.gen_range(0..=(bg.width - w))
            } else {
                0
            };
            let y0 = if bg.height > h {
                rng.gen_range(0..=(bg.height - h))
            } else {
                0
            };
            let mut crop = vec![0.0f32; w * h];
            for y in 0..h {
                let srow = (y0 + y) * bg.width + x0;
                let drow = y * w;
                for x in 0..w {
                    crop[drow + x] = bg.pixels[srow + x] as f32;
                }
            }
            return crop;
        } else if bg.width > 0 && bg.height > 0 {
            let f32_pixels: Vec<f32> = bg.pixels.iter().map(|&v| v as f32).collect();
            return resize_bilinear(&f32_pixels, bg.width, bg.height, w, h);
        }
    }

    // Synthetic linear gradient fallback
    let scene_lum = rng.gen_range(45.0_f32..=140.0_f32);
    let grad_amp = rng.gen_range(15.0_f32..=45.0_f32);
    let theta = rng.gen_range(0.0_f32..std::f32::consts::TAU);
    let cos_t = theta.cos();
    let sin_t = theta.sin();
    let inv_w = 1.0 / (w.saturating_sub(1).max(1) as f32);
    let inv_h = 1.0 / (h.saturating_sub(1).max(1) as f32);

    let mut scene = vec![0.0f32; w * h];
    for y in 0..h {
        let yy = y as f32 * inv_h - 0.5;
        let row = y * w;
        for x in 0..w {
            let xx = x as f32 * inv_w - 0.5;
            let proj = xx * cos_t + yy * sin_t;
            scene[row + x] = (scene_lum + grad_amp * proj).clamp(0.0, 255.0);
        }
    }
    scene
}

fn composite_vn<R: Rng>(
    glyph_mask: &[f32],
    size: usize,
    scale: usize,
    backgrounds: &[Arc<GrayBackground>],
    vn_heavy: bool,
    rng: &mut R,
) -> Vec<u8> {
    let dim = size * scale;
    let pastel_panel = vn_heavy && rng.gen::<f32>() < 0.45;

    // 1. Translucent VN dialog-box overlay over real anime background crop or gradient fallback.
    let scene = crop_or_gradient_scene(backgrounds, dim, dim, rng);
    let (box_lum, box_alpha) = if pastel_panel {
        // Pastel sakura / cream / sky dialog box (bright translucent panel)
        (
            rng.gen_range(205.0_f32..=248.0_f32),
            rng.gen_range(0.65_f32..=0.88_f32),
        )
    } else {
        // Dark translucent dialog box
        (
            rng.gen_range(12.0_f32..=50.0_f32),
            rng.gen_range(0.55_f32..=0.80_f32),
        )
    };
    let mut comp = vec![0.0f32; dim * dim];
    for i in 0..comp.len() {
        comp[i] = scene[i] * (1.0 - box_alpha) + box_lum * box_alpha;
    }

    // 2. Blurred Gaussian texture (sigma 3-9, blur 0.5-1.5 output px).
    let tex_sigma = rng.gen_range(3.0_f32..=9.0_f32);
    let tex_blur = rng.gen_range(0.5_f32..=1.5_f32) * scale as f32;
    let mut noise = vec![0.0f32; dim * dim];
    for v in &mut noise {
        *v = sample_normal(rng) * tex_sigma;
    }
    let noise_blurred = gaussian_blur(&noise, dim, dim, tex_blur);
    for i in 0..comp.len() {
        comp[i] = (comp[i] + noise_blurred[i]).clamp(0.0, 255.0);
    }

    // 3. Soft drop shadow: offset (+1..+2.5, +1..+2.5) output px, blur 0.6-1.4 output px.
    let dx = (rng.gen_range(1.0_f32..=2.5_f32) * scale as f32).round() as usize;
    let dy = (rng.gen_range(1.0_f32..=2.5_f32) * scale as f32).round() as usize;
    let shadow_alpha = if pastel_panel {
        rng.gen_range(0.20_f32..=0.50_f32)
    } else {
        rng.gen_range(0.40_f32..=0.75_f32)
    };
    let shadow_sigma = rng.gen_range(0.6_f32..=1.4_f32) * scale as f32;
    let mut shadow_canvas = vec![0.0f32; dim * dim];
    for y in 0..dim.saturating_sub(dy) {
        let srow = y * dim;
        let drow = (y + dy) * dim + dx;
        let len = dim.saturating_sub(dx);
        shadow_canvas[drow..drow + len].copy_from_slice(&glyph_mask[srow..srow + len]);
    }
    let shadow_blurred = gaussian_blur(&shadow_canvas, dim, dim, shadow_sigma);
    if pastel_panel {
        let shadow_lum = rng.gen_range(90.0_f32..=170.0_f32);
        for i in 0..comp.len() {
            let sa = (shadow_blurred[i] / 255.0) * shadow_alpha;
            comp[i] = comp[i] * (1.0 - sa) + shadow_lum * sa;
        }
    } else {
        for i in 0..comp.len() {
            let sa = (shadow_blurred[i] / 255.0) * shadow_alpha;
            comp[i] *= 1.0 - sa;
        }
    }

    // 4. External outline & 5. Glyph fill.
    let fill_lum = if pastel_panel {
        // Optional subtle light halo outline (50% prob) + dark ink fill (brown/navy/charcoal).
        if rng.gen::<f32>() < 0.50 {
            let dilate_px = (rng.gen_range(0.6_f32..=1.2_f32) * scale as f32)
                .round()
                .max(1.0) as usize;
            let outline_mask = max_filter(glyph_mask, dim, dim, dilate_px);
            let outline_lum = rng.gen_range(235.0_f32..=255.0_f32);
            let outline_alpha = rng.gen_range(0.65_f32..=0.95_f32);
            for i in 0..comp.len() {
                let oa = (outline_mask[i] / 255.0) * outline_alpha;
                comp[i] = comp[i] * (1.0 - oa) + outline_lum * oa;
            }
        }
        let fill_lum = rng.gen_range(10.0_f32..=75.0_f32);
        for i in 0..comp.len() {
            let ga = glyph_mask[i] / 255.0;
            comp[i] = comp[i] * (1.0 - ga) + fill_lum * ga;
        }
        fill_lum
    } else {
        // Dark external outline: always on in default mode, optional (55% prob) in vn_heavy
        // so the model also sees thin-stroke white-on-dark-panel glyphs (lowres_crop has stroke_w=0).
        if !vn_heavy || rng.gen::<f32>() < 0.55 {
            let dilate_px = (rng.gen_range(0.75_f32..=1.5_f32) * scale as f32)
                .round()
                .max(1.0) as usize;
            let outline_mask = max_filter(glyph_mask, dim, dim, dilate_px);
            let outline_lum = rng.gen_range(0.0_f32..=30.0_f32);
            let outline_alpha = rng.gen_range(0.85_f32..=1.0_f32);
            for i in 0..comp.len() {
                let oa = (outline_mask[i] / 255.0) * outline_alpha;
                comp[i] = comp[i] * (1.0 - oa) + outline_lum * oa;
            }
        }

        // Bright glyph fill: 70% white (235-255), 30% colored-luma (185-234).
        let fill_lum = if rng.gen::<f32>() < 0.70 {
            rng.gen_range(235.0_f32..=255.0_f32)
        } else {
            rng.gen_range(185.0_f32..=234.0_f32)
        };
        for i in 0..comp.len() {
            let ga = glyph_mask[i] / 255.0;
            comp[i] = comp[i] * (1.0 - ga) + fill_lum * ga;
        }
        fill_lum
    };

    // 5b. Optional faint 1-2px neighbor-glyph edge bleed on left/right border (vn_heavy, p=0.25).
    if vn_heavy && rng.gen::<f32>() < 0.25 {
        let side = rng.gen_range(0..3); // 0 = left, 1 = right, 2 = both
        let border_w = rng.gen_range(1usize..=2) * scale;
        let alpha = rng.gen_range(0.18_f32..=0.45_f32);
        let y0 = rng.gen_range((dim / 6)..(dim / 2));
        let y1 = rng.gen_range((dim / 2)..((dim * 5) / 6).max(dim / 2 + 1));
        for y in y0..y1 {
            let row = y * dim;
            if side == 0 || side == 2 {
                for x in 0..border_w.min(dim) {
                    let falloff = 1.0 - (x as f32 / border_w as f32) * 0.5;
                    let a = alpha * falloff;
                    comp[row + x] = comp[row + x] * (1.0 - a) + fill_lum * a;
                }
            }
            if side == 1 || side == 2 {
                for dx in 0..border_w.min(dim) {
                    let x = dim - 1 - dx;
                    let falloff = 1.0 - (dx as f32 / border_w as f32) * 0.5;
                    let a = alpha * falloff;
                    comp[row + x] = comp[row + x] * (1.0 - a) + fill_lum * a;
                }
            }
        }
    }

    // 6. Optional final blur (25% prob, sigma 0.2-0.5 output px).
    if rng.gen::<f32>() < 0.25 {
        let final_sigma = rng.gen_range(0.2_f32..=0.5_f32) * scale as f32;
        comp = gaussian_blur(&comp, dim, dim, final_sigma);
    }

    let down = downsample_lanczos(&comp, size, size, scale);
    float_to_u8(&down)
}

fn apply_crop_shift<R: Rng>(
    img: &[u8],
    size: usize,
    max_px: i32,
    rng: &mut R,
) -> Vec<u8> {
    let mut dx = rng.gen_range(-max_px..=max_px);
    let mut dy = rng.gen_range(-max_px..=max_px);
    if dx == 0 && dy == 0 {
        if rng.gen::<bool>() {
            dx = if rng.gen::<bool>() { 1 } else { -1 };
        } else {
            dy = if rng.gen::<bool>() { 1 } else { -1 };
        }
    }
    let s = size as i32;
    let mut shifted = vec![0u8; size * size];
    for y in 0..s {
        let sy = (y - dy).clamp(0, s - 1) as usize;
        for x in 0..s {
            let sx = (x - dx).clamp(0, s - 1) as usize;
            shifted[y as usize * size + x as usize] = img[sy * size + sx];
        }
    }
    shifted
}

fn apply_post_degradations<R: Rng>(
    mut out: Vec<u8>,
    size: usize,
    cfg: &AugmentConfig,
    rng: &mut R,
) -> (Vec<u8>, bool) {
    let mut degraded = false;
    let mut jpeg_done = false;
    if cfg.crop_shift_p > 0.0 && cfg.crop_shift_max_px > 0 && rng.gen::<f32>() < cfg.crop_shift_p {
        out = apply_crop_shift(&out, size, cfg.crop_shift_max_px, rng);
        degraded = true;
    }
    if cfg.lowres_p > 0.0 && rng.gen::<f32>() < cfg.lowres_p {
        degraded = true;
        let lo = cfg.lowres_min_px.min(cfg.lowres_max_px).max(1);
        let hi = cfg.lowres_min_px.max(cfg.lowres_max_px).max(lo);
        let small = rng.gen_range(lo..=hi);
        let as_f32: Vec<f32> = out.iter().map(|&v| v as f32).collect();
        let down = if rng.gen::<f32>() < 0.5 {
            resize_area(&as_f32, size, size, small, small)
        } else {
            resize_bilinear(&as_f32, size, size, small, small)
        };
        let mut down_u8 = float_to_u8(&down);
        // Apply JPEG at the low-res scale before upscaling (matches real low-res VN crops
        // where 8x8 DCT blocks are half a character wide before 32x32 Lanczos3 upscale).
        if cfg.jpeg_p > 0.0 && rng.gen::<f32>() < cfg.jpeg_p {
            let q_lo = cfg.jpeg_quality_min.min(cfg.jpeg_quality_max).max(1);
            let q_hi = cfg.jpeg_quality_min.max(cfg.jpeg_quality_max).min(95).max(q_lo);
            let quality = rng.gen_range(q_lo..=q_hi);
            down_u8 = jpeg_roundtrip(&down_u8, small as u32, small as u32, quality);
            jpeg_done = true;
        }
        let down_img = GrayImage::from_raw(small as u32, small as u32, down_u8)
            .expect("lowres down_img size mismatch");
        let up_filter = match rng.gen_range(0..3) {
            0 => FilterType::Lanczos3,
            1 => FilterType::CatmullRom,
            _ => FilterType::Triangle,
        };
        let up = image::imageops::resize(&down_img, size as u32, size as u32, up_filter);
        out = up.into_raw();
    }

    if !jpeg_done && cfg.jpeg_p > 0.0 && rng.gen::<f32>() < cfg.jpeg_p {
        degraded = true;
        let q_lo = cfg.jpeg_quality_min.min(cfg.jpeg_quality_max).max(1);
        let q_hi = cfg.jpeg_quality_min.max(cfg.jpeg_quality_max).min(95).max(q_lo);
        let quality = rng.gen_range(q_lo..=q_hi);
        out = jpeg_roundtrip(&out, size as u32, size as u32, quality);
    }

    (out, degraded)
}

#[inline]
fn float_to_u8(buf: &[f32]) -> Vec<u8> {
    buf.iter()
        .map(|&v| v.round_ties_even().clamp(0.0, 255.0) as u8)
        .collect()
}

/// Render a single glyph using an explicit `VnProfile`, returning `(pixels, is_vn_hard)`.
pub fn render_glyph_u8_with_profile<R: Rng>(
    ch: char,
    font: &FontVec,
    cfg: &AugmentConfig,
    backgrounds: &[Arc<GrayBackground>],
    vertical: bool,
    profile: VnProfile,
    rng: &mut R,
) -> (Vec<u8>, bool) {
    let size = cfg.size;
    let (canvas, scale) = render_em_framed(ch, font, size, cfg.jitter_px, vertical, rng);
    let dim = size * scale;

    match profile {
        VnProfile::VnComposite => {
            let out = composite_vn(&canvas, size, scale, backgrounds, cfg.vn_heavy, rng);
            let post_cfg = if cfg.vn_heavy {
                AugmentConfig {
                    lowres_p: 0.55,
                    lowres_min_px: 12,
                    lowres_max_px: 18,
                    jpeg_p: 0.45,
                    jpeg_quality_min: 30,
                    jpeg_quality_max: 75,
                    ..cfg.clone()
                }
            } else {
                cfg.clone()
            };
            let (out, _) = apply_post_degradations(out, size, &post_cfg, rng);
            (out, true)
        }
        VnProfile::CleanBow => {
            let down = downsample_lanczos(&canvas, size, size, scale);
            let out = float_to_u8(&down).into_iter().map(|v| 255 - v).collect();
            (out, false)
        }
        VnProfile::CleanWob => {
            let down = downsample_lanczos(&canvas, size, size, scale);
            (float_to_u8(&down), false)
        }
        VnProfile::MildBow | VnProfile::MildWob => {
            let canvas = apply_mild_ops(canvas, dim, dim, cfg, rng);
            let mut arr = if cfg.outline_p > 0.0 && rng.gen::<f32>() < cfg.outline_p {
                composite_filled_outline(&canvas, size, scale, rng)
            } else {
                let mut down = downsample_lanczos(&canvas, size, size, scale);
                let low_contrast = cfg.vn_heavy && rng.gen::<f32>() < 0.35;
                if low_contrast {
                    let (bg_lum, fg_lum) = if profile == VnProfile::MildBow {
                        let bg = rng.gen_range(195.0_f32..=248.0_f32);
                        let fg = rng.gen_range(55.0_f32..=(bg - 38.0).clamp(55.0, 168.0));
                        (bg, fg)
                    } else {
                        let bg = rng.gen_range(24.0_f32..=76.0_f32);
                        let fg = rng.gen_range((bg + 38.0).clamp(98.0, 210.0)..=210.0);
                        (bg, fg)
                    };
                    for v in &mut down {
                        let alpha = (*v / 255.0).clamp(0.0, 1.0);
                        *v = bg_lum * (1.0 - alpha) + fg_lum * alpha;
                    }
                } else if profile == VnProfile::MildBow {
                    for v in &mut down {
                        *v = 255.0 - *v;
                    }
                }
                down
            };
            if cfg.noise_std > 0.0 {
                for v in &mut arr {
                    *v += sample_normal(rng) * cfg.noise_std;
                }
            }
            let out = float_to_u8(&arr);
            apply_post_degradations(out, size, cfg, rng)
        }
    }
}

/// Render a single glyph to `(size * size)` `u8` pixels in `[0, 255]` along with an
/// `is_vn_hard` flag (`true` for `VnComposite` or lowres/jpeg-degraded samples).
pub fn render_glyph_u8_with_flag<R: Rng>(
    ch: char,
    font: &FontVec,
    cfg: &AugmentConfig,
    backgrounds: &[Arc<GrayBackground>],
    vertical: bool,
    rng: &mut R,
) -> (Vec<u8>, bool) {
    let profile = cfg.profile_probs.sample(rng);
    render_glyph_u8_with_profile(ch, font, cfg, backgrounds, vertical, profile, rng)
}

/// Render a single glyph to `(size * size)` `u8` pixels in `[0, 255]`.
pub fn render_glyph_u8<R: Rng>(
    ch: char,
    font: &FontVec,
    cfg: &AugmentConfig,
    backgrounds: &[Arc<GrayBackground>],
    vertical: bool,
    rng: &mut R,
) -> Vec<u8> {
    render_glyph_u8_with_flag(ch, font, cfg, backgrounds, vertical, rng).0
}

/// Render a single glyph directly to normalized `f32` pixels in `[-1.0, 1.0]`.
pub fn render_glyph_f32<R: Rng>(
    ch: char,
    font: &FontVec,
    cfg: &AugmentConfig,
    backgrounds: &[Arc<GrayBackground>],
    vertical: bool,
    rng: &mut R,
) -> Vec<f32> {
    render_glyph_u8(ch, font, cfg, backgrounds, vertical, rng)
        .into_iter()
        .map(|px| (px as f32 / 127.5) - 1.0)
        .collect()
}
