use image::codecs::jpeg::JpegEncoder;
use image::{GrayImage, ImageFormat};
use rand::Rng;
use std::collections::VecDeque;

/// Sample a standard normal value N(0, 1) using Box-Muller transform.
#[inline]
pub fn sample_normal<R: Rng>(rng: &mut R) -> f32 {
    let u1: f32 = rng.gen_range(1e-7_f32..1.0_f32);
    let u2: f32 = rng.gen_range(0.0_f32..1.0_f32);
    (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
}

/// Fast O(W*H) separable 2D max filter (morphological dilation) with square kernel `(2*radius + 1)`.
pub fn max_filter(src: &[f32], w: usize, h: usize, radius: usize) -> Vec<f32> {
    if radius == 0 || w == 0 || h == 0 {
        return src.to_vec();
    }
    let mut tmp = vec![0.0f32; w * h];
    let mut dst = vec![0.0f32; w * h];
    let mut dq: VecDeque<usize> = VecDeque::with_capacity(2 * radius + 2);

    // Horizontal pass
    for y in 0..h {
        let row = y * w;
        dq.clear();
        for x in 0..w + radius {
            if x < w {
                let val = src[row + x];
                while let Some(&back) = dq.back() {
                    if src[row + back] <= val {
                        dq.pop_back();
                    } else {
                        break;
                    }
                }
                dq.push_back(x);
            }
            if x >= radius {
                let out_x = x - radius;
                let min_idx = out_x.saturating_sub(radius);
                while let Some(&front) = dq.front() {
                    if front < min_idx {
                        dq.pop_front();
                    } else {
                        break;
                    }
                }
                tmp[row + out_x] = src[row + dq[0]];
            }
        }
    }

    // Vertical pass
    for x in 0..w {
        dq.clear();
        for y in 0..h + radius {
            if y < h {
                let val = tmp[y * w + x];
                while let Some(&back) = dq.back() {
                    if tmp[back * w + x] <= val {
                        dq.pop_back();
                    } else {
                        break;
                    }
                }
                dq.push_back(y);
            }
            if y >= radius {
                let out_y = y - radius;
                let min_idx = out_y.saturating_sub(radius);
                while let Some(&front) = dq.front() {
                    if front < min_idx {
                        dq.pop_front();
                    } else {
                        break;
                    }
                }
                dst[out_y * w + x] = tmp[dq[0] * w + x];
            }
        }
    }

    dst
}

/// Fast O(W*H) separable 2D min filter (morphological erosion) with square kernel `(2*radius + 1)`.
pub fn min_filter(src: &[f32], w: usize, h: usize, radius: usize) -> Vec<f32> {
    if radius == 0 || w == 0 || h == 0 {
        return src.to_vec();
    }
    let mut tmp = vec![0.0f32; w * h];
    let mut dst = vec![0.0f32; w * h];
    let mut dq: VecDeque<usize> = VecDeque::with_capacity(2 * radius + 2);

    // Horizontal pass
    for y in 0..h {
        let row = y * w;
        dq.clear();
        for x in 0..w + radius {
            if x < w {
                let val = src[row + x];
                while let Some(&back) = dq.back() {
                    if src[row + back] >= val {
                        dq.pop_back();
                    } else {
                        break;
                    }
                }
                dq.push_back(x);
            }
            if x >= radius {
                let out_x = x - radius;
                let min_idx = out_x.saturating_sub(radius);
                while let Some(&front) = dq.front() {
                    if front < min_idx {
                        dq.pop_front();
                    } else {
                        break;
                    }
                }
                tmp[row + out_x] = src[row + dq[0]];
            }
        }
    }

    // Vertical pass
    for x in 0..w {
        dq.clear();
        for y in 0..h + radius {
            if y < h {
                let val = tmp[y * w + x];
                while let Some(&back) = dq.back() {
                    if tmp[back * w + x] >= val {
                        dq.pop_back();
                    } else {
                        break;
                    }
                }
                dq.push_back(y);
            }
            if y >= radius {
                let out_y = y - radius;
                let min_idx = out_y.saturating_sub(radius);
                while let Some(&front) = dq.front() {
                    if front < min_idx {
                        dq.pop_front();
                    } else {
                        break;
                    }
                }
                dst[out_y * w + x] = tmp[dq[0] * w + x];
            }
        }
    }

    dst
}

/// Separable Gaussian blur with edge clamping.
pub fn gaussian_blur(src: &[f32], w: usize, h: usize, sigma: f32) -> Vec<f32> {
    if sigma <= 0.05 || w == 0 || h == 0 {
        return src.to_vec();
    }
    let radius = (sigma * 3.0).ceil() as isize;
    let mut kernel = Vec::with_capacity((2 * radius + 1) as usize);
    let inv_2s2 = 1.0 / (2.0 * sigma * sigma);
    let mut sum = 0.0f32;
    for k in -radius..=radius {
        let v = (-(k * k) as f32 * inv_2s2).exp();
        kernel.push(v);
        sum += v;
    }
    let inv_sum = 1.0 / sum;
    for v in &mut kernel {
        *v *= inv_sum;
    }

    let mut tmp = vec![0.0f32; w * h];
    let mut dst = vec![0.0f32; w * h];
    let wi = w as isize;
    let hi = h as isize;

    // Horizontal pass
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let xi = x as isize;
            let mut acc = 0.0f32;
            for (ki, &kv) in kernel.iter().enumerate() {
                let sx = (xi + ki as isize - radius).clamp(0, wi - 1) as usize;
                acc += src[row + sx] * kv;
            }
            tmp[row + x] = acc;
        }
    }

    // Vertical pass
    for y in 0..h {
        let yi = y as isize;
        let row = y * w;
        for x in 0..w {
            let mut acc = 0.0f32;
            for (ki, &kv) in kernel.iter().enumerate() {
                let sy = (yi + ki as isize - radius).clamp(0, hi - 1) as usize;
                acc += tmp[sy * w + x] * kv;
            }
            dst[row + x] = acc;
        }
    }

    dst
}

/// Rotate grayscale image around its center using bilinear interpolation and `fill` outside bounds.
pub fn rotate_bilinear(src: &[f32], w: usize, h: usize, angle_deg: f32, fill: f32) -> Vec<f32> {
    if angle_deg.abs() < 1e-4 || w == 0 || h == 0 {
        return src.to_vec();
    }
    let rad = angle_deg.to_radians();
    let cos_a = rad.cos();
    let sin_a = rad.sin();
    let cx = (w as f32 - 1.0) * 0.5;
    let cy = (h as f32 - 1.0) * 0.5;

    let mut dst = vec![fill; w * h];
    for y in 0..h {
        let dy = y as f32 - cy;
        let row = y * w;
        for x in 0..w {
            let dx = x as f32 - cx;
            // Inverse mapping (matches PIL counter-clockwise positive angle)
            let sx = dx * cos_a - dy * sin_a + cx;
            let sy = dx * sin_a + dy * cos_a + cy;
            if sx >= 0.0 && sy >= 0.0 && sx <= (w - 1) as f32 && sy <= (h - 1) as f32 {
                let x0 = sx.floor() as usize;
                let y0 = sy.floor() as usize;
                let x1 = (x0 + 1).min(w - 1);
                let y1 = (y0 + 1).min(h - 1);
                let fx = sx - x0 as f32;
                let fy = sy - y0 as f32;
                let v00 = src[y0 * w + x0];
                let v10 = src[y0 * w + x1];
                let v01 = src[y1 * w + x0];
                let v11 = src[y1 * w + x1];
                let top = v00 + (v10 - v00) * fx;
                let bot = v01 + (v11 - v01) * fx;
                dst[row + x] = top + (bot - top) * fy;
            }
        }
    }
    dst
}

/// Area-average downsample for exact integer factor (e.g. 4x -> 1x).
pub fn downsample_box_factor(src: &[f32], dst_w: usize, dst_h: usize, scale: usize) -> Vec<f32> {
    if scale <= 1 {
        return src.to_vec();
    }
    let src_w = dst_w * scale;
    let inv = 1.0 / ((scale * scale) as f32);
    let mut dst = vec![0.0f32; dst_w * dst_h];
    for y in 0..dst_h {
        let sy0 = y * scale;
        let out_row = y * dst_w;
        for x in 0..dst_w {
            let sx0 = x * scale;
            let mut sum = 0.0f32;
            for dy in 0..scale {
                let srow = (sy0 + dy) * src_w + sx0;
                for dx in 0..scale {
                    sum += src[srow + dx];
                }
            }
            dst[out_row + x] = sum * inv;
        }
    }
    dst
}

/// Lanczos3 downsample for integer factor (e.g. 4x -> 1x), matching Pillow `Image.LANCZOS`.
pub fn downsample_lanczos(src: &[f32], dst_w: usize, dst_h: usize, scale: usize) -> Vec<f32> {
    if scale <= 1 {
        return src.to_vec();
    }
    let src_w = (dst_w * scale) as u32;
    let src_h = (dst_h * scale) as u32;
    let raw: Vec<u8> = src
        .iter()
        .map(|&v| v.round_ties_even().clamp(0.0, 255.0) as u8)
        .collect();
    let img =
        GrayImage::from_raw(src_w, src_h, raw).expect("downsample_lanczos buffer size mismatch");
    let resized = image::imageops::resize(
        &img,
        dst_w as u32,
        dst_h as u32,
        image::imageops::FilterType::Lanczos3,
    );
    resized.into_raw().into_iter().map(|v| v as f32).collect()
}

/// General bilinear resize from `(src_w, src_h)` to `(dst_w, dst_h)`.
pub fn resize_bilinear(src: &[f32], src_w: usize, src_h: usize, dst_w: usize, dst_h: usize) -> Vec<f32> {
    if src_w == dst_w && src_h == dst_h {
        return src.to_vec();
    }
    let mut dst = vec![0.0f32; dst_w * dst_h];
    let scale_x = src_w as f32 / dst_w as f32;
    let scale_y = src_h as f32 / dst_h as f32;

    for y in 0..dst_h {
        let sy = ((y as f32 + 0.5) * scale_y - 0.5).clamp(0.0, (src_h - 1) as f32);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(src_h - 1);
        let fy = sy - y0 as f32;
        let out_row = y * dst_w;
        for x in 0..dst_w {
            let sx = ((x as f32 + 0.5) * scale_x - 0.5).clamp(0.0, (src_w - 1) as f32);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(src_w - 1);
            let fx = sx - x0 as f32;
            let v00 = src[y0 * src_w + x0];
            let v10 = src[y0 * src_w + x1];
            let v01 = src[y1 * src_w + x0];
            let v11 = src[y1 * src_w + x1];
            let top = v00 + (v10 - v00) * fx;
            let bot = v01 + (v11 - v01) * fx;
            dst[out_row + x] = top + (bot - top) * fy;
        }
    }
    dst
}

/// Box-area downsample from `(src_w, src_h)` to smaller `(dst_w, dst_h)`.
pub fn resize_area(src: &[f32], src_w: usize, src_h: usize, dst_w: usize, dst_h: usize) -> Vec<f32> {
    if src_w == dst_w && src_h == dst_h {
        return src.to_vec();
    }
    let mut dst = vec![0.0f32; dst_w * dst_h];
    let scale_x = src_w as f32 / dst_w as f32;
    let scale_y = src_h as f32 / dst_h as f32;

    for y in 0..dst_h {
        let y0 = (y as f32 * scale_y).floor() as usize;
        let y1 = (((y + 1) as f32 * scale_y).ceil() as usize).min(src_h).max(y0 + 1);
        let out_row = y * dst_w;
        for x in 0..dst_w {
            let x0 = (x as f32 * scale_x).floor() as usize;
            let x1 = (((x + 1) as f32 * scale_x).ceil() as usize).min(src_w).max(x0 + 1);
            let mut sum = 0.0f32;
            let mut count = 0usize;
            for sy in y0..y1 {
                let srow = sy * src_w;
                for sx in x0..x1 {
                    sum += src[srow + sx];
                    count += 1;
                }
            }
            dst[out_row + x] = sum / (count.max(1) as f32);
        }
    }
    dst
}

/// In-memory JPEG encode/decode round-trip on a grayscale `u8` buffer.
pub fn jpeg_roundtrip(buf: &[u8], w: u32, h: u32, quality: u8) -> Vec<u8> {
    let mut encoded = Vec::with_capacity((w * h) as usize);
    let mut encoder = JpegEncoder::new_with_quality(&mut encoded, quality);
    if encoder
        .encode(buf, w, h, image::ExtendedColorType::L8)
        .is_err()
    {
        return buf.to_vec();
    }
    match image::load_from_memory_with_format(&encoded, ImageFormat::Jpeg) {
        Ok(img) => {
            let gray: GrayImage = img.to_luma8();
            gray.into_raw()
        }
        Err(_) => buf.to_vec(),
    }
}
