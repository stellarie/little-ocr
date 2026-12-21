use std::collections::VecDeque;

#[derive(Debug, Clone, PartialEq)]
pub struct DetectedLineRegion {
    pub bbox_xyxy: [i32; 4],
    pub center_xy: [f32; 2],
    pub angle_rad: f32,
    pub angle_deg: f32,
    pub is_vertical: bool,
    pub deskew_deg: f32,
    pub score: f32,
    pub area_px: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct ExtractOptions {
    pub kernel_thresh: f32,
    pub mask_thresh: f32,
    pub min_area: usize,
    pub min_box_side: i32,
    pub max_aspect_ratio: f32,
    pub expand_scale: f32,
}

impl Default for ExtractOptions {
    fn default() -> Self {
        Self {
            kernel_thresh: 0.5,
            mask_thresh: 0.5,
            min_area: 4,
            min_box_side: 2,
            max_aspect_ratio: 40.0,
            expand_scale: 1.8,
        }
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x.clamp(-60.0, 60.0)).exp())
}

/// Decode `(cos(2*theta), sin(2*theta))` to `(angle_rad in [-pi/2, pi/2], is_vertical)`.
pub fn decode_orientation(cos_2t: f32, sin_2t: f32) -> (f32, bool) {
    let angle_rad = 0.5 * sin_2t.atan2(cos_2t);
    let is_vertical = cos_2t < 0.0;
    (angle_rad, is_vertical)
}

fn compute_deskew_deg(angle_deg: f32, is_vertical: bool) -> f32 {
    if !is_vertical {
        return -angle_deg;
    }
    let wrapped = (90.0 - angle_deg + 90.0).rem_euclid(180.0) - 90.0;
    if wrapped == -90.0 {
        0.0
    } else {
        wrapped
    }
}

fn connected_components_4(binary: &[bool], h: usize, w: usize) -> (Vec<i32>, usize) {
    let mut labels = vec![0i32; h * w];
    let mut next_label = 0usize;
    let mut queue = VecDeque::new();

    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            if !binary[idx] || labels[idx] != 0 {
                continue;
            }
            next_label += 1;
            let lbl = next_label as i32;
            labels[idx] = lbl;
            queue.push_back((y, x));
            while let Some((cy, cx)) = queue.pop_front() {
                if cy > 0 {
                    let ni = (cy - 1) * w + cx;
                    if binary[ni] && labels[ni] == 0 {
                        labels[ni] = lbl;
                        queue.push_back((cy - 1, cx));
                    }
                }
                if cy + 1 < h {
                    let ni = (cy + 1) * w + cx;
                    if binary[ni] && labels[ni] == 0 {
                        labels[ni] = lbl;
                        queue.push_back((cy + 1, cx));
                    }
                }
                if cx > 0 {
                    let ni = cy * w + (cx - 1);
                    if binary[ni] && labels[ni] == 0 {
                        labels[ni] = lbl;
                        queue.push_back((cy, cx - 1));
                    }
                }
                if cx + 1 < w {
                    let ni = cy * w + (cx + 1);
                    if binary[ni] && labels[ni] == 0 {
                        labels[ni] = lbl;
                        queue.push_back((cy, cx + 1));
                    }
                }
            }
        }
    }
    (labels, next_label)
}

fn estimate_kernel_thickness(pixels: &[(usize, usize)]) -> f64 {
    if pixels.len() <= 1 {
        return 1.0;
    }
    let n = pixels.len() as f64;
    let mut mean_y = 0.0f64;
    let mut mean_x = 0.0f64;
    for &(y, x) in pixels {
        mean_y += y as f64;
        mean_x += x as f64;
    }
    mean_y /= n;
    mean_x /= n;

    let mut cxx = 0.0f64;
    let mut cyy = 0.0f64;
    let mut cxy = 0.0f64;
    for &(y, x) in pixels {
        let dy = y as f64 - mean_y;
        let dx = x as f64 - mean_x;
        cxx += dx * dx;
        cyy += dy * dy;
        cxy += dx * dy;
    }
    cxx /= n;
    cyy /= n;
    cxy /= n;

    let disc = ((cxx - cyy) * (cxx - cyy) + 4.0 * cxy * cxy).max(0.0).sqrt();
    let lam_min = (0.5 * ((cxx + cyy) - disc)).max(0.0);
    (12.0 * lam_min).sqrt().max(1.0)
}

/// Extract oriented text line regions from `[4, H, W]` detector logits.
pub fn extract_lines(
    pred_4ch: &[f32],
    h: usize,
    w: usize,
    out_stride: usize,
    opts: &ExtractOptions,
) -> Vec<DetectedLineRegion> {
    let hw = h * w;
    if hw == 0 || pred_4ch.len() < 4 * hw {
        return Vec::new();
    }

    let text_logits = &pred_4ch[0..hw];
    let kernel_logits = &pred_4ch[hw..2 * hw];
    let cos_map = &pred_4ch[2 * hw..3 * hw];
    let sin_map = &pred_4ch[3 * hw..4 * hw];

    let mut kernel_prob = vec![0.0f32; hw];
    let mut kernel_bin = vec![false; hw];
    let mut mask_bin = vec![false; hw];
    for i in 0..hw {
        let tp = sigmoid(text_logits[i]);
        let kp = sigmoid(kernel_logits[i]);
        kernel_prob[i] = kp;
        kernel_bin[i] = kp > opts.kernel_thresh;
        mask_bin[i] = tp > opts.mask_thresh;
    }

    let (raw_labels, num_labels) = connected_components_4(&kernel_bin, h, w);
    if num_labels == 0 {
        return Vec::new();
    }

    // Group kernel pixels by component ID.
    let mut comp_pixels: Vec<Vec<(usize, usize)>> = vec![Vec::new(); num_labels + 1];
    for y in 0..h {
        for x in 0..w {
            let lbl = raw_labels[y * w + x];
            if lbl > 0 {
                comp_pixels[lbl as usize].push((y, x));
            }
        }
    }

    // Filter components by min_area and prepare bounded multi-source BFS.
    let mut expanded = vec![0i32; hw];
    let mut max_dist_by_label = vec![0usize; num_labels + 1];
    let mut valid_ids = Vec::new();
    let mut queue: VecDeque<(usize, usize, i32, usize)> = VecDeque::new();

    for lbl in 1..=num_labels {
        let pixels = &comp_pixels[lbl];
        if pixels.len() < opts.min_area {
            continue;
        }
        valid_ids.push(lbl);
        let thickness = estimate_kernel_thickness(pixels);
        let max_dist = ((opts.expand_scale as f64 * thickness).round() as usize).max(2);
        max_dist_by_label[lbl] = max_dist;
        for &(y, x) in pixels {
            expanded[y * w + x] = lbl as i32;
            queue.push_back((y, x, lbl as i32, 0));
        }
    }

    if valid_ids.is_empty() {
        return Vec::new();
    }

    // Bounded multi-source 4-connected BFS into mask_bin.
    while let Some((cy, cx, lbl, dist)) = queue.pop_front() {
        if dist >= max_dist_by_label[lbl as usize] {
            continue;
        }
        let ndist = dist + 1;
        if cy > 0 {
            let ni = (cy - 1) * w + cx;
            if mask_bin[ni] && expanded[ni] == 0 {
                expanded[ni] = lbl;
                queue.push_back((cy - 1, cx, lbl, ndist));
            }
        }
        if cy + 1 < h {
            let ni = (cy + 1) * w + cx;
            if mask_bin[ni] && expanded[ni] == 0 {
                expanded[ni] = lbl;
                queue.push_back((cy + 1, cx, lbl, ndist));
            }
        }
        if cx > 0 {
            let ni = cy * w + (cx - 1);
            if mask_bin[ni] && expanded[ni] == 0 {
                expanded[ni] = lbl;
                queue.push_back((cy, cx - 1, lbl, ndist));
            }
        }
        if cx + 1 < w {
            let ni = cy * w + (cx + 1);
            if mask_bin[ni] && expanded[ni] == 0 {
                expanded[ni] = lbl;
                queue.push_back((cy, cx + 1, lbl, ndist));
            }
        }
    }

    // Aggregate expanded bounding boxes and pixel counts per valid label.
    let mut min_x = vec![usize::MAX; num_labels + 1];
    let mut min_y = vec![usize::MAX; num_labels + 1];
    let mut max_x = vec![0usize; num_labels + 1];
    let mut max_y = vec![0usize; num_labels + 1];
    let mut exp_count = vec![0usize; num_labels + 1];

    for y in 0..h {
        for x in 0..w {
            let lbl = expanded[y * w + x];
            if lbl > 0 {
                let u = lbl as usize;
                min_x[u] = min_x[u].min(x);
                min_y[u] = min_y[u].min(y);
                max_x[u] = max_x[u].max(x);
                max_y[u] = max_y[u].max(y);
                exp_count[u] += 1;
            }
        }
    }

    let stride = out_stride as i32;
    let min_area_px = opts.min_area.max(1) * out_stride * out_stride;
    let mut regions = Vec::with_capacity(valid_ids.len());

    for lbl in valid_ids {
        if exp_count[lbl] == 0 {
            continue;
        }
        let pixels = &comp_pixels[lbl];
        let mut w_sum = 0.0f64;
        let mut cos_sum = 0.0f64;
        let mut sin_sum = 0.0f64;
        for &(y, x) in pixels {
            let idx = y * w + x;
            let kp = kernel_prob[idx] as f64;
            w_sum += kp;
            cos_sum += cos_map[idx] as f64 * kp;
            sin_sum += sin_map[idx] as f64 * kp;
        }
        let (cos_pool, sin_pool) = if w_sum <= 0.0 {
            let n = pixels.len() as f64;
            let mut cs = 0.0f64;
            let mut ss = 0.0f64;
            for &(y, x) in pixels {
                let idx = y * w + x;
                cs += cos_map[idx] as f64;
                ss += sin_map[idx] as f64;
            }
            ((cs / n) as f32, (ss / n) as f32)
        } else {
            ((cos_sum / w_sum) as f32, (sin_sum / w_sum) as f32)
        };

        let (angle_rad, is_vertical) = decode_orientation(cos_pool, sin_pool);
        let angle_deg = angle_rad.to_degrees();
        let deskew_deg = compute_deskew_deg(angle_deg, is_vertical);

        let x0 = (min_x[lbl] as i32) * stride;
        let y0 = (min_y[lbl] as i32) * stride;
        let x1 = ((max_x[lbl] + 1) as i32) * stride;
        let y1 = ((max_y[lbl] + 1) as i32) * stride;

        let bw = x1 - x0;
        let bh = y1 - y0;
        let min_side = bw.min(bh);
        let max_side = bw.max(bh);
        let area_px = exp_count[lbl] * out_stride * out_stride;

        if min_side < opts.min_box_side
            || area_px < min_area_px
            || (max_side as f32 / min_side.max(1) as f32) > opts.max_aspect_ratio
        {
            continue;
        }

        let center_xy = [0.5 * (x0 + x1) as f32, 0.5 * (y0 + y1) as f32];
        let score = (w_sum / pixels.len() as f64) as f32;

        regions.push(DetectedLineRegion {
            bbox_xyxy: [x0, y0, x1, y1],
            center_xy,
            angle_rad,
            angle_deg,
            is_vertical,
            deskew_deg,
            score,
            area_px,
        });
    }

    let n_vertical = regions.iter().filter(|r| r.is_vertical).count();
    if n_vertical * 2 > regions.len() {
        regions.sort_by(|a, b| {
            b.center_xy[0]
                .total_cmp(&a.center_xy[0])
                .then_with(|| a.center_xy[1].total_cmp(&b.center_xy[1]))
        });
    } else {
        regions.sort_by(|a, b| {
            a.center_xy[1]
                .total_cmp(&b.center_xy[1])
                .then_with(|| a.center_xy[0].total_cmp(&b.center_xy[0]))
        });
    }

    regions
}
