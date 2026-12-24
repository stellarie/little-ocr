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
            max_aspect_ratio: 80.0,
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

pub(crate) fn compute_deskew_deg(angle_deg: f32, is_vertical: bool) -> f32 {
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

    sort_reading_order(&mut regions);
    regions
}

fn sort_reading_order(regions: &mut [DetectedLineRegion]) {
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
}

#[inline]
fn box_area(b: [i32; 4]) -> f32 {
    ((b[2] - b[0]).max(0) as f32) * ((b[3] - b[1]).max(0) as f32)
}

#[inline]
fn box_inter_area(a: [i32; 4], b: [i32; 4]) -> f32 {
    let ix0 = a[0].max(b[0]);
    let iy0 = a[1].max(b[1]);
    let ix1 = a[2].min(b[2]);
    let iy1 = a[3].min(b[3]);
    ((ix1 - ix0).max(0) as f32) * ((iy1 - iy0).max(0) as f32)
}

/// Compute Intersection-over-Union (IoU) between two `[x0, y0, x1, y1]` boxes.
pub fn box_iou(a: [i32; 4], b: [i32; 4]) -> f32 {
    let inter = box_inter_area(a, b);
    if inter <= 0.0 {
        return 0.0;
    }
    let union = box_area(a) + box_area(b) - inter;
    if union <= 0.0 {
        0.0
    } else {
        inter / union
    }
}

/// Join aligned fragments.
pub fn stitch_split_lines(mut boxes: Vec<DetectedLineRegion>) -> Vec<DetectedLineRegion> {
    if boxes.len() <= 1 {
        return boxes;
    }

    fn should_stitch(a: &DetectedLineRegion, b: &DetectedLineRegion) -> bool {
        if a.is_vertical != b.is_vertical {
            return false;
        }
        let (along, across) = if a.is_vertical { (1, 0) } else { (0, 1) };
        let [a, b] = [a, b].map(|r| r.bbox_xyxy.map(i64::from));
        let thickness = |r: [i64; 4]| r[across + 2] - r[across];
        let small = thickness(a).min(thickness(b));
        let large = thickness(a).max(thickness(b));
        let overlap = |i: usize| a[i + 2].min(b[i + 2]) - a[i].max(b[i]);
        small > 0
            && large * 4 <= small * 7
            && overlap(across) * 100 >= small * 65
            && -overlap(along) * 100 <= small * 85
    }

    fn combine(a: &DetectedLineRegion, b: &DetectedLineRegion) -> DetectedLineRegion {
        let ba = a.bbox_xyxy;
        let bb = b.bbox_xyxy;
        let x0 = ba[0].min(bb[0]);
        let y0 = ba[1].min(bb[1]);
        let x1 = ba[2].max(bb[2]);
        let y1 = ba[3].max(bb[3]);
        let primary = if a.area_px >= b.area_px { a } else { b };
        let bbox_area = (x1.abs_diff(x0) as usize).saturating_mul(y1.abs_diff(y0) as usize);
        DetectedLineRegion {
            bbox_xyxy: [x0, y0, x1, y1],
            center_xy: [0.5 * (x0 as f32 + x1 as f32), 0.5 * (y0 as f32 + y1 as f32)],
            angle_rad: primary.angle_rad,
            angle_deg: primary.angle_deg,
            is_vertical: primary.is_vertical,
            deskew_deg: primary.deskew_deg,
            score: a.score.max(b.score),
            area_px: a.area_px.saturating_add(b.area_px).min(bbox_area.max(1)),
        }
    }

    loop {
        let mut merged_any = false;
        let mut i = 0;
        while i < boxes.len() {
            let mut j = i + 1;
            while j < boxes.len() {
                if should_stitch(&boxes[i], &boxes[j]) {
                    let combined = combine(&boxes[i], &boxes[j]);
                    boxes[i] = combined;
                    boxes.swap_remove(j);
                    merged_any = true;
                } else {
                    j += 1;
                }
            }
            i += 1;
        }
        if !merged_any {
            break;
        }
    }

    sort_reading_order(&mut boxes);
    boxes
}

/// Containment-based nested box deduplication (ported from GLM-OCR `layout_postprocess_utils.py`).
///
/// Drops inner fragment boxes where `inter_area / area(inner) >= contain_thresh` (recommended `0.8`),
/// unless the inner box is higher-scoring (`inner.score > outer.score + 0.05`) and distinct
/// (`iou < 0.7`).
pub fn dedup_contained_boxes(
    boxes: Vec<DetectedLineRegion>,
    contain_thresh: f32,
) -> Vec<DetectedLineRegion> {
    let n = boxes.len();
    if n <= 1 {
        return boxes;
    }

    let areas: Vec<f32> = boxes.iter().map(|b| box_area(b.bbox_xyxy)).collect();
    let mut keep = vec![true; n];

    for i in 0..n {
        if !keep[i] {
            continue;
        }
        for j in (i + 1)..n {
            if !keep[j] {
                continue;
            }
            let inter = box_inter_area(boxes[i].bbox_xyxy, boxes[j].bbox_xyxy);
            if inter <= 0.0 {
                continue;
            }
            let (inner, outer) = if areas[i] <= areas[j] { (i, j) } else { (j, i) };
            let inner_area = areas[inner];
            if inner_area <= 0.0 {
                keep[inner] = false;
                continue;
            }
            let contain_ratio = inter / inner_area;
            if contain_ratio >= contain_thresh {
                let iou = box_iou(boxes[inner].bbox_xyxy, boxes[outer].bbox_xyxy);
                let inner_higher = boxes[inner].score > boxes[outer].score + 0.05;
                if inner_higher && iou < 0.7 {
                    // Distinct, higher-scoring inner box: keep both.
                } else if boxes[inner].score > boxes[outer].score && iou >= 0.7 {
                    // Near-duplicate where inner has higher score: keep inner, drop outer.
                    keep[outer] = false;
                } else {
                    keep[inner] = false;
                }
            }
        }
    }

    let mut out: Vec<DetectedLineRegion> = boxes
        .into_iter()
        .enumerate()
        .filter_map(|(i, b)| keep[i].then_some(b))
        .collect();
    sort_reading_order(&mut out);
    out
}

/// Greedy score-ordered Non-Maximum Suppression (NMS) on `[x0, y0, x1, y1]` regions.
pub fn nms_boxes(boxes: Vec<DetectedLineRegion>, iou_thresh: f32) -> Vec<DetectedLineRegion> {
    if boxes.len() <= 1 {
        return boxes;
    }
    let mut order: Vec<usize> = (0..boxes.len()).collect();
    order.sort_by(|&a, &b| boxes[b].score.total_cmp(&boxes[a].score));

    let mut keep = vec![true; boxes.len()];
    for idx_i in 0..order.len() {
        let i = order[idx_i];
        if !keep[i] {
            continue;
        }
        for &j in &order[(idx_i + 1)..] {
            if keep[j] && box_iou(boxes[i].bbox_xyxy, boxes[j].bbox_xyxy) >= iou_thresh {
                keep[j] = false;
            }
        }
    }

    let mut out: Vec<DetectedLineRegion> = boxes
        .into_iter()
        .enumerate()
        .filter_map(|(i, b)| keep[i].then_some(b))
        .collect();
    sort_reading_order(&mut out);
    out
}

/// Tighten a horizontal line bounding box vertically using full-resolution horizontal
/// gradient projection so boxes hug text ink tightly rather than including loose padding.
pub fn tighten_box_vertical(
    region: &mut DetectedLineRegion,
    rgb_or_gray: &[u8],
    img_w: usize,
    img_h: usize,
    channels: usize,
) {
    if region.is_vertical
        || !region.angle_rad.is_finite()
        || !(-15.0..=15.0).contains(&region.angle_deg)
        || !matches!(channels, 1 | 3)
        || img_w > i32::MAX as usize
        || img_h > i32::MAX as usize
        || img_w
            .checked_mul(img_h)
            .and_then(|n| n.checked_mul(channels))
            != Some(rgb_or_gray.len())
    {
        return;
    }
    let x0 = region.bbox_xyxy[0].clamp(0, img_w as i32) as usize;
    let y0 = region.bbox_xyxy[1].clamp(0, img_h as i32) as usize;
    let x1 = region.bbox_xyxy[2].clamp(0, img_w as i32) as usize;
    let y1 = region.bbox_xyxy[3].clamp(0, img_h as i32) as usize;
    if x1 <= x0 + 2 || y1 <= y0 + 12 {
        return;
    }
    let bw = x1 - x0;
    let bh = y1 - y0;

    let luma_at = |x: usize, y: usize| -> i32 {
        let idx = (y * img_w + x) * channels;
        if channels == 3 {
            (rgb_or_gray[idx] as i32 * 77
                + rgb_or_gray[idx + 1] as i32 * 150
                + rgb_or_gray[idx + 2] as i32 * 29)
                >> 8
        } else {
            rgb_or_gray[idx] as i32
        }
    };

    let mut row_energy = vec![0.0f32; bh];
    let inv_w = 1.0 / (bw - 1) as f32;
    let mut peak = 0.0f32;
    for (r, energy) in row_energy.iter_mut().enumerate() {
        let y = y0 + r;
        let mut prev = luma_at(x0, y);
        let mut acc = 0i64;
        for x in (x0 + 1)..x1 {
            let cur = luma_at(x, y);
            acc += i64::from((cur - prev).abs());
            prev = cur;
        }
        let e = acc as f32 * inv_w;
        *energy = e;
        if e > peak {
            peak = e;
        }
    }

    let mut sorted = row_energy.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let floor = sorted[(bh as f32 * 0.15) as usize];
    if peak - floor < 4.0 {
        return;
    }
    let thr = floor + 0.22 * (peak - floor);

    let Some(r_top) = row_energy.iter().position(|&e| e >= thr) else {
        return;
    };
    let Some(r_bot) = row_energy.iter().rposition(|&e| e >= thr) else {
        return;
    };
    if r_bot <= r_top + 4 {
        return;
    }

    let tight_h = r_bot - r_top + 1;
    let pad = (tight_h as f32 * 0.12).round().clamp(2.0, 6.0) as usize;
    let ny0 = (y0 + r_top).saturating_sub(pad).max(y0);
    let ny1 = (y0 + r_bot + 1 + pad).min(y1);
    let bbox = [x0 as i32, ny0 as i32, x1 as i32, ny1 as i32];
    if ny1 > ny0 + 6 && bbox != region.bbox_xyxy {
        region.bbox_xyxy = bbox;
        region.center_xy = [0.5 * (x0 + x1) as f32, 0.5 * (ny0 + ny1) as f32];
        region.area_px = bw * (ny1 - ny0);
    }
}

/// Select the dialogue block.
pub fn select_dialogue_regions(
    regions: &[DetectedLineRegion],
    img_w: i32,
    img_h: i32,
) -> Vec<DetectedLineRegion> {
    let w = img_w as f32;
    let h = img_h as f32;
    let cropped = w > 3.0 * h;
    let in_band = |r: &DetectedLineRegion| {
        let [l, t, right, b] = r.bbox_xyxy.map(|v| v as f32);
        let y = (t + b) * 0.5;
        !r.is_vertical
            && b > t
            && right > l
            && y >= h * if cropped { 0.10 } else { 0.60 }
            && y <= h * 0.95
    };
    let anchor = regions
        .iter()
        .filter(|r| {
            let [l, t, right, b] = r.bbox_xyxy.map(|v| v as f32);
            in_band(r) && l < w * 0.70 && right - l >= 2.0 * (b - t)
        })
        .max_by_key(|r| r.bbox_xyxy[2].abs_diff(r.bbox_xyxy[0]));
    let Some(anchor) = anchor else {
        return regions.to_vec();
    };
    let [x0, y0, x1, y1] = anchor.bbox_xyxy.map(|v| v as f32);
    let height = y1 - y0;
    let upper_rows = regions.iter().filter(|r| {
        let [l, t, right, b] = r.bbox_xyxy.map(|v| v as f32);
        !r.is_vertical
            && (t + b) * 0.5 < 0.60 * h
            && (l - x0).abs() <= 2.5 * height
            && right - l >= 6.0 * height
            && (0.75..=1.33).contains(&((b - t) / height))
    });
    if !cropped && upper_rows.take(2).count() == 2 {
        return regions.to_vec();
    }
    let mut block: Vec<_> = regions
        .iter()
        .filter(|r| {
            let [l, t, right, b] = r.bbox_xyxy.map(|v| v as f32);
            let dy = (t + b - y0 - y1) / (2.0 * height);
            let same_row = dy.abs() < 0.5;
            let aligned =
                (l - x0).abs() <= 2.5 * height || (l + right - x0 - x1).abs() <= 3.0 * height;
            let fragment = same_row && l <= x1 + 2.0 * height && right >= x0 - 2.0 * height;
            let short_lead =
                (l - x0).abs() < 0.25 * height && right - l <= 3.0 * height && dy >= -1.65;
            let speaker =
                !short_lead && dy < -0.5 && right - l < (6.0 * height).min(0.6 * (x1 - x0));
            in_band(r)
                && (0.55..=1.75).contains(&((b - t) / height))
                && dy.abs() <= 3.5
                && (aligned || fragment)
                && !speaker
        })
        .cloned()
        .collect();
    sort_reading_order(&mut block);
    block
}

/// Split gaps between rows.
pub fn unclip_box_adaptive(
    line: &DetectedLineRegion,
    neighbors: &[DetectedLineRegion],
    img_w: i32,
    img_h: i32,
) -> [i32; 4] {
    if line.is_vertical {
        return unclip_box(line.bbox_xyxy, 1.12, 1.04, img_w, img_h);
    }
    let [x0, mut top, x1, mut bottom] = unclip_box(line.bbox_xyxy, 1.04, 1.40, img_w, img_h);
    let [_, y0, _, y1] = line.bbox_xyxy;
    for other in neighbors {
        let [l, t, r, b] = other.bbox_xyxy;
        if l >= x1 || r <= x0 || t >= b {
            continue;
        }
        if b <= y0 {
            top = top.max(b.midpoint(y0));
        } else if t >= y1 {
            bottom = bottom.min(t.midpoint(y1));
        } else if t < y0 && b < y1 && b <= y0.midpoint(y1) {
            top = top.max(b);
        } else if b > y1 && t > y0 && t > y0.midpoint(y1) {
            bottom = bottom.min(t);
        }
    }
    [x0, top, x1, bottom]
}

/// Center-anchored box expansion/contraction clamped to `[0, img_w] x [0, img_h]`
/// (ported from GLM-OCR `layout_postprocess_utils.py`).
pub fn unclip_box(b: [i32; 4], w_ratio: f32, h_ratio: f32, img_w: i32, img_h: i32) -> [i32; 4] {
    let cx = 0.5 * (b[0] + b[2]) as f32;
    let cy = 0.5 * (b[1] + b[3]) as f32;
    let new_w = ((b[2] - b[0]).max(0) as f32) * w_ratio.max(0.0);
    let new_h = ((b[3] - b[1]).max(0) as f32) * h_ratio.max(0.0);
    let max_w = img_w.max(0);
    let max_h = img_h.max(0);
    let x0 = (cx - 0.5 * new_w).round().clamp(0.0, max_w as f32) as i32;
    let y0 = (cy - 0.5 * new_h).round().clamp(0.0, max_h as f32) as i32;
    let x1 = (cx + 0.5 * new_w).round().clamp(0.0, max_w as f32) as i32;
    let y1 = (cy + 0.5 * new_h).round().clamp(0.0, max_h as f32) as i32;
    [x0.min(x1), y0.min(y1), x0.max(x1), y0.max(y1)]
}

#[inline]
fn point_in_polygon(px: f32, py: f32, poly: &[(f32, f32)]) -> bool {
    let mut inside = false;
    let n = poly.len();
    let mut j = n - 1;
    for i in 0..n {
        let (xi, yi) = poly[i];
        let (xj, yj) = poly[j];
        let intersects = ((yi > py) != (yj > py))
            && (px < (xj - xi) * (py - yi) / (yj - yi) + xi);
        if intersects {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// Crop the axis-aligned bounding box of `poly` from a grayscale image, filling pixels outside
/// the polygon with `fill` to eliminate adjacent-line, furigana, or UI-chrome bleed
/// (ported from GLM-OCR `image_utils.py`).
pub fn crop_polygon_masked_gray(
    img_gray: &[u8],
    img_w: u32,
    img_h: u32,
    poly: &[(f32, f32)],
    fill: u8,
) -> (Vec<u8>, u32, u32) {
    if poly.len() < 3 || img_w == 0 || img_h == 0 {
        return (Vec::new(), 0, 0);
    }
    let w_usize = img_w as usize;
    let h_usize = img_h as usize;
    if img_gray.len() < w_usize * h_usize {
        return (Vec::new(), 0, 0);
    }

    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for &(x, y) in poly {
        min_x = min_x.min(x);
        min_y = min_y.min(y);
        max_x = max_x.max(x);
        max_y = max_y.max(y);
    }

    let x0 = (min_x.floor() as i32).clamp(0, img_w as i32);
    let y0 = (min_y.floor() as i32).clamp(0, img_h as i32);
    let x1 = (max_x.ceil() as i32).clamp(0, img_w as i32);
    let y1 = (max_y.ceil() as i32).clamp(0, img_h as i32);

    if x1 <= x0 || y1 <= y0 {
        return (Vec::new(), 0, 0);
    }

    let crop_w = (x1 - x0) as u32;
    let crop_h = (y1 - y0) as u32;
    let mut out = vec![fill; (crop_w as usize) * (crop_h as usize)];

    for py in 0..crop_h as usize {
        let gy = y0 as usize + py;
        let gy_f = gy as f32 + 0.5;
        let src_row = &img_gray[gy * w_usize..(gy + 1) * w_usize];
        let dst_row = &mut out[py * crop_w as usize..(py + 1) * crop_w as usize];
        for px in 0..crop_w as usize {
            let gx = x0 as usize + px;
            let gx_f = gx as f32 + 0.5;
            if point_in_polygon(gx_f, gy_f, poly) {
                dst_row[px] = src_row[gx];
            }
        }
    }

    (out, crop_w, crop_h)
}
