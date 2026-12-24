use std::collections::HashMap;
use std::path::Path;

use rayon::prelude::*;

use crate::ldet::{LdetConfig, LdetError, LdetFile};
use crate::postprocess::{
    compute_deskew_deg, dedup_contained_boxes, extract_lines, nms_boxes, stitch_split_lines,
    tighten_box_vertical, DetectedLineRegion, ExtractOptions,
};

#[derive(Debug, Clone, Copy)]
pub struct MemoryFootprint {
    pub file_bytes: usize,
    pub unpacked_weights_bytes: usize,
    pub scratch_bytes: usize,
    pub total_ram_bytes: usize,
}

#[derive(Default)]
struct ScratchBuffers {
    buf_a: Vec<f32>,
    buf_b: Vec<f32>,
    inv_rms: Vec<f32>,
    up_tmp: Vec<f32>,
    // Feature buffers for stages
    s0: Vec<f32>,
    s1: Vec<f32>,
    s2: Vec<f32>,
    s3: Vec<f32>,
    fpn: Vec<f32>,
    out: Vec<f32>,
}

impl ScratchBuffers {
    fn total_bytes(&self) -> usize {
        let cap = self.buf_a.capacity()
            + self.buf_b.capacity()
            + self.inv_rms.capacity()
            + self.up_tmp.capacity()
            + self.s0.capacity()
            + self.s1.capacity()
            + self.s2.capacity()
            + self.s3.capacity()
            + self.fpn.capacity()
            + self.out.capacity();
        cap * std::mem::size_of::<f32>()
    }
}

struct Conv1x1Weight {
    out_c: usize,
    in_c: usize,
    data: Vec<f32>,
}

struct Dw3x3Weight {
    channels: usize,
    data: Vec<f32>, // [channels * 9]
}

pub struct StandaloneDetector {
    pub config: LdetConfig,
    pub file_bytes: usize,
    stem_w: Vec<f32>, // [stem_ch, 3, 3, 3]
    w1x1: HashMap<String, Conv1x1Weight>,
    dw_w: HashMap<String, Dw3x3Weight>,
    norm_w: HashMap<String, Vec<f32>>,
    head_bias: Vec<f32>,
    unpacked_weights_bytes: usize,
    scratch: ScratchBuffers,
}

fn release_large(buf: &mut Vec<f32>) {
    if buf.capacity() * size_of::<f32>() > 3 * 1024 * 1024 {
        *buf = Vec::new();
    }
}

fn zero_buffer(buf: &mut Vec<f32>, len: usize) {
    buf.clear();
    buf.reserve_exact(len);
    buf.resize(len, 0.0);
}

fn image_channels(len: usize, w: usize, h: usize) -> Result<usize, LdetError> {
    let invalid = || LdetError::InvalidFormat(format!("invalid {w}x{h} image with {len} elements"));
    if w > i32::MAX as usize || h > i32::MAX as usize {
        return Err(invalid());
    }
    let hw = w.checked_mul(h).ok_or_else(invalid)?;
    let rgb = hw.checked_mul(3).ok_or_else(invalid)?;
    if len == hw {
        Ok(1)
    } else if len == rgb {
        Ok(3)
    } else {
        Err(invalid())
    }
}

impl StandaloneDetector {
    pub fn load(path: impl AsRef<Path>) -> Result<Self, LdetError> {
        let ldet = LdetFile::load(path)?;
        Self::from_ldet(ldet)
    }

    pub fn from_ldet(ldet: LdetFile) -> Result<Self, LdetError> {
        let mut unpacked_weights_bytes = 0usize;
        for t in ldet.tensors.values() {
            unpacked_weights_bytes += t.data.len() * std::mem::size_of::<f32>();
        }

        let stem_w = ldet
            .tensors
            .get("stem.0.weight")
            .ok_or_else(|| LdetError::InvalidFormat("missing stem.0.weight".into()))?
            .data
            .clone();

        let head_bias = ldet
            .tensors
            .get("head_pw.bias")
            .ok_or_else(|| LdetError::InvalidFormat("missing head_pw.bias".into()))?
            .data
            .clone();

        let mut w1x1 = HashMap::new();
        let mut dw_w = HashMap::new();
        let mut norm_w = HashMap::new();

        for (name, t) in &ldet.tensors {
            if t.shape.len() == 4 && t.shape[2] == 1 && t.shape[3] == 1 {
                w1x1.insert(
                    name.clone(),
                    Conv1x1Weight {
                        out_c: t.shape[0],
                        in_c: t.shape[1],
                        data: t.data.clone(),
                    },
                );
            }
            if t.shape.len() == 4 && t.shape[1] == 1 && t.shape[2] == 3 && t.shape[3] == 3 {
                dw_w.insert(
                    name.clone(),
                    Dw3x3Weight {
                        channels: t.shape[0],
                        data: t.data.clone(),
                    },
                );
            }
            if name.ends_with(".weight") {
                let max_dim = t.shape.iter().copied().max().unwrap_or(0);
                if t.data.len() == max_dim {
                    norm_w.insert(name.clone(), t.data.clone());
                }
            }
        }

        Ok(Self {
            config: ldet.header.config,
            file_bytes: ldet.file_bytes,
            stem_w,
            w1x1,
            dw_w,
            norm_w,
            head_bias,
            unpacked_weights_bytes,
            scratch: ScratchBuffers::default(),
        })
    }

    pub fn memory_footprint(&self) -> MemoryFootprint {
        let scratch_bytes = self.scratch.total_bytes();
        MemoryFootprint {
            file_bytes: self.file_bytes,
            unpacked_weights_bytes: self.unpacked_weights_bytes,
            scratch_bytes,
            total_ram_bytes: self.unpacked_weights_bytes + scratch_bytes,
        }
    }

    /// Run end-to-end detection on an RGB (`w * h * 3`) or Grayscale (`w * h`) uint8 image.
    pub fn detect_lines(
        &mut self,
        rgb_or_gray: &[u8],
        w: usize,
        h: usize,
    ) -> Result<Vec<DetectedLineRegion>, LdetError> {
        self.detect_lines_with_options(rgb_or_gray, w, h, &ExtractOptions::default())
    }

    /// Run end-to-end detection with custom post-processing options.
    pub fn detect_lines_with_options(
        &mut self,
        rgb_or_gray: &[u8],
        w: usize,
        h: usize,
        opts: &ExtractOptions,
    ) -> Result<Vec<DetectedLineRegion>, LdetError> {
        let channels = image_channels(rgb_or_gray.len(), w, h)?;
        if rgb_or_gray.is_empty() {
            return Ok(Vec::new());
        }
        let mut scratch = std::mem::take(&mut self.scratch);
        let hw = w * h;
        let inv255 = 1.0f32 / 255.0;
        zero_buffer(&mut scratch.buf_a, 3 * hw);

        if channels == 3 {
            let (r_plane, rest) = scratch.buf_a.split_at_mut(hw);
            let (g_plane, b_plane) = rest.split_at_mut(hw);
            for i in 0..hw {
                r_plane[i] = rgb_or_gray[i * 3] as f32 * inv255;
                g_plane[i] = rgb_or_gray[i * 3 + 1] as f32 * inv255;
                b_plane[i] = rgb_or_gray[i * 3 + 2] as f32 * inv255;
            }
        } else {
            let (r_plane, rest) = scratch.buf_a.split_at_mut(hw);
            let (g_plane, b_plane) = rest.split_at_mut(hw);
            for i in 0..hw {
                let v = rgb_or_gray[i] as f32 * inv255;
                r_plane[i] = v;
                g_plane[i] = v;
                b_plane[i] = v;
            }
        }

        let (out_h, out_w) = self.forward_with_scratch(h, w, &mut scratch, true);
        let regions = extract_lines(&scratch.out, out_h, out_w, self.config.out_stride, opts);
        self.retain_scratch(scratch);
        Ok(regions)
    }

    fn retain_scratch(&mut self, scratch: ScratchBuffers) {
        if scratch.total_bytes() <= 32 * 1024 * 1024 {
            self.scratch = scratch;
        }
    }

    /// Detect and join line tiles.
    pub fn detect_tiled(
        &mut self,
        rgb_or_gray: &[u8],
        w: usize,
        h: usize,
        opts: &ExtractOptions,
        _min_tiles: usize,
        _max_tiles: usize,
    ) -> Result<Vec<DetectedLineRegion>, LdetError> {
        let channels = image_channels(rgb_or_gray.len(), w, h)?;
        if rgb_or_gray.is_empty() {
            return Ok(Vec::new());
        }

        let (cols, rows) = tile_grid(w, h, min_tiles, max_tiles);
        let mut regions = Vec::new();
        for row in 0..rows {
            let (y, th) = tile_span(h, rows, row);
            for col in 0..cols {
                let (x, tw) = tile_span(w, cols, col);
                let (dw, dh) = detection_size(tw, th, self.config.out_stride.max(2));
                let resized;
                let pixels = if (dw, dh) == (w, h) {
                    rgb_or_gray
                } else {
                    resized = resize_bilinear_u8(
                        &rgb_or_gray[(y * w + x) * channels..],
                        w,
                        (tw, th),
                        (dw, dh),
                        channels,
                    );
                    &resized
                };
                let found = self.detect_lines_with_options(pixels, dw, dh, opts)?;
                let sx = tw as f32 / dw as f32;
                let sy = th as f32 / dh as f32;
                regions.extend(found.into_iter().map(|r| {
                    map_region_to_global(r, x as i32, y as i32, sx, sy, w as i32, h as i32)
                }));
            }
        }
        let mut regions = merge_tiled_regions(regions, 0.8, 0.5);
        for r in &mut regions {
            tighten_box_vertical(r, rgb_or_gray, w, h, channels);
        }
        Ok(regions)
    }

    /// Run forward pass on a `[3, H, W]` float32 tensor, returning `(logits_4ch, out_h, out_w)`.
    pub fn predict_chw(
        &mut self,
        x_chw: &[f32],
        h: usize,
        w: usize,
    ) -> Result<(Vec<f32>, usize, usize), LdetError> {
        if image_channels(x_chw.len(), w, h)? != 3 {
            return Err(LdetError::InvalidFormat(
                "expected nonempty [3, H, W]".into(),
            ));
        }
        let mut scratch = std::mem::take(&mut self.scratch);
        scratch.buf_a.clear();
        scratch.buf_a.reserve_exact(x_chw.len());
        scratch.buf_a.extend_from_slice(x_chw);
        let (out_h, out_w) = self.forward_with_scratch(h, w, &mut scratch, true);
        let out = std::mem::take(&mut scratch.out);
        self.retain_scratch(scratch);
        Ok((out, out_h, out_w))
    }

    fn forward_with_scratch(
        &self,
        h: usize,
        w: usize,
        scratch: &mut ScratchBuffers,
        parallel_inner: bool,
    ) -> (usize, usize) {
        let eps = self.config.eps;
        let stem_ch = self.config.stem_channels;
        let [c1, c2, c3] = self.config.stage_channels;
        let [b1, b2, b3] = self.config.stage_blocks;

        // Stem: 3x3 stride=2 pad=1 -> RMSNorm -> SiLU (reads input_chw from buf_a)
        let h0 = (h + 2 - 3) / 2 + 1;
        let w0 = (w + 2 - 3) / 2 + 1;
        stem_conv3x3(
            &scratch.buf_a,
            3,
            h,
            w,
            &self.stem_w,
            stem_ch,
            &mut scratch.s0,
            parallel_inner,
        );
        rmsnorm2d_silu_inplace(
            &mut scratch.s0,
            stem_ch,
            h0 * w0,
            &self.norm_w["stem.1.weight"],
            eps,
            &mut scratch.inv_rms,
        );

        // Stage 1 (buf_a/buf_b now free for block temporaries)
        let (h1, w1) = run_stage(
            &scratch.s0,
            h0,
            w0,
            stem_ch,
            c1,
            b1,
            false,
            "stage1",
            self.config.expand_ratio,
            eps,
            &self.w1x1,
            &self.dw_w,
            &self.norm_w,
            &mut scratch.s1,
            &mut scratch.fpn,
            &mut scratch.buf_a,
            &mut scratch.buf_b,
            &mut scratch.inv_rms,
            parallel_inner,
        );

        // Stage 2
        let (h2, w2) = run_stage(
            &scratch.s1,
            h1,
            w1,
            c1,
            c2,
            b2,
            false,
            "stage2",
            self.config.expand_ratio,
            eps,
            &self.w1x1,
            &self.dw_w,
            &self.norm_w,
            &mut scratch.s2,
            &mut scratch.fpn,
            &mut scratch.buf_a,
            &mut scratch.buf_b,
            &mut scratch.inv_rms,
            parallel_inner,
        );

        // Stage 3 (dilate_last = true)
        let (h3, w3) = run_stage(
            &scratch.s2,
            h2,
            w2,
            c2,
            c3,
            b3,
            true,
            "stage3",
            self.config.expand_ratio,
            eps,
            &self.w1x1,
            &self.dw_w,
            &self.norm_w,
            &mut scratch.s3,
            &mut scratch.fpn,
            &mut scratch.buf_a,
            &mut scratch.buf_b,
            &mut scratch.inv_rms,
            parallel_inner,
        );

        let fpn_ch = self.config.fpn_channels;
        conv1x1(
            &scratch.s3,
            h3 * w3,
            &self.w1x1["lat3.weight"],
            None,
            &mut scratch.fpn,
            parallel_inner,
        );

        conv1x1(
            &scratch.s2,
            h2 * w2,
            &self.w1x1["lat2.weight"],
            None,
            &mut scratch.buf_b,
            parallel_inner,
        );
        bilinear_upsample_add(
            &scratch.fpn,
            fpn_ch,
            h3,
            w3,
            h2,
            w2,
            &mut scratch.buf_b,
            &mut scratch.up_tmp,
        );
        run_fpn_fuse(
            &scratch.buf_b,
            h2,
            w2,
            "fuse2",
            eps,
            &self.dw_w,
            &self.w1x1,
            &self.norm_w,
            &mut scratch.buf_a,
            &mut scratch.fpn,
            &mut scratch.inv_rms,
            parallel_inner,
        );

        conv1x1(
            &scratch.s1,
            h1 * w1,
            &self.w1x1["lat1.weight"],
            None,
            &mut scratch.buf_b,
            parallel_inner,
        );
        bilinear_upsample_add(
            &scratch.fpn,
            fpn_ch,
            h2,
            w2,
            h1,
            w1,
            &mut scratch.buf_b,
            &mut scratch.up_tmp,
        );
        run_fpn_fuse(
            &scratch.buf_b,
            h1,
            w1,
            "fuse1",
            eps,
            &self.dw_w,
            &self.w1x1,
            &self.norm_w,
            &mut scratch.buf_a,
            &mut scratch.fpn,
            &mut scratch.inv_rms,
            parallel_inner,
        );

        release_large(&mut scratch.buf_b);
        release_large(&mut scratch.buf_a);
        let (feat_h, feat_w) = if self.config.out_stride == 2 {
            conv1x1(
                &scratch.s0,
                h0 * w0,
                &self.w1x1["stem_skip.weight"],
                None,
                &mut scratch.buf_a,
                parallel_inner,
            );
            bilinear_upsample_add(
                &scratch.fpn,
                fpn_ch,
                h1,
                w1,
                h0,
                w0,
                &mut scratch.buf_a,
                &mut scratch.up_tmp,
            );
            (h0, w0)
        } else {
            (h1, w1)
        };

        let feat_slice = if self.config.out_stride == 2 {
            &scratch.buf_a
        } else {
            &scratch.fpn
        };
        dw_conv3x3(
            feat_slice,
            feat_h,
            feat_w,
            &self.dw_w["head_dw.weight"],
            1,
            1,
            &mut scratch.s0,
            parallel_inner,
        );
        rmsnorm2d_silu_inplace(
            &mut scratch.s0,
            fpn_ch,
            feat_h * feat_w,
            &self.norm_w["head_norm.weight"],
            eps,
            &mut scratch.inv_rms,
        );
        conv1x1(
            &scratch.s0,
            feat_h * feat_w,
            &self.w1x1["head_pw.weight"],
            Some(&self.head_bias),
            &mut scratch.out,
            parallel_inner,
        );

        release_large(&mut scratch.buf_a);
        release_large(&mut scratch.s0);
        (feat_h, feat_w)
    }
}

#[inline(always)]
fn fast_sigmoid(x: f32) -> f32 {
    let t = (-x).clamp(-60.0, 60.0);
    let z = t * std::f32::consts::LOG2_E;
    let k = z.floor();
    let f = z - k;
    let p = 1.0 + f * (0.6931472 + f * (0.2402265 + f * (0.05550411 + f * 0.009618129)));
    let exp_t = p * f32::from_bits(((k as i32 + 127) as u32) << 23);
    1.0 / (1.0 + exp_t)
}

fn rmsnorm2d_silu_inplace(
    x: &mut [f32],
    c: usize,
    hw: usize,
    weight: &[f32],
    eps: f32,
    inv_rms: &mut Vec<f32>,
) {
    zero_buffer(inv_rms, hw);
    for ch in 0..c {
        let plane = &x[ch * hw..(ch + 1) * hw];
        for i in 0..hw {
            inv_rms[i] += plane[i] * plane[i];
        }
    }
    let inv_c = 1.0 / (c as f32);
    for v in inv_rms.iter_mut() {
        *v = 1.0 / (*v * inv_c + eps).sqrt();
    }
    for ch in 0..c {
        let w = weight[ch];
        let plane = &mut x[ch * hw..(ch + 1) * hw];
        for i in 0..hw {
            let v = plane[i] * inv_rms[i] * w;
            plane[i] = v * fast_sigmoid(v);
        }
    }
}

fn rmsnorm2d_inplace(
    x: &mut [f32],
    c: usize,
    hw: usize,
    weight: &[f32],
    eps: f32,
    inv_rms: &mut Vec<f32>,
) {
    zero_buffer(inv_rms, hw);
    for ch in 0..c {
        let plane = &x[ch * hw..(ch + 1) * hw];
        for i in 0..hw {
            inv_rms[i] += plane[i] * plane[i];
        }
    }
    let inv_c = 1.0 / (c as f32);
    for v in inv_rms.iter_mut() {
        *v = 1.0 / (*v * inv_c + eps).sqrt();
    }
    for ch in 0..c {
        let w = weight[ch];
        let plane = &mut x[ch * hw..(ch + 1) * hw];
        for i in 0..hw {
            plane[i] *= inv_rms[i] * w;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn stem_conv3x3(
    x: &[f32],
    c_in: usize,
    h: usize,
    w: usize,
    weight: &[f32],
    c_out: usize,
    out: &mut Vec<f32>,
    parallel_inner: bool,
) {
    let h_out = (h + 2 - 3) / 2 + 1;
    let w_out = (w + 2 - 3) / 2 + 1;
    let hw_out = h_out * w_out;
    zero_buffer(out, c_out * hw_out);

    let run_oc = |oc: usize, out_plane: &mut [f32]| {
        for ic in 0..c_in {
            let in_plane = &x[ic * h * w..(ic + 1) * h * w];
            let w_base = (oc * c_in + ic) * 9;
            for kh in 0..3 {
                for kw in 0..3 {
                    let wv = weight[w_base + kh * 3 + kw];
                    for oy in 0..h_out {
                        let iy = oy * 2 + kh;
                        if iy == 0 || iy > h {
                            continue;
                        }
                        let in_row = &in_plane[(iy - 1) * w..iy * w];
                        let out_row = &mut out_plane[oy * w_out..(oy + 1) * w_out];
                        let ox_start = if kw == 0 { 1 } else { 0 };
                        let ox_end = if kw == 2 && (w_out - 1) * 2 + 2 > w {
                            w_out - 1
                        } else {
                            w_out
                        };
                        for ox in ox_start..ox_end {
                            out_row[ox] += wv * in_row[ox * 2 + kw - 1];
                        }
                    }
                }
            }
        }
    };

    if parallel_inner && c_out >= 4 && c_out * hw_out >= 32768 {
        out.par_chunks_mut(hw_out)
            .enumerate()
            .for_each(|(oc, out_plane)| run_oc(oc, out_plane));
    } else {
        for (oc, out_plane) in out.chunks_mut(hw_out).enumerate() {
            run_oc(oc, out_plane);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn dw_conv3x3(
    x: &[f32],
    h: usize,
    w: usize,
    weight: &Dw3x3Weight,
    stride: usize,
    dilation: usize,
    out: &mut Vec<f32>,
    parallel_inner: bool,
) -> (usize, usize) {
    let h_out = h.div_ceil(stride);
    let w_out = w.div_ceil(stride);
    zero_buffer(out, weight.channels * h_out * w_out);
    dw_rows(
        x,
        h,
        w,
        weight,
        stride,
        dilation,
        0..h_out,
        out,
        parallel_inner,
    );
    (h_out, w_out)
}

#[allow(clippy::too_many_arguments)]
fn dw_rows(
    x: &[f32],
    h: usize,
    w: usize,
    weight: &Dw3x3Weight,
    stride: usize,
    dilation: usize,
    rows: std::ops::Range<usize>,
    out: &mut [f32],
    parallel_inner: bool,
) {
    let c = weight.channels;
    let pad = dilation;
    let w_out = w.div_ceil(stride);
    let hw_out = out.len() / c;
    let hw = h * w;
    let first = (rows.start * stride).saturating_sub(pad);

    let run_ch = |ch: usize, out_plane: &mut [f32]| {
        let in_plane = &x[ch * hw..(ch + 1) * hw];
        let w_base = ch * 9;
        for kh in 0..3 {
            let y_off = kh * dilation;
            for kw in 0..3 {
                let x_off = kw * dilation;
                let wv = weight.data[w_base + kh * 3 + kw];
                for oy in rows.clone() {
                    let iy_p = oy * stride + y_off - first;
                    if iy_p < pad || iy_p >= h + pad {
                        continue;
                    }
                    let in_row = &in_plane[(iy_p - pad) * w..(iy_p - pad + 1) * w];
                    let out_row = &mut out_plane[oy * w_out..(oy + 1) * w_out];
                    if stride == 1 {
                        let ox_start = pad.saturating_sub(x_off);
                        let ox_end = w_out.min((w + pad).saturating_sub(x_off));
                        for ox in ox_start..ox_end {
                            out_row[ox] += wv * in_row[ox + x_off - pad];
                        }
                    } else {
                        for ox in 0..w_out {
                            let ix_p = ox * stride + x_off;
                            if ix_p < pad || ix_p >= w + pad {
                                continue;
                            }
                            out_row[ox] += wv * in_row[ix_p - pad];
                        }
                    }
                }
            }
        }
    };

    if parallel_inner && c >= 8 && c * hw_out >= 32768 {
        out.par_chunks_mut(hw_out)
            .enumerate()
            .for_each(|(ch, out_plane)| run_ch(ch, out_plane));
    } else {
        for (ch, out_plane) in out.chunks_mut(hw_out).enumerate() {
            run_ch(ch, out_plane);
        }
    }
}

fn conv1x1(
    x: &[f32],
    hw: usize,
    weight: &Conv1x1Weight,
    bias: Option<&[f32]>,
    out: &mut Vec<f32>,
    parallel_inner: bool,
) {
    conv1x1_span(x, hw, hw, weight, bias, out, parallel_inner);
}

fn conv1x1_span(
    x: &[f32],
    plane: usize,
    hw: usize,
    weight: &Conv1x1Weight,
    bias: Option<&[f32]>,
    out: &mut Vec<f32>,
    parallel_inner: bool,
) {
    zero_buffer(out, weight.out_c * hw);

    const TILE: usize = 512;
    let in_c = weight.in_c;
    let out_c = weight.out_c;

    let run_oc_chunk = |oc_start: usize, out_slice: &mut [f32]| {
        let n_oc = out_slice.len() / hw;
        let mut local_oc = 0;
        while local_oc + 4 <= n_oc {
            let oc = oc_start + local_oc;
            let (o0, rest) = out_slice[local_oc * hw..(local_oc + 4) * hw].split_at_mut(hw);
            let (o1, rest) = rest.split_at_mut(hw);
            let (o2, o3) = rest.split_at_mut(hw);
            let w0_row = &weight.data[oc * in_c..(oc + 1) * in_c];
            let w1_row = &weight.data[(oc + 1) * in_c..(oc + 2) * in_c];
            let w2_row = &weight.data[(oc + 2) * in_c..(oc + 3) * in_c];
            let w3_row = &weight.data[(oc + 3) * in_c..(oc + 4) * in_c];
            let b0 = bias.map_or(0.0, |b| b[oc]);
            let b1 = bias.map_or(0.0, |b| b[oc + 1]);
            let b2 = bias.map_or(0.0, |b| b[oc + 2]);
            let b3 = bias.map_or(0.0, |b| b[oc + 3]);

            let mut start = 0;
            while start < hw {
                let end = (start + TILE).min(hw);
                let len = end - start;
                let t0 = &mut o0[start..end];
                let t1 = &mut o1[start..end];
                let t2 = &mut o2[start..end];
                let t3 = &mut o3[start..end];
                t0.fill(b0);
                t1.fill(b1);
                t2.fill(b2);
                t3.fill(b3);

                for ic in 0..in_c {
                    let a0 = w0_row[ic];
                    let a1 = w1_row[ic];
                    let a2 = w2_row[ic];
                    let a3 = w3_row[ic];
                    let r = &x[ic * plane + start..ic * plane + end];
                    for j in 0..len {
                        let xv = r[j];
                        t0[j] += a0 * xv;
                        t1[j] += a1 * xv;
                        t2[j] += a2 * xv;
                        t3[j] += a3 * xv;
                    }
                }
                start = end;
            }
            local_oc += 4;
        }

        while local_oc < n_oc {
            let oc = oc_start + local_oc;
            let out_row = &mut out_slice[local_oc * hw..(local_oc + 1) * hw];
            let w_row = &weight.data[oc * in_c..(oc + 1) * in_c];
            let b_val = bias.map_or(0.0, |b| b[oc]);

            let mut start = 0;
            while start < hw {
                let end = (start + TILE).min(hw);
                let len = end - start;
                let out_tile = &mut out_row[start..end];
                out_tile.fill(b_val);

                for ic in 0..in_c {
                    let wv = w_row[ic];
                    let r = &x[ic * plane + start..ic * plane + end];
                    for j in 0..len {
                        out_tile[j] += wv * r[j];
                    }
                }
                start = end;
            }
            local_oc += 1;
        }
    };

    if parallel_inner && out_c >= 8 && out_c * in_c * hw >= 262_144 {
        out.par_chunks_mut(4 * hw)
            .enumerate()
            .for_each(|(chunk_idx, chunk)| run_oc_chunk(chunk_idx * 4, chunk));
    } else {
        run_oc_chunk(0, out.as_mut_slice());
    }
}

fn bilinear_upsample_add(
    x: &[f32],
    c: usize,
    in_h: usize,
    in_w: usize,
    out_h: usize,
    out_w: usize,
    dst: &mut [f32],
    tmp: &mut Vec<f32>,
) {
    if in_h == out_h && in_w == out_w {
        for (d, &s) in dst.iter_mut().zip(x.iter()) {
            *d += s;
        }
        return;
    }

    let scale_y = in_h as f32 / out_h as f32;
    let scale_x = in_w as f32 / out_w as f32;

    let mut y0s = Vec::with_capacity(out_h);
    let mut y1s = Vec::with_capacity(out_h);
    let mut wy0s = Vec::with_capacity(out_h);
    let mut wy1s = Vec::with_capacity(out_h);
    for oy in 0..out_h {
        let cy = ((oy as f32 + 0.5) * scale_y - 0.5).clamp(0.0, (in_h - 1) as f32);
        let y0 = cy.floor() as usize;
        let y1 = (y0 + 1).min(in_h - 1);
        let wy1 = cy - y0 as f32;
        y0s.push(y0);
        y1s.push(y1);
        wy0s.push(1.0 - wy1);
        wy1s.push(wy1);
    }

    let mut x0s = Vec::with_capacity(out_w);
    let mut x1s = Vec::with_capacity(out_w);
    let mut wx0s = Vec::with_capacity(out_w);
    let mut wx1s = Vec::with_capacity(out_w);
    for ox in 0..out_w {
        let cx = ((ox as f32 + 0.5) * scale_x - 0.5).clamp(0.0, (in_w - 1) as f32);
        let x0 = cx.floor() as usize;
        let x1 = (x0 + 1).min(in_w - 1);
        let wx1 = cx - x0 as f32;
        x0s.push(x0);
        x1s.push(x1);
        wx0s.push(1.0 - wx1);
        wx1s.push(wx1);
    }

    let in_hw = in_h * in_w;
    let out_hw = out_h * out_w;
    tmp.resize(in_w, 0.0);

    for ch in 0..c {
        let in_plane = &x[ch * in_hw..(ch + 1) * in_hw];
        let dst_plane = &mut dst[ch * out_hw..(ch + 1) * out_hw];
        for oy in 0..out_h {
            let r0 = &in_plane[y0s[oy] * in_w..(y0s[oy] + 1) * in_w];
            let r1 = &in_plane[y1s[oy] * in_w..(y1s[oy] + 1) * in_w];
            let wy0 = wy0s[oy];
            let wy1 = wy1s[oy];
            for ix in 0..in_w {
                tmp[ix] = wy0 * r0[ix] + wy1 * r1[ix];
            }
            let out_row = &mut dst_plane[oy * out_w..(oy + 1) * out_w];
            for ox in 0..out_w {
                out_row[ox] += wx0s[ox] * tmp[x0s[ox]] + wx1s[ox] * tmp[x1s[ox]];
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_dwsep_block(
    x: &[f32],
    h: usize,
    w: usize,
    prefix: &str,
    in_ch: usize,
    out_ch: usize,
    stride: usize,
    dilation: usize,
    expand_ratio: usize,
    eps: f32,
    w1x1: &HashMap<String, Conv1x1Weight>,
    dw_w: &HashMap<String, Dw3x3Weight>,
    norm_w: &HashMap<String, Vec<f32>>,
    out: &mut Vec<f32>,
    tmp_a: &mut Vec<f32>,
    tmp_b: &mut Vec<f32>,
    inv_rms: &mut Vec<f32>,
    parallel_inner: bool,
) -> (usize, usize) {
    let use_residual = stride == 1 && in_ch == out_ch;
    let mid_ch = in_ch * expand_ratio;

    let dw_weight = &dw_w[&format!("{prefix}.dw.0.weight")];
    let dw_norm = &norm_w[&format!("{prefix}.dw.1.weight")];
    let h_out = h.div_ceil(stride);
    let w_out = w.div_ceil(stride);
    if mid_ch == in_ch {
        dw_conv3x3(x, h, w, dw_weight, stride, dilation, tmp_b, parallel_inner);
    } else {
        let exp_w = &w1x1[&format!("{prefix}.expand.0.weight")];
        let exp_n = &norm_w[&format!("{prefix}.expand.1.weight")];
        zero_buffer(tmp_b, mid_ch * h_out * w_out);
        const EXPANSION_BYTES: usize = 2 * 1024 * 1024;
        let block = (EXPANSION_BYTES / size_of::<f32>() / mid_ch / w / stride).max(1);
        for start in (0..h_out).step_by(block) {
            let end = (start + block).min(h_out);
            let first = (start * stride).saturating_sub(dilation);
            let last = ((end - 1) * stride + dilation + 1).min(h);
            let pixels = (last - first) * w;
            conv1x1_span(
                &x[first * w..],
                h * w,
                pixels,
                exp_w,
                None,
                tmp_a,
                parallel_inner,
            );
            rmsnorm2d_silu_inplace(tmp_a, mid_ch, pixels, exp_n, eps, inv_rms);
            dw_rows(
                tmp_a,
                last - first,
                w,
                dw_weight,
                stride,
                dilation,
                start..end,
                tmp_b,
                parallel_inner,
            );
        }
    }
    rmsnorm2d_silu_inplace(tmp_b, mid_ch, h_out * w_out, dw_norm, eps, inv_rms);

    let proj_w = &w1x1[&format!("{prefix}.project.0.weight")];
    let proj_n = &norm_w[&format!("{prefix}.project.1.weight")];
    conv1x1(tmp_b, h_out * w_out, proj_w, None, out, parallel_inner);
    rmsnorm2d_inplace(out, out_ch, h_out * w_out, proj_n, eps, inv_rms);

    if use_residual {
        for (o, &xi) in out.iter_mut().zip(x.iter()) {
            *o += xi;
        }
    }
    (h_out, w_out)
}

#[allow(clippy::too_many_arguments)]
fn run_stage(
    x: &[f32],
    h: usize,
    w: usize,
    in_ch: usize,
    out_ch: usize,
    num_blocks: usize,
    dilate_last: bool,
    stage_name: &str,
    expand_ratio: usize,
    eps: f32,
    w1x1: &HashMap<String, Conv1x1Weight>,
    dw_w: &HashMap<String, Dw3x3Weight>,
    norm_w: &HashMap<String, Vec<f32>>,
    stage_out: &mut Vec<f32>,
    prev: &mut Vec<f32>,
    tmp_a: &mut Vec<f32>,
    tmp_b: &mut Vec<f32>,
    inv_rms: &mut Vec<f32>,
    parallel_inner: bool,
) -> (usize, usize) {
    let mut cur_h = h;
    let mut cur_w = w;

    for idx in 0..num_blocks {
        let stride = if idx == 0 { 2 } else { 1 };
        let dilation = if dilate_last && idx == num_blocks - 1 {
            2
        } else {
            1
        };
        let blk_in = if idx == 0 { in_ch } else { out_ch };
        let prefix = format!("{stage_name}.{idx}");
        let inp: &[f32] = if idx == 0 { x } else { prev };
        let (nh, nw) = run_dwsep_block(
            inp,
            cur_h,
            cur_w,
            &prefix,
            blk_in,
            out_ch,
            stride,
            dilation,
            expand_ratio,
            eps,
            w1x1,
            dw_w,
            norm_w,
            stage_out,
            tmp_a,
            tmp_b,
            inv_rms,
            parallel_inner,
        );
        cur_h = nh;
        cur_w = nw;
        if idx + 1 < num_blocks {
            std::mem::swap(prev, stage_out);
        }
    }
    (cur_h, cur_w)
}

#[allow(clippy::too_many_arguments)]
fn run_fpn_fuse(
    x: &[f32],
    h: usize,
    w: usize,
    prefix: &str,
    eps: f32,
    dw_w: &HashMap<String, Dw3x3Weight>,
    w1x1: &HashMap<String, Conv1x1Weight>,
    norm_w: &HashMap<String, Vec<f32>>,
    tmp: &mut Vec<f32>,
    out: &mut Vec<f32>,
    inv_rms: &mut Vec<f32>,
    parallel_inner: bool,
) {
    let dw = &dw_w[&format!("{prefix}.dw.weight")];
    let pw = &w1x1[&format!("{prefix}.pw.weight")];
    let norm = &norm_w[&format!("{prefix}.norm.weight")];
    dw_conv3x3(x, h, w, dw, 1, 1, tmp, parallel_inner);
    conv1x1(tmp, h * w, pw, None, out, parallel_inner);
    rmsnorm2d_silu_inplace(out, pw.out_c, h * w, norm, eps, inv_rms);
}

fn tile_grid(w: usize, h: usize, min_tiles: usize, max_tiles: usize) -> (usize, usize) {
    let long = w.max(h);
    if long <= 1920 || max_tiles < 2 || min_tiles > max_tiles {
        return (1, 1);
    }
    let budget = max_tiles.min(4);
    if long / w.min(h) < 3 && budget == 4 {
        return (2, 2);
    }
    let count = long.div_ceil(896).max(min_tiles).min(budget);
    if w >= h {
        (count, 1)
    } else {
        (1, count)
    }
}

fn tile_span(size: usize, count: usize, index: usize) -> (usize, usize) {
    let step = size.div_ceil(count);
    let start = (step * index).saturating_sub(64);
    let end = (step * (index + 1) + 64).min(size);
    (start, end - start)
}

fn detection_size(w: usize, h: usize, stride: usize) -> (usize, usize) {
    if w.max(h) <= 960 {
        return (w, h);
    }
    let scale = 800.0 / w.max(h) as f32;
    let side = |n| ((n as f32 * scale).round() as usize / stride * stride).max(16);
    (side(w), side(h))
}

#[test]
fn sc2_2_route_pages_screens_and_strips() {
    assert_eq!(detection_size(960, 480, 2), (960, 480));
    assert_eq!(tile_grid(1920, 1080, 1, 4), (1, 1));
    assert_eq!(detection_size(1920, 1080, 2), (800, 450));
    assert_eq!(tile_grid(2000, 2800, 1, 4), (2, 2));
    assert_eq!(tile_grid(3440, 220, 1, usize::MAX), (4, 1));
    assert_eq!(tile_grid(220, 2400, 1, 4), (1, 3));
    assert_eq!(tile_grid(2000, 2800, 1, 1), (1, 1));
    assert_eq!(tile_span(2801, 2, 0), (0, 1465));
    assert_eq!(tile_span(2801, 2, 1), (1337, 1464));
}

/// Merge global + tiled detections via deduplication, cross-tile seam stitching, and NMS.
pub fn merge_tiled_regions(
    regions: Vec<DetectedLineRegion>,
    contain_thresh: f32,
    nms_iou_thresh: f32,
) -> Vec<DetectedLineRegion> {
    let deduped = dedup_contained_boxes(regions, contain_thresh);
    let nmsed = nms_boxes(deduped, nms_iou_thresh);
    let stitched = stitch_split_lines(nmsed);
    let deduped2 = dedup_contained_boxes(stitched, contain_thresh);
    nms_boxes(deduped2, nms_iou_thresh)
}

#[test]
fn sc2_2_map_direction_and_deskew() {
    let r = DetectedLineRegion {
        bbox_xyxy: [2, 1, 10, 8],
        center_xy: [6.0, 4.5],
        angle_rad: 30f32.to_radians(),
        angle_deg: 30.0,
        deskew_deg: -30.0,
        is_vertical: false,
        score: 0.9,
        area_px: 56,
    };
    let m = map_region_to_global(r, 10, 20, 1.0, 3.0, 100, 100);
    assert_eq!(m.bbox_xyxy, [12, 23, 20, 44]);
    assert_eq!(m.center_xy, [16.0, 33.5]);
    assert_eq!(m.area_px, 168);
    assert!((m.angle_deg - 60.0).abs() < 0.001);
    assert!(m.is_vertical);
    assert!((m.deskew_deg - 30.0).abs() < 0.001);
}

fn map_region_to_global(
    mut reg: DetectedLineRegion,
    offset_x: i32,
    offset_y: i32,
    scale_x: f32,
    scale_y: f32,
    img_w: i32,
    img_h: i32,
) -> DetectedLineRegion {
    let map = |v: i32, scale: f32, offset: i32, limit: i32| {
        ((v as f32 * scale).round() as i32)
            .saturating_add(offset)
            .clamp(0, limit)
    };
    let [x0, y0, x1, y1] = reg.bbox_xyxy;
    let x0 = map(x0, scale_x, offset_x, img_w);
    let x1 = map(x1, scale_x, offset_x, img_w);
    let y0 = map(y0, scale_y, offset_y, img_h);
    let y1 = map(y1, scale_y, offset_y, img_h);
    reg.bbox_xyxy = [x0, y0, x1, y1];
    reg.center_xy = [0.5 * (x0 as f32 + x1 as f32), 0.5 * (y0 as f32 + y1 as f32)];
    if scale_x != scale_y {
        let (sin, cos) = reg.angle_rad.sin_cos();
        reg.angle_rad = (sin * scale_y).atan2(cos * scale_x);
        reg.angle_deg = reg.angle_rad.to_degrees();
        reg.is_vertical = reg.angle_deg.abs() > 45.0;
        reg.deskew_deg = compute_deskew_deg(reg.angle_deg, reg.is_vertical);
    }
    reg.area_px = ((reg.area_px as f32) * scale_x * scale_y).round().max(1.0) as usize;
    reg
}

fn resize_bilinear_u8(
    src: &[u8],
    pitch: usize,
    (src_w, src_h): (usize, usize),
    (dst_w, dst_h): (usize, usize),
    channels: usize,
) -> Vec<u8> {
    let mut out = vec![0u8; dst_w * dst_h * channels];
    let scale_x = src_w as f32 / dst_w as f32;
    let scale_y = src_h as f32 / dst_h as f32;
    for dy in 0..dst_h {
        let sy = ((dy as f32 + 0.5) * scale_y - 0.5).clamp(0.0, (src_h - 1) as f32);
        let y0 = (sy.floor() as usize).min(src_h - 1);
        let y1 = (y0 + 1).min(src_h - 1);
        let fy = sy - y0 as f32;
        for dx in 0..dst_w {
            let sx = ((dx as f32 + 0.5) * scale_x - 0.5).clamp(0.0, (src_w - 1) as f32);
            let x0 = (sx.floor() as usize).min(src_w - 1);
            let x1 = (x0 + 1).min(src_w - 1);
            let fx = sx - x0 as f32;
            let dst_base = (dy * dst_w + dx) * channels;
            for ch in 0..channels {
                let p00 = src[(y0 * pitch + x0) * channels + ch] as f32;
                let p01 = src[(y0 * pitch + x1) * channels + ch] as f32;
                let p10 = src[(y1 * pitch + x0) * channels + ch] as f32;
                let p11 = src[(y1 * pitch + x1) * channels + ch] as f32;
                let top = p00 + fx * (p01 - p00);
                let bot = p10 + fx * (p11 - p10);
                out[dst_base + ch] = (top + fy * (bot - top)).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}
