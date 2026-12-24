use std::collections::HashMap;
use std::path::Path;

use crate::ldet::{LdetConfig, LdetError, LdetFile, TensorFormat, QMAX};
use crate::postprocess::{
    dedup_contained_boxes, extract_lines, nms_boxes, stitch_split_lines, DetectedLineRegion,
    ExtractOptions,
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
    /// Ping-pong buffer A: reused for `input_chw` -> `blk_a` -> `skip` (out_stride == 2).
    buf_a: Vec<f32>,
    /// Ping-pong buffer B: reused for `blk_b` -> `head_h`.
    buf_b: Vec<f32>,
    inv_rms: Vec<f32>,
    act_q: Vec<f32>,
    up_tmp: Vec<f32>,
    // Feature buffers for stages
    s0: Vec<f32>,
    s1: Vec<f32>,
    s2: Vec<f32>,
    s3: Vec<f32>,
    /// Ping-pong FPN buffers: `fpn_a` holds `p3` -> `p2` -> `p1`; `fpn_b` holds `lat2` -> `lat1`.
    fpn_a: Vec<f32>,
    fpn_b: Vec<f32>,
    out: Vec<f32>,
}

impl ScratchBuffers {
    fn total_bytes(&self) -> usize {
        let cap = self.buf_a.capacity()
            + self.buf_b.capacity()
            + self.inv_rms.capacity()
            + self.act_q.capacity()
            + self.up_tmp.capacity()
            + self.s0.capacity()
            + self.s1.capacity()
            + self.s2.capacity()
            + self.s3.capacity()
            + self.fpn_a.capacity()
            + self.fpn_b.capacity()
            + self.out.capacity();
        cap * std::mem::size_of::<f32>()
    }
}

struct Conv1x1Weight {
    out_c: usize,
    in_c: usize,
    data: Vec<f32>,
    is_t2: bool,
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
                        is_t2: t.format == TensorFormat::T2,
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
        let mut scratch = std::mem::take(&mut self.scratch);
        let res = self.detect_lines_with_scratch(rgb_or_gray, w, h, opts, &mut scratch, true);
        self.scratch = scratch;
        res
    }

    fn detect_lines_with_scratch(
        &self,
        rgb_or_gray: &[u8],
        w: usize,
        h: usize,
        opts: &ExtractOptions,
        scratch: &mut ScratchBuffers,
        parallel_inner: bool,
    ) -> Result<Vec<DetectedLineRegion>, LdetError> {
        let hw = w * h;
        let inv255 = 1.0f32 / 255.0;
        scratch.buf_a.resize(3 * hw, 0.0);

        if rgb_or_gray.len() == hw * 3 {
            let (r_plane, rest) = scratch.buf_a.split_at_mut(hw);
            let (g_plane, b_plane) = rest.split_at_mut(hw);
            for i in 0..hw {
                r_plane[i] = rgb_or_gray[i * 3] as f32 * inv255;
                g_plane[i] = rgb_or_gray[i * 3 + 1] as f32 * inv255;
                b_plane[i] = rgb_or_gray[i * 3 + 2] as f32 * inv255;
            }
        } else if rgb_or_gray.len() == hw {
            let (r_plane, rest) = scratch.buf_a.split_at_mut(hw);
            let (g_plane, b_plane) = rest.split_at_mut(hw);
            for i in 0..hw {
                let v = rgb_or_gray[i] as f32 * inv255;
                r_plane[i] = v;
                g_plane[i] = v;
                b_plane[i] = v;
            }
        } else {
            return Err(LdetError::InvalidFormat(format!(
                "expected {} (gray) or {} (RGB) bytes for {}x{}, got {}",
                hw,
                hw * 3,
                w,
                h,
                rgb_or_gray.len()
            )));
        }

        let (out_h, out_w) = self.forward_with_scratch(h, w, scratch, parallel_inner);
        Ok(extract_lines(
            &scratch.out,
            out_h,
            out_w,
            self.config.out_stride,
            opts,
        ))
    }

    /// 1:1 overlapping sliding-window tiled detection (`tile_size = 768`, `overlap = 128`).
    ///
    /// - For images with `w <= 768 && h <= 768`, delegates directly to `detect_lines_with_options`.
    /// - For larger or extreme-aspect-ratio images (A4, 1440p, 4K, ultrawide strips, tall narrow
    ///   strips, odd dimensions), slides `768×768` overlapping windows at 1:1 native scale,
    ///   skips blank/low-variance tiles, runs non-blank tiles in parallel with Rayon, adds a
    ///   coarse global pass when `w > 768 && h > 768` for giant headlines, and merges via
    ///   cross-tile seam stitching + containment deduplication + NMS.
    pub fn detect_tiled(
        &mut self,
        rgb_or_gray: &[u8],
        w: usize,
        h: usize,
        opts: &ExtractOptions,
        _min_tiles: usize,
        _max_tiles: usize,
    ) -> Result<Vec<DetectedLineRegion>, LdetError> {
        const TILE_SIZE: usize = 256;
        const TILE_OVERLAP: usize = 48;

        if w <= TILE_SIZE && h <= TILE_SIZE {
            return self.detect_lines_with_options(rgb_or_gray, w, h, opts);
        }

        let hw = w * h;
        let channels = if rgb_or_gray.len() == hw * 3 {
            3usize
        } else if rgb_or_gray.len() == hw {
            1usize
        } else {
            return Err(LdetError::InvalidFormat(format!(
                "expected {} (gray) or {} (RGB) bytes for {}x{}, got {}",
                hw,
                hw * 3,
                w,
                h,
                rgb_or_gray.len()
            )));
        };

        enum TileTask {
            Global { gw: usize, gh: usize },
            Crop { x0: usize, y0: usize, tw: usize, th: usize },
        }

        let xs = sliding_window_starts(w, TILE_SIZE, TILE_OVERLAP);
        let ys = sliding_window_starts(h, TILE_SIZE, TILE_OVERLAP);
        let mut tasks = Vec::with_capacity(xs.len() * ys.len() + 1);

        for &y0 in &ys {
            let th = TILE_SIZE.min(h - y0);
            if th == 0 {
                continue;
            }
            for &x0 in &xs {
                let tw = TILE_SIZE.min(w - x0);
                if tw == 0 {
                    continue;
                }
                if tile_has_contrast(rgb_or_gray, w, x0, y0, tw, th, channels) {
                    tasks.push(TileTask::Crop { x0, y0, tw, th });
                }
            }
        }

        if tasks.is_empty() {
            return Ok(Vec::new());
        }

        // Add 1 coarse global pass whenever max(w, h) > TILE_SIZE so giant 80-150px
        // headlines/memes are also caught on any window aspect ratio.
        if w > TILE_SIZE || h > TILE_SIZE {
            let g_scale = TILE_SIZE as f32 / (w.max(h) as f32);
            let gw = ((w as f32 * g_scale).round() as usize).max(16);
            let gh = ((h as f32 * g_scale).round() as usize).max(16);
            tasks.push(TileTask::Global { gw, gh });
        }

        let run_task = |det: &Self,
                        task: &TileTask,
                        scratch: &mut ScratchBuffers,
                        parallel_inner: bool|
         -> Result<Vec<DetectedLineRegion>, LdetError> {
            match *task {
                TileTask::Global { gw, gh } => {
                    let global_buf = resize_bilinear_u8(rgb_or_gray, w, h, gw, gh, channels);
                    let regs = det.detect_lines_with_scratch(
                        &global_buf,
                        gw,
                        gh,
                        opts,
                        scratch,
                        parallel_inner,
                    )?;
                    let sx = w as f32 / gw as f32;
                    let sy = h as f32 / gh as f32;
                    Ok(regs
                        .into_iter()
                        .map(|r| map_region_to_global(r, 0, 0, sx, sy, w as i32, h as i32))
                        .collect())
                }
                TileTask::Crop { x0, y0, tw, th } => {
                    let crop = crop_u8(rgb_or_gray, w, x0, y0, tw, th, channels);
                    let regs = det.detect_lines_with_scratch(
                        &crop,
                        tw,
                        th,
                        opts,
                        scratch,
                        parallel_inner,
                    )?;
                    Ok(regs
                        .into_iter()
                        .map(|r| {
                            map_region_to_global(
                                r,
                                x0 as i32,
                                y0 as i32,
                                1.0,
                                1.0,
                                w as i32,
                                h as i32,
                            )
                        })
                        .collect())
                }
            }
        };

        // Reuse a single ScratchBuffers across all tiles with inner conv/GEMM parallelism
        // so peak working set stays ~1x tile scratch instead of N_threads x tile scratch.
        let mut scratch = std::mem::take(&mut self.scratch);
        let mut all_regions: Vec<DetectedLineRegion> = Vec::new();
        let res: Result<(), LdetError> = (|| {
            for task in &tasks {
                let regs = run_task(self, task, &mut scratch, true)?;
                all_regions.extend(regs);
            }
            Ok(())
        })();
        self.scratch = scratch;
        res?;

        Ok(merge_tiled_regions(all_regions, 0.8, 0.5))
    }

    /// Run forward pass on a `[3, H, W]` float32 tensor, returning `(logits_4ch, out_h, out_w)`.
    pub fn predict_chw(&mut self, x_chw: &[f32], h: usize, w: usize) -> (Vec<f32>, usize, usize) {
        let mut scratch = std::mem::take(&mut self.scratch);
        scratch.buf_a.clear();
        scratch.buf_a.extend_from_slice(x_chw);
        let (out_h, out_w) = self.forward_with_scratch(h, w, &mut scratch, true);
        let out = scratch.out.clone();
        self.scratch = scratch;
        (out, out_h, out_w)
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
            &mut scratch.buf_a,
            &mut scratch.buf_b,
            &mut scratch.inv_rms,
            &mut scratch.act_q,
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
            &mut scratch.buf_a,
            &mut scratch.buf_b,
            &mut scratch.inv_rms,
            &mut scratch.act_q,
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
            &mut scratch.buf_a,
            &mut scratch.buf_b,
            &mut scratch.inv_rms,
            &mut scratch.act_q,
            parallel_inner,
        );

        // FPN (ping-pong fpn_a = p3 -> p2 -> p1, fpn_b = lat2 -> lat1)
        let fpn_ch = self.config.fpn_channels;
        conv1x1(
            &scratch.s3,
            h3 * w3,
            &self.w1x1["lat3.weight"],
            None,
            &mut scratch.fpn_a,
            &mut scratch.act_q,
            parallel_inner,
        );

        conv1x1(
            &scratch.s2,
            h2 * w2,
            &self.w1x1["lat2.weight"],
            None,
            &mut scratch.fpn_b,
            &mut scratch.act_q,
            parallel_inner,
        );
        bilinear_upsample_add(
            &scratch.fpn_a,
            fpn_ch,
            h3,
            w3,
            h2,
            w2,
            &mut scratch.fpn_b,
            &mut scratch.up_tmp,
        );
        run_fpn_fuse(
            &scratch.fpn_b,
            h2,
            w2,
            "fuse2",
            eps,
            &self.dw_w,
            &self.w1x1,
            &self.norm_w,
            &mut scratch.buf_a,
            &mut scratch.fpn_a,
            &mut scratch.inv_rms,
            &mut scratch.act_q,
            parallel_inner,
        );

        conv1x1(
            &scratch.s1,
            h1 * w1,
            &self.w1x1["lat1.weight"],
            None,
            &mut scratch.fpn_b,
            &mut scratch.act_q,
            parallel_inner,
        );
        bilinear_upsample_add(
            &scratch.fpn_a,
            fpn_ch,
            h2,
            w2,
            h1,
            w1,
            &mut scratch.fpn_b,
            &mut scratch.up_tmp,
        );
        run_fpn_fuse(
            &scratch.fpn_b,
            h1,
            w1,
            "fuse1",
            eps,
            &self.dw_w,
            &self.w1x1,
            &self.norm_w,
            &mut scratch.buf_a,
            &mut scratch.fpn_a,
            &mut scratch.inv_rms,
            &mut scratch.act_q,
            parallel_inner,
        );

        let (feat_h, feat_w) = if self.config.out_stride == 2 {
            conv1x1(
                &scratch.s0,
                h0 * w0,
                &self.w1x1["stem_skip.weight"],
                None,
                &mut scratch.buf_a,
                &mut scratch.act_q,
                parallel_inner,
            );
            bilinear_upsample_add(
                &scratch.fpn_a,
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

        // Head (reads skip from buf_a or p1 from fpn_a; writes head_h into buf_b)
        let feat_slice = if self.config.out_stride == 2 {
            &scratch.buf_a
        } else {
            &scratch.fpn_a
        };
        dw_conv3x3(
            feat_slice,
            feat_h,
            feat_w,
            &self.dw_w["head_dw.weight"],
            1,
            1,
            &mut scratch.buf_b,
            parallel_inner,
        );
        rmsnorm2d_silu_inplace(
            &mut scratch.buf_b,
            fpn_ch,
            feat_h * feat_w,
            &self.norm_w["head_norm.weight"],
            eps,
            &mut scratch.inv_rms,
        );
        conv1x1(
            &scratch.buf_b,
            feat_h * feat_w,
            &self.w1x1["head_pw.weight"],
            Some(&self.head_bias),
            &mut scratch.out,
            &mut scratch.act_q,
            parallel_inner,
        );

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
    inv_rms.clear();
    inv_rms.resize(hw, 0.0);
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
    inv_rms.clear();
    inv_rms.resize(hw, 0.0);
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

fn act_int8_chw(x: &[f32], c: usize, hw: usize, out: &mut Vec<f32>) {
    out.resize(c * hw, 0.0);
    for i in 0..hw {
        let mut amax = 0.0f32;
        for ch in 0..c {
            amax = amax.max(x[ch * hw + i].abs());
        }
        if amax > 0.0 {
            let scale_to_q = QMAX / amax;
            let scale_back = amax / QMAX;
            for ch in 0..c {
                let idx = ch * hw + i;
                let q = (x[idx] * scale_to_q)
                    .round_ties_even()
                    .clamp(-QMAX, QMAX);
                out[idx] = q * scale_back;
            }
        } else {
            for ch in 0..c {
                out[ch * hw + i] = 0.0;
            }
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
    out.clear();
    out.resize(c_out * hw_out, 0.0);

    let run_oc_range = |oc_start: usize, out_slice: &mut [f32]| {
        let n_oc = out_slice.len() / hw_out;
        for local_oc in 0..n_oc {
            let oc = oc_start + local_oc;
            let out_plane = &mut out_slice[local_oc * hw_out..(local_oc + 1) * hw_out];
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
        }
    };

    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get().min(8))
        .unwrap_or(4)
        .min(c_out);
    if parallel_inner && n_threads > 1 && c_out * hw_out >= 65536 {
        let oc_per_thread = c_out.div_ceil(n_threads);
        std::thread::scope(|s| {
            let mut rem = out.as_mut_slice();
            let mut oc_start = 0;
            while !rem.is_empty() {
                let take_oc = oc_per_thread.min(c_out - oc_start);
                let (chunk, rest) = rem.split_at_mut(take_oc * hw_out);
                rem = rest;
                let os = oc_start;
                s.spawn(move || run_oc_range(os, chunk));
                oc_start += take_oc;
            }
        });
    } else {
        run_oc_range(0, out.as_mut_slice());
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
    let c = weight.channels;
    let pad = dilation;
    let h_out = (h + 2 * pad - (2 * dilation + 1)) / stride + 1;
    let w_out = (w + 2 * pad - (2 * dilation + 1)) / stride + 1;
    let hw = h * w;
    let hw_out = h_out * w_out;

    out.clear();
    out.resize(c * hw_out, 0.0);

    let run_ch_range = |ch_start: usize, out_slice: &mut [f32]| {
        let n_ch = out_slice.len() / hw_out;
        for local_ch in 0..n_ch {
            let ch = ch_start + local_ch;
            let in_plane = &x[ch * hw..(ch + 1) * hw];
            let out_plane = &mut out_slice[local_ch * hw_out..(local_ch + 1) * hw_out];
            let w_base = ch * 9;
            for kh in 0..3 {
                let y_off = kh * dilation;
                for kw in 0..3 {
                    let x_off = kw * dilation;
                    let wv = weight.data[w_base + kh * 3 + kw];
                    for oy in 0..h_out {
                        let iy_p = oy * stride + y_off;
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
        }
    };

    if parallel_inner && c >= 8 && c * hw_out >= 65536 {
        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get().min(8))
            .unwrap_or(4)
            .min(c);
        let ch_per_thread = c.div_ceil(n_threads);
        std::thread::scope(|s| {
            let mut rem = out.as_mut_slice();
            let mut ch_start = 0;
            while !rem.is_empty() {
                let take_ch = ch_per_thread.min(c - ch_start);
                let (chunk, rest) = rem.split_at_mut(take_ch * hw_out);
                rem = rest;
                let cs = ch_start;
                s.spawn(move || run_ch_range(cs, chunk));
                ch_start += take_ch;
            }
        });
    } else {
        run_ch_range(0, out.as_mut_slice());
    }
    (h_out, w_out)
}

fn conv1x1(
    x: &[f32],
    hw: usize,
    weight: &Conv1x1Weight,
    bias: Option<&[f32]>,
    out: &mut Vec<f32>,
    act_q: &mut Vec<f32>,
    parallel_inner: bool,
) {
    let inp = if weight.is_t2 {
        act_int8_chw(x, weight.in_c, hw, act_q);
        act_q.as_slice()
    } else {
        x
    };

    out.clear();
    out.resize(weight.out_c * hw, 0.0);

    const TILE: usize = 512;
    let in_c = weight.in_c;
    let out_c = weight.out_c;

    let run_oc_range = |oc_start: usize, out_slice: &mut [f32]| {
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
                    let r = &inp[ic * hw + start..ic * hw + end];
                    for j in 0..len {
                        let x = r[j];
                        t0[j] += a0 * x;
                        t1[j] += a1 * x;
                        t2[j] += a2 * x;
                        t3[j] += a3 * x;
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
                    let r = &inp[ic * hw + start..ic * hw + end];
                    for j in 0..len {
                        out_tile[j] += wv * r[j];
                    }
                }
                start = end;
            }
            local_oc += 1;
        }
    };

    if parallel_inner && out_c >= 8 && out_c * in_c * hw >= 500_000 {
        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get().min(8))
            .unwrap_or(4)
            .min(out_c);
        let oc_per_thread = out_c.div_ceil(n_threads);
        std::thread::scope(|s| {
            let mut rem = out.as_mut_slice();
            let mut oc_start = 0;
            while !rem.is_empty() {
                let take_oc = oc_per_thread.min(out_c - oc_start);
                let (chunk, rest) = rem.split_at_mut(take_oc * hw);
                rem = rest;
                let os = oc_start;
                s.spawn(move || run_oc_range(os, chunk));
                oc_start += take_oc;
            }
        });
    } else {
        run_oc_range(0, out.as_mut_slice());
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
    act_q: &mut Vec<f32>,
    parallel_inner: bool,
) -> (usize, usize) {
    let use_residual = stride == 1 && in_ch == out_ch;
    let mid_ch = in_ch * expand_ratio;

    let (dw_in, dw_c): (&[f32], usize) = if mid_ch != in_ch {
        let exp_w = &w1x1[&format!("{prefix}.expand.0.weight")];
        let exp_n = &norm_w[&format!("{prefix}.expand.1.weight")];
        conv1x1(x, h * w, exp_w, None, tmp_a, act_q, parallel_inner);
        rmsnorm2d_silu_inplace(tmp_a, mid_ch, h * w, exp_n, eps, inv_rms);
        (tmp_a.as_slice(), mid_ch)
    } else {
        (x, in_ch)
    };

    let dw_weight = &dw_w[&format!("{prefix}.dw.0.weight")];
    let dw_norm = &norm_w[&format!("{prefix}.dw.1.weight")];
    let (h_out, w_out) = dw_conv3x3(
        dw_in,
        h,
        w,
        dw_weight,
        stride,
        dilation,
        tmp_b,
        parallel_inner,
    );
    rmsnorm2d_silu_inplace(tmp_b, dw_c, h_out * w_out, dw_norm, eps, inv_rms);

    let proj_w = &w1x1[&format!("{prefix}.project.0.weight")];
    let proj_n = &norm_w[&format!("{prefix}.project.1.weight")];
    conv1x1(tmp_b, h_out * w_out, proj_w, None, out, act_q, parallel_inner);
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
    tmp_a: &mut Vec<f32>,
    tmp_b: &mut Vec<f32>,
    inv_rms: &mut Vec<f32>,
    act_q: &mut Vec<f32>,
    parallel_inner: bool,
) -> (usize, usize) {
    let mut cur_h = h;
    let mut cur_w = w;
    let mut prev = Vec::new();

    for idx in 0..num_blocks {
        let stride = if idx == 0 { 2 } else { 1 };
        let dilation = if dilate_last && idx == num_blocks - 1 {
            2
        } else {
            1
        };
        let blk_in = if idx == 0 { in_ch } else { out_ch };
        let prefix = format!("{stage_name}.{idx}");
        let inp: &[f32] = if idx == 0 { x } else { &prev };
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
            act_q,
            parallel_inner,
        );
        cur_h = nh;
        cur_w = nw;
        if idx + 1 < num_blocks {
            prev.clear();
            prev.extend_from_slice(stage_out);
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
    act_q: &mut Vec<f32>,
    parallel_inner: bool,
) {
    let dw = &dw_w[&format!("{prefix}.dw.weight")];
    let pw = &w1x1[&format!("{prefix}.pw.weight")];
    let norm = &norm_w[&format!("{prefix}.norm.weight")];
    dw_conv3x3(x, h, w, dw, 1, 1, tmp, parallel_inner);
    conv1x1(tmp, h * w, pw, None, out, act_q, parallel_inner);
    rmsnorm2d_silu_inplace(out, pw.out_c, h * w, norm, eps, inv_rms);
}

/// Find the `(cols, rows)` tile grid whose aspect ratio `cols / rows` best matches `aspect`,
/// constrained to `min_tiles <= cols * rows <= max_tiles` (ported from DeepSeek-OCR-2 `image_process.py`).
pub fn find_closest_aspect_ratio(aspect: f32, min_tiles: usize, max_tiles: usize) -> (usize, usize) {
    if max_tiles == 0 || min_tiles > max_tiles || !aspect.is_finite() || aspect <= 0.0 {
        return (1, 1);
    }
    let min_t = min_tiles.max(1);
    let mut candidates: Vec<(usize, usize)> = Vec::new();
    for total in min_t..=max_tiles {
        for cols in 1..=total {
            if total % cols == 0 {
                let rows = total / cols;
                candidates.push((cols, rows));
            }
        }
    }
    if candidates.is_empty() {
        return (1, 1);
    }

    let mut best = candidates[0];
    let mut best_diff = f32::INFINITY;
    for &(cols, rows) in &candidates {
        let ratio = cols as f32 / rows as f32;
        let diff = (aspect - ratio).abs();
        if diff < best_diff {
            best_diff = diff;
            best = (cols, rows);
        }
    }
    best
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

/// Fast strided luminance min/max check (`step = 8`) to skip blank/low-variance tiles
/// (`max_luma - min_luma < 12`) in `< 0.05 ms` before running FPN.
fn tile_has_contrast(
    src: &[u8],
    src_w: usize,
    x0: usize,
    y0: usize,
    tw: usize,
    th: usize,
    channels: usize,
) -> bool {
    const STEP: usize = 8;
    const MIN_LUMA_RANGE: u8 = 12;
    let mut min_luma = u8::MAX;
    let mut max_luma = u8::MIN;
    let mut y = 0usize;
    while y < th {
        let row_base = (y0 + y) * src_w + x0;
        let mut x = 0usize;
        while x < tw {
            let idx = (row_base + x) * channels;
            let luma = if channels == 3 {
                ((77u32 * src[idx] as u32
                    + 150u32 * src[idx + 1] as u32
                    + 29u32 * src[idx + 2] as u32)
                    >> 8) as u8
            } else {
                src[idx]
            };
            if luma < min_luma {
                min_luma = luma;
            }
            if luma > max_luma {
                max_luma = luma;
            }
            if max_luma.saturating_sub(min_luma) >= MIN_LUMA_RANGE {
                return true;
            }
            x += STEP;
        }
        y += STEP;
    }
    false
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

fn map_region_to_global(
    mut reg: DetectedLineRegion,
    offset_x: i32,
    offset_y: i32,
    scale_x: f32,
    scale_y: f32,
    img_w: i32,
    img_h: i32,
) -> DetectedLineRegion {
    let x0 = ((reg.bbox_xyxy[0] as f32 * scale_x).round() as i32 + offset_x).clamp(0, img_w);
    let y0 = ((reg.bbox_xyxy[1] as f32 * scale_y).round() as i32 + offset_y).clamp(0, img_h);
    let x1 = ((reg.bbox_xyxy[2] as f32 * scale_x).round() as i32 + offset_x).clamp(0, img_w);
    let y1 = ((reg.bbox_xyxy[3] as f32 * scale_y).round() as i32 + offset_y).clamp(0, img_h);
    reg.bbox_xyxy = [x0.min(x1), y0.min(y1), x0.max(x1), y0.max(y1)];
    reg.center_xy = [
        0.5 * (reg.bbox_xyxy[0] + reg.bbox_xyxy[2]) as f32,
        0.5 * (reg.bbox_xyxy[1] + reg.bbox_xyxy[3]) as f32,
    ];
    reg.area_px = ((reg.area_px as f32) * scale_x * scale_y).round().max(1.0) as usize;
    reg
}

fn crop_u8(
    src: &[u8],
    src_w: usize,
    x0: usize,
    y0: usize,
    crop_w: usize,
    crop_h: usize,
    channels: usize,
) -> Vec<u8> {
    let mut out = vec![0u8; crop_w * crop_h * channels];
    let row_bytes = crop_w * channels;
    for y in 0..crop_h {
        let src_off = ((y0 + y) * src_w + x0) * channels;
        let dst_off = y * row_bytes;
        out[dst_off..dst_off + row_bytes].copy_from_slice(&src[src_off..src_off + row_bytes]);
    }
    out
}

fn resize_bilinear_u8(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
    channels: usize,
) -> Vec<u8> {
    let mut out = vec![0u8; dst_w * dst_h * channels];
    let scale_x = src_w as f32 / dst_w as f32;
    let scale_y = src_h as f32 / dst_h as f32;
    for dy in 0..dst_h {
        let sy = ((dy as f32 + 0.5) * scale_y - 0.5).clamp(0.0, (src_h - 1) as f32);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(src_h - 1);
        let fy = sy - y0 as f32;
        for dx in 0..dst_w {
            let sx = ((dx as f32 + 0.5) * scale_x - 0.5).clamp(0.0, (src_w - 1) as f32);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(src_w - 1);
            let fx = sx - x0 as f32;
            let dst_base = (dy * dst_w + dx) * channels;
            for ch in 0..channels {
                let p00 = src[(y0 * src_w + x0) * channels + ch] as f32;
                let p01 = src[(y0 * src_w + x1) * channels + ch] as f32;
                let p10 = src[(y1 * src_w + x0) * channels + ch] as f32;
                let p11 = src[(y1 * src_w + x1) * channels + ch] as f32;
                let top = p00 + fx * (p01 - p00);
                let bot = p10 + fx * (p11 - p10);
                out[dst_base + ch] = (top + fy * (bot - top)).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}
