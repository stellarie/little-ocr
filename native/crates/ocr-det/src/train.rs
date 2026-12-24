use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use ab_glyph::{Font, FontVec, PxScale, ScaleFont};
use ocr_render::image_ops::jpeg_roundtrip;
use ocr_render::{BackgroundBank, FontBank};
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;

use crate::ldet::{LdetConfig, LdetError, LdetFile, LdetHeader, LdetTensor, TensorFormat};

const JP_CORPUS_CHARS: &[char] = &[
    'あ', 'い', 'う', 'え', 'お', 'か', 'き', 'く', 'け', 'こ', 'さ', 'し', 'す', 'せ', 'そ', 'た',
    'ち', 'つ', 'て', 'と', 'な', 'に', 'ぬ', 'ね', 'の', 'は', 'ひ', 'ふ', 'へ', 'ほ', 'ま', 'み',
    'む', 'め', 'も', 'や', 'ゆ', 'よ', 'ら', 'り', 'る', 'れ', 'ろ', 'わ', 'を', 'ん', 'が', 'ぎ',
    'ぐ', 'げ', 'ご', 'ざ', 'じ', 'ず', 'ぜ', 'ぞ', 'だ', 'で', 'ど', 'ば', 'び', 'ぶ', 'べ', 'ぼ',
    'ぱ', 'ぴ', 'ぷ', 'ぺ', 'ぽ', 'っ', 'ゃ', 'ゅ', 'ょ', 'ア', 'イ', 'ウ', 'エ', 'オ', 'カ', 'キ',
    'ク', 'ケ', 'コ', 'サ', 'シ', 'ス', 'セ', 'ソ', 'タ', 'チ', 'ツ', 'テ', 'ト', 'ナ', 'ニ', 'ヌ',
    'ネ', 'ノ', 'ハ', 'ヒ', 'フ', 'ヘ', 'ホ', 'マ', 'ミ', 'ム', 'メ', 'モ', 'ヤ', 'ユ', 'ヨ', 'ラ',
    'リ', 'ル', 'レ', 'ロ', 'ワ', 'ン', 'ー', '、', '。', '「', '」', '！', '？', '一', '二', '三',
    '四', '五', '六', '七', '八', '九', '十', '人', '日', '月', '火', '水', '木', '金', '土', '山',
    '川', '空', '海', '花', '風', '雨', '雪', '光', '影', '心', '声', '夢', '時', '間', '世', '界',
    '学', '校', '先', '生', '友', '達', '家', '族', '今', '明', '昨', '年', '朝', '昼', '夜', '春',
    '夏', '秋', '冬', '東', '西', '南', '北', '中', '大', '小', '高', '安', '新', '古', '長', '短',
    '白', '黒', '赤', '青', '緑', '黄', '見', '聞', '言', '話', '思', '知', '行', '来', '帰', '食',
    '飲', '読', '書', '書', '作', '使', '持', '待', '立', '座', '歩', '走', '笑', '泣', '怒', '喜',
    '愛', '恋', '希', '望', '約', '束', '秘', '密', '記', '憶', '運', '命', '奇', '跡', '魔', '法',
    '剣', '盾', '勇', '者', '王', '国', '城', '森', '道', '星', '神', '魂', '力', '戦', '勝', '負',
];

const KANKEN_KANJI: &[char] = &[
    '一', '期', '一', '会', '花', '鳥', '風', '月', '四', '面', '楚', '歌', '電', '光', '石', '火',
    '以', '心', '伝', '心', '温', '故', '知', '新', '起', '承', '転', '結', '自', '画', '自', '賛',
    '百', '発', '百', '中', '単', '刀', '直', '入', '大', '同', '小', '異', '明', '鏡', '止', '水',
    '臥', '薪', '嘗', '胆', '切', '磋', '琢', '磨', '日', '進', '月', '歩', '公', '明', '正', '大',
];

#[derive(Debug, Clone)]
pub struct DetTrainConfig {
    pub steps: usize,
    pub batch_size: usize,
    pub lr: f32,
    pub min_lr: f32,
    pub weight_decay: f32,
    pub grad_clip: f32,
    pub mask_weight: f32,
    pub kernel_weight: f32,
    pub orient_weight: f32,
    pub width: usize,
    pub height: usize,
    pub seed: u64,
    pub log_every: usize,
}

impl Default for DetTrainConfig {
    fn default() -> Self {
        Self {
            steps: 300,
            batch_size: 4,
            lr: 4e-4,
            min_lr: 4e-5,
            weight_decay: 1e-4,
            grad_clip: 2.0,
            mask_weight: 2.0,
            kernel_weight: 1.0,
            orient_weight: 1.0,
            width: 320,
            height: 180,
            seed: 42,
            log_every: 25,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct DetLossStats {
    pub total: f32,
    pub mask: f32,
    pub kernel: f32,
    pub orient: f32,
}

/// Trainable f32 copy of `StandaloneDetector` with exact analytical backprop + AdamW.
pub struct TrainableDetector {
    pub header: LdetHeader,
    pub formats: BTreeMap<String, TensorFormat>,
    pub shapes: BTreeMap<String, Vec<usize>>,
    pub params: BTreeMap<String, Vec<f32>>,
    pub adam_m: BTreeMap<String, Vec<f32>>,
    pub adam_v: BTreeMap<String, Vec<f32>>,
    pub step: usize,
}

impl TrainableDetector {
    pub fn from_ldet_path(path: impl AsRef<Path>) -> Result<Self, LdetError> {
        let ldet = LdetFile::load(path)?;
        Ok(Self::from_ldet(ldet))
    }

    pub fn from_ldet(ldet: LdetFile) -> Self {
        let mut formats = BTreeMap::new();
        let mut shapes = BTreeMap::new();
        let mut params = BTreeMap::new();
        let mut adam_m = BTreeMap::new();
        let mut adam_v = BTreeMap::new();
        for (name, t) in ldet.tensors {
            let n = t.data.len();
            formats.insert(name.clone(), t.format);
            shapes.insert(name.clone(), t.shape);
            params.insert(name.clone(), t.data);
            adam_m.insert(name.clone(), vec![0.0f32; n]);
            adam_v.insert(name, vec![0.0f32; n]);
        }
        Self {
            header: ldet.header,
            formats,
            shapes,
            params,
            adam_m,
            adam_v,
            step: 0,
        }
    }

    pub fn to_ldet_file(&self) -> LdetFile {
        let mut tensors = BTreeMap::new();
        for (name, data) in &self.params {
            tensors.insert(
                name.clone(),
                LdetTensor {
                    format: self.formats[name],
                    shape: self.shapes[name].clone(),
                    data: data.clone(),
                },
            );
        }
        LdetFile {
            header: self.header.clone(),
            tensors,
            file_bytes: 0,
        }
    }

    pub fn zero_grads(&self) -> BTreeMap<String, Vec<f32>> {
        self.params
            .iter()
            .map(|(k, v)| (k.clone(), vec![0.0f32; v.len()]))
            .collect()
    }

    /// Forward + backward for a single sample `(x_chw: [3, H, W], target: [4, H/2, W/2])`.
    /// Accumulates gradients into `grads` and returns `DetLossStats`.
    pub fn forward_backward_sample(
        &self,
        x_chw: &[f32],
        h: usize,
        w: usize,
        target: &[f32],
        cfg: &DetTrainConfig,
        grads: &mut BTreeMap<String, Vec<f32>>,
    ) -> DetLossStats {
        let lcfg = &self.header.config;
        let eps = lcfg.eps;
        let stem_ch = lcfg.stem_channels;
        let [c1, c2, c3] = lcfg.stage_channels;
        let [b1, b2, b3] = lcfg.stage_blocks;
        let exp = lcfg.expand_ratio;
        let fpn_ch = lcfg.fpn_channels;

        // ---- FORWARD ----
        let (s0_pre, h0, w0) = stem_conv3x3_fwd(x_chw, 3, h, w, &self.params["stem.0.weight"], stem_ch);
        let (s0, s0_inv) = rmsnorm2d_fwd(&s0_pre, stem_ch, h0 * w0, &self.params["stem.1.weight"], eps, true);

        let (s1, h1, w1, st1_cache) = stage_fwd(
            &s0, h0, w0, stem_ch, c1, b1, false, "stage1", exp, eps, &self.params,
        );
        let (s2, h2, w2, st2_cache) = stage_fwd(
            &s1, h1, w1, c1, c2, b2, false, "stage2", exp, eps, &self.params,
        );
        let (s3, h3, w3, st3_cache) = stage_fwd(
            &s2, h2, w2, c2, c3, b3, true, "stage3", exp, eps, &self.params,
        );

        // FPN
        let p3 = conv1x1_fwd(&s3, c3, h3 * w3, &self.params["lat3.weight"], fpn_ch, None);

        let mut lat2 = conv1x1_fwd(&s2, c2, h2 * w2, &self.params["lat2.weight"], fpn_ch, None);
        bilinear_upsample_add_fwd(&p3, fpn_ch, h3, w3, h2, w2, &mut lat2);
        let (p2, fuse2_cache) = fpn_fuse_fwd(&lat2, fpn_ch, h2, w2, "fuse2", eps, &self.params);

        let mut lat1 = conv1x1_fwd(&s1, c1, h1 * w1, &self.params["lat1.weight"], fpn_ch, None);
        bilinear_upsample_add_fwd(&p2, fpn_ch, h2, w2, h1, w1, &mut lat1);
        let (p1, fuse1_cache) = fpn_fuse_fwd(&lat1, fpn_ch, h1, w1, "fuse1", eps, &self.params);

        let (feat, feat_h, feat_w) = if lcfg.out_stride == 2 {
            let mut skip = conv1x1_fwd(&s0, stem_ch, h0 * w0, &self.params["stem_skip.weight"], fpn_ch, None);
            bilinear_upsample_add_fwd(&p1, fpn_ch, h1, w1, h0, w0, &mut skip);
            (skip, h0, w0)
        } else {
            (p1.clone(), h1, w1)
        };

        // Head
        let (head_dw_out, _, _) = dw_conv3x3_fwd(
            &feat, fpn_ch, feat_h, feat_w, &self.params["head_dw.weight"], 1, 1,
        );
        let (head_act, head_inv) = rmsnorm2d_fwd(
            &head_dw_out, fpn_ch, feat_h * feat_w, &self.params["head_norm.weight"], eps, true,
        );
        let out = conv1x1_fwd(
            &head_act,
            fpn_ch,
            feat_h * feat_w,
            &self.params["head_pw.weight"],
            lcfg.out_channels,
            Some(&self.params["head_pw.bias"]),
        );

        // ---- LOSS ----
        let (loss_stats, d_out) = det_loss_and_grad(
            &out,
            target,
            feat_h * feat_w,
            cfg.mask_weight,
            cfg.kernel_weight,
            cfg.orient_weight,
        );

        // ---- BACKWARD ----
        // Head
        let mut d_head_act = vec![0.0f32; head_act.len()];
        let mut d_head_bias = vec![0.0f32; lcfg.out_channels];
        conv1x1_bwd(
            &head_act,
            &self.params["head_pw.weight"],
            &d_out,
            fpn_ch,
            lcfg.out_channels,
            feat_h * feat_w,
            &mut d_head_act,
            grads.get_mut("head_pw.weight").unwrap(),
            Some(&mut d_head_bias),
        );
        let gb = grads.get_mut("head_pw.bias").unwrap();
        for (dst, src) in gb.iter_mut().zip(d_head_bias.iter()) {
            *dst += *src;
        }
        let mut d_head_dw_out = vec![0.0f32; head_dw_out.len()];
        rmsnorm2d_bwd(
            &head_dw_out,
            &head_inv,
            &self.params["head_norm.weight"],
            &d_head_act,
            fpn_ch,
            feat_h * feat_w,
            true,
            &mut d_head_dw_out,
            grads.get_mut("head_norm.weight").unwrap(),
        );
        let mut d_feat = vec![0.0f32; feat.len()];
        dw_conv3x3_bwd(
            &feat,
            &self.params["head_dw.weight"],
            &d_head_dw_out,
            fpn_ch,
            feat_h,
            feat_w,
            1,
            1,
            &mut d_feat,
            grads.get_mut("head_dw.weight").unwrap(),
        );

        // Skip / FPN
        let mut d_s0 = vec![0.0f32; s0.len()];
        let mut d_p1 = vec![0.0f32; p1.len()];
        if lcfg.out_stride == 2 {
            bilinear_upsample_add_bwd(&d_feat, fpn_ch, h1, w1, h0, w0, &mut d_p1);
            conv1x1_bwd(
                &s0,
                &self.params["stem_skip.weight"],
                &d_feat,
                stem_ch,
                fpn_ch,
                h0 * w0,
                &mut d_s0,
                grads.get_mut("stem_skip.weight").unwrap(),
                None,
            );
        } else {
            d_p1.copy_from_slice(&d_feat);
        }

        let d_lat1 = fpn_fuse_bwd(
            &lat1,
            &fuse1_cache,
            &d_p1,
            fpn_ch,
            h1,
            w1,
            "fuse1",
            &self.params,
            grads,
        );
        let mut d_p2 = vec![0.0f32; p2.len()];
        bilinear_upsample_add_bwd(&d_lat1, fpn_ch, h2, w2, h1, w1, &mut d_p2);
        let mut d_s1 = vec![0.0f32; s1.len()];
        conv1x1_bwd(
            &s1,
            &self.params["lat1.weight"],
            &d_lat1,
            c1,
            fpn_ch,
            h1 * w1,
            &mut d_s1,
            grads.get_mut("lat1.weight").unwrap(),
            None,
        );

        let d_lat2 = fpn_fuse_bwd(
            &lat2,
            &fuse2_cache,
            &d_p2,
            fpn_ch,
            h2,
            w2,
            "fuse2",
            &self.params,
            grads,
        );
        let mut d_p3 = vec![0.0f32; p3.len()];
        bilinear_upsample_add_bwd(&d_lat2, fpn_ch, h3, w3, h2, w2, &mut d_p3);
        let mut d_s2 = vec![0.0f32; s2.len()];
        conv1x1_bwd(
            &s2,
            &self.params["lat2.weight"],
            &d_lat2,
            c2,
            fpn_ch,
            h2 * w2,
            &mut d_s2,
            grads.get_mut("lat2.weight").unwrap(),
            None,
        );

        let mut d_s3 = vec![0.0f32; s3.len()];
        conv1x1_bwd(
            &s3,
            &self.params["lat3.weight"],
            &d_p3,
            c3,
            fpn_ch,
            h3 * w3,
            &mut d_s3,
            grads.get_mut("lat3.weight").unwrap(),
            None,
        );

        // Stages 3 -> 2 -> 1
        let d_s2_from_s3 = stage_bwd(&st3_cache, &d_s3, "stage3", &self.params, grads);
        for (a, b) in d_s2.iter_mut().zip(d_s2_from_s3.iter()) {
            *a += *b;
        }
        let d_s1_from_s2 = stage_bwd(&st2_cache, &d_s2, "stage2", &self.params, grads);
        for (a, b) in d_s1.iter_mut().zip(d_s1_from_s2.iter()) {
            *a += *b;
        }
        let d_s0_from_s1 = stage_bwd(&st1_cache, &d_s1, "stage1", &self.params, grads);
        for (a, b) in d_s0.iter_mut().zip(d_s0_from_s1.iter()) {
            *a += *b;
        }

        // Stem
        let mut d_s0_pre = vec![0.0f32; s0_pre.len()];
        rmsnorm2d_bwd(
            &s0_pre,
            &s0_inv,
            &self.params["stem.1.weight"],
            &d_s0,
            stem_ch,
            h0 * w0,
            true,
            &mut d_s0_pre,
            grads.get_mut("stem.1.weight").unwrap(),
        );
        stem_conv3x3_bwd_weight(
            x_chw,
            3,
            h,
            w,
            &d_s0_pre,
            stem_ch,
            h0,
            w0,
            grads.get_mut("stem.0.weight").unwrap(),
        );

        loss_stats
    }

    pub fn adamw_step(
        &mut self,
        grads: &BTreeMap<String, Vec<f32>>,
        inv_batch: f32,
        lr: f32,
        weight_decay: f32,
        grad_clip: f32,
    ) {
        self.step += 1;
        let beta1 = 0.9f32;
        let beta2 = 0.999f32;
        let eps = 1e-8f32;
        let bc1 = 1.0 - beta1.powi(self.step as i32);
        let bc2 = 1.0 - beta2.powi(self.step as i32);

        let mut norm_sq = 0.0f64;
        for g in grads.values() {
            for &v in g {
                let gv = (v * inv_batch) as f64;
                norm_sq += gv * gv;
            }
        }
        let gnorm = norm_sq.sqrt() as f32;
        let clip_scale = if grad_clip > 0.0 && gnorm > grad_clip {
            grad_clip / gnorm
        } else {
            1.0
        };

        for (name, p) in self.params.iter_mut() {
            let g = &grads[name];
            let m = self.adam_m.get_mut(name).unwrap();
            let v = self.adam_v.get_mut(name).unwrap();
            let is_decay = !name.ends_with(".bias") && !name.contains("norm") && !name.ends_with(".1.weight");
            for i in 0..p.len() {
                let gi = g[i] * inv_batch * clip_scale;
                if !gi.is_finite() {
                    continue;
                }
                m[i] = beta1 * m[i] + (1.0 - beta1) * gi;
                v[i] = beta2 * v[i] + (1.0 - beta2) * gi * gi;
                let m_hat = m[i] / bc1;
                let v_hat = v[i] / bc2;
                if is_decay {
                    p[i] *= 1.0 - lr * weight_decay;
                }
                p[i] -= lr * m_hat / (v_hat.sqrt() + eps);
            }
        }
    }
}

// ---------------- Primitive Forward / Backward Ops ----------------

#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x.clamp(-60.0, 60.0)).exp())
}

fn rmsnorm2d_fwd(
    x: &[f32],
    c: usize,
    hw: usize,
    weight: &[f32],
    eps: f32,
    apply_silu: bool,
) -> (Vec<f32>, Vec<f32>) {
    let mut inv_rms = vec![0.0f32; hw];
    for ch in 0..c {
        let plane = &x[ch * hw..(ch + 1) * hw];
        for i in 0..hw {
            inv_rms[i] += plane[i] * plane[i];
        }
    }
    let inv_c = 1.0 / c as f32;
    for v in &mut inv_rms {
        *v = 1.0 / (*v * inv_c + eps).sqrt();
    }
    let mut out = vec![0.0f32; c * hw];
    for ch in 0..c {
        let w = weight[ch];
        let in_p = &x[ch * hw..(ch + 1) * hw];
        let out_p = &mut out[ch * hw..(ch + 1) * hw];
        if apply_silu {
            for i in 0..hw {
                let v = in_p[i] * inv_rms[i] * w;
                out_p[i] = v * sigmoid(v);
            }
        } else {
            for i in 0..hw {
                out_p[i] = in_p[i] * inv_rms[i] * w;
            }
        }
    }
    (out, inv_rms)
}

#[allow(clippy::too_many_arguments)]
fn rmsnorm2d_bwd(
    x: &[f32],
    inv_rms: &[f32],
    weight: &[f32],
    d_out: &[f32],
    c: usize,
    hw: usize,
    apply_silu: bool,
    d_x: &mut [f32],
    d_w: &mut [f32],
) {
    let mut dot = vec![0.0f32; hw];
    let mut d_u = vec![0.0f32; c * hw];

    for ch in 0..c {
        let w = weight[ch];
        let x_p = &x[ch * hw..(ch + 1) * hw];
        let do_p = &d_out[ch * hw..(ch + 1) * hw];
        let du_p = &mut d_u[ch * hw..(ch + 1) * hw];
        let mut dw_acc = 0.0f64;
        for i in 0..hw {
            let xn = x_p[i] * inv_rms[i];
            let v = xn * w;
            let dv = if apply_silu {
                let s = sigmoid(v);
                do_p[i] * (s + v * s * (1.0 - s))
            } else {
                do_p[i]
            };
            dw_acc += (dv * xn) as f64;
            let u = dv * w;
            du_p[i] = u;
            dot[i] += u * x_p[i];
        }
        d_w[ch] += dw_acc as f32;
    }

    let inv_c = 1.0 / c as f32;
    for ch in 0..c {
        let x_p = &x[ch * hw..(ch + 1) * hw];
        let du_p = &d_u[ch * hw..(ch + 1) * hw];
        let dx_p = &mut d_x[ch * hw..(ch + 1) * hw];
        for i in 0..hw {
            let ir = inv_rms[i];
            dx_p[i] += ir * (du_p[i] - x_p[i] * ir * ir * inv_c * dot[i]);
        }
    }
}

fn stem_conv3x3_fwd(
    x: &[f32],
    c_in: usize,
    h: usize,
    w: usize,
    weight: &[f32],
    c_out: usize,
) -> (Vec<f32>, usize, usize) {
    let h_out = (h + 2 - 3) / 2 + 1;
    let w_out = (w + 2 - 3) / 2 + 1;
    let hw_out = h_out * w_out;
    let mut out = vec![0.0f32; c_out * hw_out];
    for oc in 0..c_out {
        let out_p = &mut out[oc * hw_out..(oc + 1) * hw_out];
        for ic in 0..c_in {
            let in_p = &x[ic * h * w..(ic + 1) * h * w];
            let wb = (oc * c_in + ic) * 9;
            for kh in 0..3 {
                for kw in 0..3 {
                    let wv = weight[wb + kh * 3 + kw];
                    for oy in 0..h_out {
                        let iy = oy * 2 + kh;
                        if iy == 0 || iy > h {
                            continue;
                        }
                        let in_r = &in_p[(iy - 1) * w..iy * w];
                        let out_r = &mut out_p[oy * w_out..(oy + 1) * w_out];
                        let ox_s = if kw == 0 { 1 } else { 0 };
                        let ox_e = if kw == 2 && (w_out - 1) * 2 + 2 > w {
                            w_out - 1
                        } else {
                            w_out
                        };
                        for ox in ox_s..ox_e {
                            out_r[ox] += wv * in_r[ox * 2 + kw - 1];
                        }
                    }
                }
            }
        }
    }
    (out, h_out, w_out)
}

#[allow(clippy::too_many_arguments)]
fn stem_conv3x3_bwd_weight(
    x: &[f32],
    c_in: usize,
    h: usize,
    w: usize,
    d_out: &[f32],
    c_out: usize,
    h_out: usize,
    w_out: usize,
    d_weight: &mut [f32],
) {
    let hw_out = h_out * w_out;
    for oc in 0..c_out {
        let do_p = &d_out[oc * hw_out..(oc + 1) * hw_out];
        for ic in 0..c_in {
            let in_p = &x[ic * h * w..(ic + 1) * h * w];
            let wb = (oc * c_in + ic) * 9;
            for kh in 0..3 {
                for kw in 0..3 {
                    let mut acc = 0.0f64;
                    for oy in 0..h_out {
                        let iy = oy * 2 + kh;
                        if iy == 0 || iy > h {
                            continue;
                        }
                        let in_r = &in_p[(iy - 1) * w..iy * w];
                        let do_r = &do_p[oy * w_out..(oy + 1) * w_out];
                        let ox_s = if kw == 0 { 1 } else { 0 };
                        let ox_e = if kw == 2 && (w_out - 1) * 2 + 2 > w {
                            w_out - 1
                        } else {
                            w_out
                        };
                        for ox in ox_s..ox_e {
                            acc += (do_r[ox] * in_r[ox * 2 + kw - 1]) as f64;
                        }
                    }
                    d_weight[wb + kh * 3 + kw] += acc as f32;
                }
            }
        }
    }
}

fn conv1x1_fwd(
    x: &[f32],
    in_c: usize,
    hw: usize,
    weight: &[f32],
    out_c: usize,
    bias: Option<&[f32]>,
) -> Vec<f32> {
    let mut out = vec![0.0f32; out_c * hw];
    for oc in 0..out_c {
        let out_p = &mut out[oc * hw..(oc + 1) * hw];
        if let Some(b) = bias {
            out_p.fill(b[oc]);
        }
        let w_row = &weight[oc * in_c..(oc + 1) * in_c];
        for ic in 0..in_c {
            let wv = w_row[ic];
            let in_p = &x[ic * hw..(ic + 1) * hw];
            for i in 0..hw {
                out_p[i] += wv * in_p[i];
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn conv1x1_bwd(
    x: &[f32],
    weight: &[f32],
    d_out: &[f32],
    in_c: usize,
    out_c: usize,
    hw: usize,
    d_x: &mut [f32],
    d_w: &mut [f32],
    mut d_b: Option<&mut [f32]>,
) {
    for oc in 0..out_c {
        let do_p = &d_out[oc * hw..(oc + 1) * hw];
        if let Some(ref mut db) = d_b {
            let mut s = 0.0f64;
            for &v in do_p {
                s += v as f64;
            }
            db[oc] += s as f32;
        }
        let w_row = &weight[oc * in_c..(oc + 1) * in_c];
        let dw_row = &mut d_w[oc * in_c..(oc + 1) * in_c];
        for ic in 0..in_c {
            let in_p = &x[ic * hw..(ic + 1) * hw];
            let dx_p = &mut d_x[ic * hw..(ic + 1) * hw];
            let wv = w_row[ic];
            let mut acc = 0.0f64;
            for i in 0..hw {
                let dov = do_p[i];
                acc += (dov * in_p[i]) as f64;
                dx_p[i] += wv * dov;
            }
            dw_row[ic] += acc as f32;
        }
    }
}

fn dw_conv3x3_fwd(
    x: &[f32],
    c: usize,
    h: usize,
    w: usize,
    weight: &[f32],
    stride: usize,
    dilation: usize,
) -> (Vec<f32>, usize, usize) {
    let pad = dilation;
    let h_out = (h + 2 * pad - (2 * dilation + 1)) / stride + 1;
    let w_out = (w + 2 * pad - (2 * dilation + 1)) / stride + 1;
    let hw = h * w;
    let hw_out = h_out * w_out;
    let mut out = vec![0.0f32; c * hw_out];
    for ch in 0..c {
        let in_p = &x[ch * hw..(ch + 1) * hw];
        let out_p = &mut out[ch * hw_out..(ch + 1) * hw_out];
        let wb = ch * 9;
        for kh in 0..3 {
            let y_off = kh * dilation;
            for kw in 0..3 {
                let x_off = kw * dilation;
                let wv = weight[wb + kh * 3 + kw];
                for oy in 0..h_out {
                    let iy_p = oy * stride + y_off;
                    if iy_p < pad || iy_p >= h + pad {
                        continue;
                    }
                    let in_r = &in_p[(iy_p - pad) * w..(iy_p - pad + 1) * w];
                    let out_r = &mut out_p[oy * w_out..(oy + 1) * w_out];
                    for ox in 0..w_out {
                        let ix_p = ox * stride + x_off;
                        if ix_p < pad || ix_p >= w + pad {
                            continue;
                        }
                        out_r[ox] += wv * in_r[ix_p - pad];
                    }
                }
            }
        }
    }
    (out, h_out, w_out)
}

#[allow(clippy::too_many_arguments)]
fn dw_conv3x3_bwd(
    x: &[f32],
    weight: &[f32],
    d_out: &[f32],
    c: usize,
    h: usize,
    w: usize,
    stride: usize,
    dilation: usize,
    d_x: &mut [f32],
    d_w: &mut [f32],
) {
    let pad = dilation;
    let h_out = (h + 2 * pad - (2 * dilation + 1)) / stride + 1;
    let w_out = (w + 2 * pad - (2 * dilation + 1)) / stride + 1;
    let hw = h * w;
    let hw_out = h_out * w_out;
    for ch in 0..c {
        let in_p = &x[ch * hw..(ch + 1) * hw];
        let dx_p = &mut d_x[ch * hw..(ch + 1) * hw];
        let do_p = &d_out[ch * hw_out..(ch + 1) * hw_out];
        let wb = ch * 9;
        for kh in 0..3 {
            let y_off = kh * dilation;
            for kw in 0..3 {
                let x_off = kw * dilation;
                let wv = weight[wb + kh * 3 + kw];
                let mut w_acc = 0.0f64;
                for oy in 0..h_out {
                    let iy_p = oy * stride + y_off;
                    if iy_p < pad || iy_p >= h + pad {
                        continue;
                    }
                    let iy = iy_p - pad;
                    let in_r = &in_p[iy * w..(iy + 1) * w];
                    let dx_r = &mut dx_p[iy * w..(iy + 1) * w];
                    let do_r = &do_p[oy * w_out..(oy + 1) * w_out];
                    for ox in 0..w_out {
                        let ix_p = ox * stride + x_off;
                        if ix_p < pad || ix_p >= w + pad {
                            continue;
                        }
                        let ix = ix_p - pad;
                        let dov = do_r[ox];
                        w_acc += (dov * in_r[ix]) as f64;
                        dx_r[ix] += wv * dov;
                    }
                }
                d_w[wb + kh * 3 + kw] += w_acc as f32;
            }
        }
    }
}

fn bilinear_upsample_add_fwd(
    x: &[f32],
    c: usize,
    in_h: usize,
    in_w: usize,
    out_h: usize,
    out_w: usize,
    dst: &mut [f32],
) {
    if in_h == out_h && in_w == out_w {
        for (d, &s) in dst.iter_mut().zip(x.iter()) {
            *d += s;
        }
        return;
    }
    let scale_y = in_h as f32 / out_h as f32;
    let scale_x = in_w as f32 / out_w as f32;
    let in_hw = in_h * in_w;
    let out_hw = out_h * out_w;
    for ch in 0..c {
        let in_p = &x[ch * in_hw..(ch + 1) * in_hw];
        let dst_p = &mut dst[ch * out_hw..(ch + 1) * out_hw];
        for oy in 0..out_h {
            let cy = ((oy as f32 + 0.5) * scale_y - 0.5).clamp(0.0, (in_h - 1) as f32);
            let y0 = cy.floor() as usize;
            let y1 = (y0 + 1).min(in_h - 1);
            let wy1 = cy - y0 as f32;
            let wy0 = 1.0 - wy1;
            for ox in 0..out_w {
                let cx = ((ox as f32 + 0.5) * scale_x - 0.5).clamp(0.0, (in_w - 1) as f32);
                let x0 = cx.floor() as usize;
                let x1 = (x0 + 1).min(in_w - 1);
                let wx1 = cx - x0 as f32;
                let wx0 = 1.0 - wx1;
                let v = wy0 * (wx0 * in_p[y0 * in_w + x0] + wx1 * in_p[y0 * in_w + x1])
                    + wy1 * (wx0 * in_p[y1 * in_w + x0] + wx1 * in_p[y1 * in_w + x1]);
                dst_p[oy * out_w + ox] += v;
            }
        }
    }
}

fn bilinear_upsample_add_bwd(
    d_dst: &[f32],
    c: usize,
    in_h: usize,
    in_w: usize,
    out_h: usize,
    out_w: usize,
    d_x: &mut [f32],
) {
    if in_h == out_h && in_w == out_w {
        for (dx, &dd) in d_x.iter_mut().zip(d_dst.iter()) {
            *dx += dd;
        }
        return;
    }
    let scale_y = in_h as f32 / out_h as f32;
    let scale_x = in_w as f32 / out_w as f32;
    let in_hw = in_h * in_w;
    let out_hw = out_h * out_w;
    for ch in 0..c {
        let dd_p = &d_dst[ch * out_hw..(ch + 1) * out_hw];
        let dx_p = &mut d_x[ch * in_hw..(ch + 1) * in_hw];
        for oy in 0..out_h {
            let cy = ((oy as f32 + 0.5) * scale_y - 0.5).clamp(0.0, (in_h - 1) as f32);
            let y0 = cy.floor() as usize;
            let y1 = (y0 + 1).min(in_h - 1);
            let wy1 = cy - y0 as f32;
            let wy0 = 1.0 - wy1;
            for ox in 0..out_w {
                let cx = ((ox as f32 + 0.5) * scale_x - 0.5).clamp(0.0, (in_w - 1) as f32);
                let x0 = cx.floor() as usize;
                let x1 = (x0 + 1).min(in_w - 1);
                let wx1 = cx - x0 as f32;
                let wx0 = 1.0 - wx1;
                let g = dd_p[oy * out_w + ox];
                dx_p[y0 * in_w + x0] += g * wy0 * wx0;
                dx_p[y0 * in_w + x1] += g * wy0 * wx1;
                dx_p[y1 * in_w + x0] += g * wy1 * wx0;
                dx_p[y1 * in_w + x1] += g * wy1 * wx1;
            }
        }
    }
}

// ---------------- Block / Stage / FPN Caches ----------------

struct DwSepCache {
    inp: Vec<f32>,
    h: usize,
    w: usize,
    h_out: usize,
    w_out: usize,
    in_ch: usize,
    mid_ch: usize,
    out_ch: usize,
    stride: usize,
    dilation: usize,
    use_residual: bool,
    exp_pre: Vec<f32>,
    exp_inv: Vec<f32>,
    dw_in: Vec<f32>,
    dw_pre: Vec<f32>,
    dw_inv: Vec<f32>,
    dw_act: Vec<f32>,
    proj_pre: Vec<f32>,
    proj_inv: Vec<f32>,
}

#[allow(clippy::too_many_arguments)]
fn stage_fwd(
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
    params: &BTreeMap<String, Vec<f32>>,
) -> (Vec<f32>, usize, usize, Vec<DwSepCache>) {
    let mut cur = x.to_vec();
    let mut cur_h = h;
    let mut cur_w = w;
    let mut caches = Vec::with_capacity(num_blocks);

    for idx in 0..num_blocks {
        let stride = if idx == 0 { 2 } else { 1 };
        let dilation = if dilate_last && idx == num_blocks - 1 {
            2
        } else {
            1
        };
        let blk_in = if idx == 0 { in_ch } else { out_ch };
        let mid_ch = blk_in * expand_ratio;
        let use_residual = stride == 1 && blk_in == out_ch;
        let prefix = format!("{stage_name}.{idx}");

        let (exp_pre, exp_inv, dw_in) = if mid_ch != blk_in {
            let ep = conv1x1_fwd(
                &cur,
                blk_in,
                cur_h * cur_w,
                &params[&format!("{prefix}.expand.0.weight")],
                mid_ch,
                None,
            );
            let (ea, ei) = rmsnorm2d_fwd(
                &ep,
                mid_ch,
                cur_h * cur_w,
                &params[&format!("{prefix}.expand.1.weight")],
                eps,
                true,
            );
            (ep, ei, ea)
        } else {
            (Vec::new(), Vec::new(), cur.clone())
        };

        let (dw_pre, nh, nw) = dw_conv3x3_fwd(
            &dw_in,
            mid_ch,
            cur_h,
            cur_w,
            &params[&format!("{prefix}.dw.0.weight")],
            stride,
            dilation,
        );
        let (dw_act, dw_inv) = rmsnorm2d_fwd(
            &dw_pre,
            mid_ch,
            nh * nw,
            &params[&format!("{prefix}.dw.1.weight")],
            eps,
            true,
        );

        let proj_pre = conv1x1_fwd(
            &dw_act,
            mid_ch,
            nh * nw,
            &params[&format!("{prefix}.project.0.weight")],
            out_ch,
            None,
        );
        let (mut out, proj_inv) = rmsnorm2d_fwd(
            &proj_pre,
            out_ch,
            nh * nw,
            &params[&format!("{prefix}.project.1.weight")],
            eps,
            false,
        );
        if use_residual {
            for (o, &xi) in out.iter_mut().zip(cur.iter()) {
                *o += xi;
            }
        }

        caches.push(DwSepCache {
            inp: cur,
            h: cur_h,
            w: cur_w,
            h_out: nh,
            w_out: nw,
            in_ch: blk_in,
            mid_ch,
            out_ch,
            stride,
            dilation,
            use_residual,
            exp_pre,
            exp_inv,
            dw_in,
            dw_pre,
            dw_inv,
            dw_act,
            proj_pre,
            proj_inv,
        });
        cur = out;
        cur_h = nh;
        cur_w = nw;
    }
    (cur, cur_h, cur_w, caches)
}

fn stage_bwd(
    caches: &[DwSepCache],
    d_stage_out: &[f32],
    stage_name: &str,
    params: &BTreeMap<String, Vec<f32>>,
    grads: &mut BTreeMap<String, Vec<f32>>,
) -> Vec<f32> {
    let mut d_cur = d_stage_out.to_vec();
    for (idx, c) in caches.iter().enumerate().rev() {
        let prefix = format!("{stage_name}.{idx}");
        let mut d_proj_pre = vec![0.0f32; c.proj_pre.len()];
        rmsnorm2d_bwd(
            &c.proj_pre,
            &c.proj_inv,
            &params[&format!("{prefix}.project.1.weight")],
            &d_cur,
            c.out_ch,
            c.h_out * c.w_out,
            false,
            &mut d_proj_pre,
            grads.get_mut(&format!("{prefix}.project.1.weight")).unwrap(),
        );

        let mut d_dw_act = vec![0.0f32; c.dw_act.len()];
        conv1x1_bwd(
            &c.dw_act,
            &params[&format!("{prefix}.project.0.weight")],
            &d_proj_pre,
            c.mid_ch,
            c.out_ch,
            c.h_out * c.w_out,
            &mut d_dw_act,
            grads.get_mut(&format!("{prefix}.project.0.weight")).unwrap(),
            None,
        );

        let mut d_dw_pre = vec![0.0f32; c.dw_pre.len()];
        rmsnorm2d_bwd(
            &c.dw_pre,
            &c.dw_inv,
            &params[&format!("{prefix}.dw.1.weight")],
            &d_dw_act,
            c.mid_ch,
            c.h_out * c.w_out,
            true,
            &mut d_dw_pre,
            grads.get_mut(&format!("{prefix}.dw.1.weight")).unwrap(),
        );

        let mut d_dw_in = vec![0.0f32; c.dw_in.len()];
        dw_conv3x3_bwd(
            &c.dw_in,
            &params[&format!("{prefix}.dw.0.weight")],
            &d_dw_pre,
            c.mid_ch,
            c.h,
            c.w,
            c.stride,
            c.dilation,
            &mut d_dw_in,
            grads.get_mut(&format!("{prefix}.dw.0.weight")).unwrap(),
        );

        let mut d_inp = if c.use_residual {
            d_cur.clone()
        } else {
            vec![0.0f32; c.inp.len()]
        };

        if c.mid_ch != c.in_ch {
            let mut d_exp_pre = vec![0.0f32; c.exp_pre.len()];
            rmsnorm2d_bwd(
                &c.exp_pre,
                &c.exp_inv,
                &params[&format!("{prefix}.expand.1.weight")],
                &d_dw_in,
                c.mid_ch,
                c.h * c.w,
                true,
                &mut d_exp_pre,
                grads.get_mut(&format!("{prefix}.expand.1.weight")).unwrap(),
            );
            conv1x1_bwd(
                &c.inp,
                &params[&format!("{prefix}.expand.0.weight")],
                &d_exp_pre,
                c.in_ch,
                c.mid_ch,
                c.h * c.w,
                &mut d_inp,
                grads.get_mut(&format!("{prefix}.expand.0.weight")).unwrap(),
                None,
            );
        } else {
            for (di, &dd) in d_inp.iter_mut().zip(d_dw_in.iter()) {
                *di += dd;
            }
        }
        d_cur = d_inp;
    }
    d_cur
}

struct FpnFuseCache {
    dw_out: Vec<f32>,
    pw_out: Vec<f32>,
    inv_rms: Vec<f32>,
}

fn fpn_fuse_fwd(
    x: &[f32],
    c: usize,
    h: usize,
    w: usize,
    prefix: &str,
    eps: f32,
    params: &BTreeMap<String, Vec<f32>>,
) -> (Vec<f32>, FpnFuseCache) {
    let (dw_out, _, _) = dw_conv3x3_fwd(x, c, h, w, &params[&format!("{prefix}.dw.weight")], 1, 1);
    let pw_out = conv1x1_fwd(&dw_out, c, h * w, &params[&format!("{prefix}.pw.weight")], c, None);
    let (out, inv_rms) = rmsnorm2d_fwd(
        &pw_out,
        c,
        h * w,
        &params[&format!("{prefix}.norm.weight")],
        eps,
        true,
    );
    (out, FpnFuseCache { dw_out, pw_out, inv_rms })
}

#[allow(clippy::too_many_arguments)]
fn fpn_fuse_bwd(
    x: &[f32],
    cache: &FpnFuseCache,
    d_out: &[f32],
    c: usize,
    h: usize,
    w: usize,
    prefix: &str,
    params: &BTreeMap<String, Vec<f32>>,
    grads: &mut BTreeMap<String, Vec<f32>>,
) -> Vec<f32> {
    let mut d_pw_out = vec![0.0f32; cache.pw_out.len()];
    rmsnorm2d_bwd(
        &cache.pw_out,
        &cache.inv_rms,
        &params[&format!("{prefix}.norm.weight")],
        d_out,
        c,
        h * w,
        true,
        &mut d_pw_out,
        grads.get_mut(&format!("{prefix}.norm.weight")).unwrap(),
    );
    let mut d_dw_out = vec![0.0f32; cache.dw_out.len()];
    conv1x1_bwd(
        &cache.dw_out,
        &params[&format!("{prefix}.pw.weight")],
        &d_pw_out,
        c,
        c,
        h * w,
        &mut d_dw_out,
        grads.get_mut(&format!("{prefix}.pw.weight")).unwrap(),
        None,
    );
    let mut d_x = vec![0.0f32; x.len()];
    dw_conv3x3_bwd(
        x,
        &params[&format!("{prefix}.dw.weight")],
        &d_dw_out,
        c,
        h,
        w,
        1,
        1,
        &mut d_x,
        grads.get_mut(&format!("{prefix}.dw.weight")).unwrap(),
    );
    d_x
}

// ---------------- Loss Function (BCE + SoftDice + Masked Orientation MSE) ----------------

fn bce_dice_channel(
    logits: &[f32],
    target: &[f32],
    weight: f32,
    d_logits: &mut [f32],
) -> f32 {
    let n = logits.len() as f32;
    let mut bce_sum = 0.0f64;
    let mut inter = 0.0f64;
    let mut sum_p = 0.0f64;
    let mut sum_t = 0.0f64;

    let mut probs = vec![0.0f32; logits.len()];
    for i in 0..logits.len() {
        let z = logits[i].clamp(-30.0, 30.0);
        let t = target[i];
        let p = sigmoid(z);
        probs[i] = p;
        // Stable BCE: max(z, 0) - z*t + ln(1 + exp(-|z|))
        bce_sum += (z.max(0.0) - z * t + (-z.abs()).exp().ln_1p()) as f64;
        inter += (p * t) as f64;
        sum_p += p as f64;
        sum_t += t as f64;
    }

    let smooth = 1.0f64;
    let denom = sum_p + sum_t + smooth;
    let dice_loss = 1.0 - (2.0 * inter + smooth) / denom;
    let bce_loss = bce_sum / n as f64;

    let inv_n = 1.0 / n;
    let d_num_const = 2.0 * inter + smooth;
    let inv_denom = 1.0 / denom;
    let inv_denom2 = inv_denom * inv_denom;

    for i in 0..logits.len() {
        let p = probs[i];
        let t = target[i];
        let g_bce = (p - t) * inv_n;
        // d(1 - (2*inter+1)/(sum_p+sum_t+1))/dp = -(2*t*denom - (2*inter+1)) / denom^2
        let g_dice_p = -((2.0 * t as f64) * inv_denom - d_num_const * inv_denom2) as f32;
        let g_dice = g_dice_p * p * (1.0 - p);
        d_logits[i] = weight * (g_bce + g_dice);
    }

    (bce_loss + dice_loss) as f32
}

pub fn det_loss_and_grad(
    pred: &[f32],
    target: &[f32],
    hw: usize,
    mask_w: f32,
    kernel_w: f32,
    orient_w: f32,
) -> (DetLossStats, Vec<f32>) {
    let mut d_pred = vec![0.0f32; 4 * hw];
    let loss_mask = bce_dice_channel(&pred[0..hw], &target[0..hw], mask_w, &mut d_pred[0..hw]);
    let loss_kernel = bce_dice_channel(
        &pred[hw..2 * hw],
        &target[hw..2 * hw],
        kernel_w,
        &mut d_pred[hw..2 * hw],
    );

    // Orientation MSE masked to positive kernel pixels
    let k_tgt = &target[hw..2 * hw];
    let mut pos_count = 0usize;
    for &v in k_tgt {
        if v > 0.5 {
            pos_count += 1;
        }
    }
    let mut loss_orient = 0.0f32;
    if pos_count > 0 {
        let inv_pos = 1.0 / pos_count as f32;
        let mut o_sum = 0.0f64;
        for i in 0..hw {
            if k_tgt[i] > 0.5 {
                let dc = pred[2 * hw + i] - target[2 * hw + i];
                let ds = pred[3 * hw + i] - target[3 * hw + i];
                o_sum += (dc * dc + ds * ds) as f64;
                d_pred[2 * hw + i] = orient_w * 2.0 * dc * inv_pos;
                d_pred[3 * hw + i] = orient_w * 2.0 * ds * inv_pos;
            }
        }
        loss_orient = (o_sum * inv_pos as f64) as f32;
    }

    let total = mask_w * loss_mask + kernel_w * loss_kernel + orient_w * loss_orient;
    (
        DetLossStats {
            total,
            mask: loss_mask,
            kernel: loss_kernel,
            orient: loss_orient,
        },
        d_pred,
    )
}

// ---------------- Synthetic Scene Generator ----------------

pub struct DetSceneGenerator {
    pub fonts: Arc<FontBank>,
    pub backgrounds: Arc<BackgroundBank>,
    pub width: usize,
    pub height: usize,
    pub out_stride: usize,
}

impl DetSceneGenerator {
    pub fn load(
        fonts_dir: impl AsRef<Path>,
        bg_dir: impl AsRef<Path>,
        width: usize,
        height: usize,
        out_stride: usize,
    ) -> Result<Self, String> {
        let fonts = FontBank::from_dir(fonts_dir)?;
        let backgrounds = BackgroundBank::from_dir(bg_dir, 1024);
        Ok(Self {
            fonts: Arc::new(fonts),
            backgrounds: Arc::new(backgrounds),
            width,
            height,
            out_stride,
        })
    }

    /// Generate one `(x_chw: [3, H, W], target: [4, H/s, W/s])` training sample.
    pub fn sample<R: Rng>(&self, rng: &mut R) -> (Vec<f32>, Vec<f32>) {
        let w = self.width;
        let h = self.height;
        let oh = h / self.out_stride;
        let ow = w / self.out_stride;
        let ohw = oh * ow;

        let mut rgb = vec![0u8; w * h * 3];
        let mut target = vec![0.0f32; 4 * ohw];

        let mode: f32 = rng.gen();
        if mode < 0.35 {
            // 35% pure hard-negative scenes: raw anime backgrounds / UI chrome with ZERO text
            // (target mask=0, kern=0) to eliminate false positives on anime hair, clothes, and UI.
            self.fill_background(&mut rgb, rng, true);
            if rng.gen_bool(0.45) {
                self.draw_vn_panel_chrome(&mut rgb, rng);
            }
        } else if mode < 0.55 {
            // 20% tilted horizontal lines (±15°)
            let prefer_vn = rng.gen_bool(0.55);
            self.fill_background(&mut rgb, rng, prefer_vn);
            let n_lines = rng.gen_range(1..=3);
            for line_idx in 0..n_lines {
                let mut angle_deg: f32 = rng.gen_range(-15.0..15.0);
                if angle_deg.abs() < 2.5 {
                    angle_deg = if rng.gen_bool(0.5) { 6.0 } else { -6.0 };
                }
                let cy = (h as f32) * (0.22 + 0.56 * (line_idx as f32 + 0.5) / n_lines as f32);
                let cx = w as f32 * rng.gen_range(0.42..0.58);
                let font_px = rng.gen_range(16.0..26.0);
                let n_chars = rng.gen_range(5..=12);
                self.draw_rotated_line(
                    &mut rgb,
                    &mut target,
                    cx,
                    cy,
                    angle_deg,
                    font_px,
                    n_chars,
                    false,
                    rng,
                );
            }
        } else if mode < 0.78 {
            // 23% translucent VN dialogue box + UI chrome + optional furigana
            self.fill_background(&mut rgb, rng, true);
            let (py0, py1) = self.draw_vn_panel_chrome(&mut rgb, rng);
            let panel_h = (py1 - py0).max(40) as f32;
            let n_lines = if panel_h > 64.0 { rng.gen_range(1..=2) } else { 1 };
            let font_px = rng.gen_range(15.0..22.0);
            for li in 0..n_lines {
                let cy = py0 as f32 + panel_h * ((li as f32 + 0.5) / n_lines as f32);
                let cx = w as f32 * rng.gen_range(0.42..0.56);
                let n_chars = rng.gen_range(6..=13);
                self.draw_rotated_line(
                    &mut rgb,
                    &mut target,
                    cx,
                    cy,
                    0.0,
                    font_px,
                    n_chars,
                    true,
                    rng,
                );
                // Optional small furigana above line (NOT labeled in kernel!)
                if rng.gen_bool(0.35) && cy - font_px * 0.85 > py0 as f32 + 4.0 {
                    self.draw_unlabeled_furigana(&mut rgb, cx, cy - font_px * 0.72, font_px * 0.38, rng);
                }
            }
        } else if mode < 0.90 {
            // 12% vertical tategaki (preserve vertical accuracy)
            let prefer_vn = rng.gen_bool(0.4);
            self.fill_background(&mut rgb, rng, prefer_vn);
            let n_cols = rng.gen_range(1..=3);
            let font_px = rng.gen_range(16.0..24.0);
            for ci in 0..n_cols {
                let cx = w as f32 * (0.2 + 0.6 * (ci as f32 + 0.5) / n_cols as f32);
                let cy = h as f32 * rng.gen_range(0.45..0.55);
                let n_chars = rng.gen_range(4..=7);
                self.draw_vertical_line(&mut rgb, &mut target, cx, cy, font_px, n_chars, rng);
            }
        } else {
            // Clean / Kanken 4-kanji / Graded article lines
            self.fill_background(&mut rgb, rng, false);
            let is_kanken = rng.gen_bool(0.45);
            let n_lines = if is_kanken { 1 } else { rng.gen_range(1..=3) };
            for li in 0..n_lines {
                let cy = (h as f32) * (0.18 + 0.64 * (li as f32 + 0.5) / n_lines as f32);
                let cx = w as f32 * rng.gen_range(0.42..0.58);
                let font_px = if is_kanken {
                    rng.gen_range(24.0..36.0)
                } else {
                    rng.gen_range(15.0..24.0)
                };
                let n_chars = if is_kanken { 4 } else { rng.gen_range(6..=14) };
                self.draw_rotated_line(
                    &mut rgb,
                    &mut target,
                    cx,
                    cy,
                    0.0,
                    font_px,
                    n_chars,
                    false,
                    rng,
                );
            }
        }

        // Optional JPEG compression artifact
        if rng.gen_bool(0.30) {
            let q = rng.gen_range(45u8..=85u8);
            let mut gray = vec![0u8; w * h];
            for i in 0..(w * h) {
                gray[i] = ((rgb[i * 3] as u16 * 77
                    + rgb[i * 3 + 1] as u16 * 150
                    + rgb[i * 3 + 2] as u16 * 29)
                    >> 8) as u8;
            }
            let jg = jpeg_roundtrip(&gray, w as u32, h as u32, q);
            for i in 0..(w * h) {
                let delta = jg[i] as i16 - gray[i] as i16;
                rgb[i * 3] = (rgb[i * 3] as i16 + delta).clamp(0, 255) as u8;
                rgb[i * 3 + 1] = (rgb[i * 3 + 1] as i16 + delta).clamp(0, 255) as u8;
                rgb[i * 3 + 2] = (rgb[i * 3 + 2] as i16 + delta).clamp(0, 255) as u8;
            }
        }

        // Convert RGB u8 -> [3, H, W] f32 in [0, 1]
        let hw = w * h;
        let mut x_chw = vec![0.0f32; 3 * hw];
        let inv255 = 1.0 / 255.0;
        for i in 0..hw {
            x_chw[i] = rgb[i * 3] as f32 * inv255;
            x_chw[hw + i] = rgb[i * 3 + 1] as f32 * inv255;
            x_chw[2 * hw + i] = rgb[i * 3 + 2] as f32 * inv255;
        }
        (x_chw, target)
    }

    fn fill_background<R: Rng>(&self, rgb: &mut [u8], rng: &mut R, prefer_vn_bg: bool) {
        let w = self.width;
        let h = self.height;
        if prefer_vn_bg && !self.backgrounds.is_empty() {
            let bgs = self.backgrounds.as_slice();
            let bg = &bgs[rng.gen_range(0..bgs.len())];
            let bw = bg.width;
            let bh = bg.height;
            let tint = [
                rng.gen_range(0.80f32..1.15),
                rng.gen_range(0.80f32..1.15),
                rng.gen_range(0.80f32..1.15),
            ];
            let ox = if bw > w { rng.gen_range(0..(bw - w)) } else { 0 };
            let oy = if bh > h { rng.gen_range(0..(bh - h)) } else { 0 };
            for y in 0..h {
                let sy = (oy + y * bh.min(h) / h).min(bh - 1);
                for x in 0..w {
                    let sx = (ox + x * bw.min(w) / w).min(bw - 1);
                    let v = bg.pixels[sy * bw + sx] as f32;
                    let idx = (y * w + x) * 3;
                    rgb[idx] = (v * tint[0]).clamp(0.0, 255.0) as u8;
                    rgb[idx + 1] = (v * tint[1]).clamp(0.0, 255.0) as u8;
                    rgb[idx + 2] = (v * tint[2]).clamp(0.0, 255.0) as u8;
                }
            }
        } else {
            let base: u8 = if rng.gen_bool(0.75) {
                rng.gen_range(215..=255)
            } else {
                rng.gen_range(15..=55)
            };
            let dr = rng.gen_range(-10i16..=10);
            let dg = rng.gen_range(-10i16..=10);
            let db = rng.gen_range(-10i16..=10);
            for y in 0..h {
                for x in 0..w {
                    let idx = (y * w + x) * 3;
                    rgb[idx] = (base as i16 + dr).clamp(0, 255) as u8;
                    rgb[idx + 1] = (base as i16 + dg).clamp(0, 255) as u8;
                    rgb[idx + 2] = (base as i16 + db).clamp(0, 255) as u8;
                }
            }
        }
    }

    fn draw_vn_panel_chrome<R: Rng>(&self, rgb: &mut [u8], rng: &mut R) -> (usize, usize) {
        let w = self.width;
        let h = self.height;
        let py0 = rng.gen_range((h * 45 / 100)..=(h * 60 / 100));
        let py1 = rng.gen_range((h * 86 / 100)..=(h - 4));
        let px0 = rng.gen_range(6..=20);
        let px1 = w - rng.gen_range(6..=20);
        let is_dark = rng.gen_bool(0.70);
        let alpha = rng.gen_range(0.62f32..0.88);
        let panel_col: [f32; 3] = if is_dark {
            [
                rng.gen_range(8.0..32.0),
                rng.gen_range(10.0..36.0),
                rng.gen_range(18.0..52.0),
            ]
        } else {
            [
                rng.gen_range(220.0..252.0),
                rng.gen_range(215.0..248.0),
                rng.gen_range(225.0..255.0),
            ]
        };

        for y in py0..py1 {
            for x in px0..px1 {
                let idx = (y * w + x) * 3;
                for c in 0..3 {
                    let bg = rgb[idx + c] as f32;
                    rgb[idx + c] = (bg * (1.0 - alpha) + panel_col[c] * alpha).clamp(0.0, 255.0) as u8;
                }
            }
        }
        // Decorative border + corner UI buttons (hard negative chrome)
        let border_col: [u8; 3] = if is_dark { [190, 200, 230] } else { [120, 100, 140] };
        for x in px0..px1 {
            for &y in &[py0, py1.saturating_sub(1)] {
                let idx = (y * w + x) * 3;
                rgb[idx..idx + 3].copy_from_slice(&border_col);
            }
        }
        for y in py0..py1 {
            for &x in &[px0, px1.saturating_sub(1)] {
                let idx = (y * w + x) * 3;
                rgb[idx..idx + 3].copy_from_slice(&border_col);
            }
        }
        // Small unlabeled UI icon boxes in bottom-right corner
        for k in 0..3 {
            let bx0 = px1.saturating_sub(14 + k * 14);
            let by0 = py1.saturating_sub(10);
            for y in by0..(by0 + 6).min(h) {
                for x in bx0..(bx0 + 8).min(w) {
                    let idx = (y * w + x) * 3;
                    rgb[idx..idx + 3].copy_from_slice(&border_col);
                }
            }
        }
        (py0 + 4, py1.saturating_sub(4))
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_rotated_line<R: Rng>(
        &self,
        rgb: &mut [u8],
        target: &mut [f32],
        cx: f32,
        cy: f32,
        angle_deg: f32,
        font_px: f32,
        n_chars: usize,
        force_high_contrast: bool,
        rng: &mut R,
    ) {
        let font = self.fonts.get(rng.gen_range(0..self.fonts.len()));
        let text: Vec<char> = (0..n_chars)
            .map(|_| {
                if n_chars == 4 && rng.gen_bool(0.5) {
                    KANKEN_KANJI[rng.gen_range(0..KANKEN_KANJI.len())]
                } else {
                    JP_CORPUS_CHARS[rng.gen_range(0..JP_CORPUS_CHARS.len())]
                }
            })
            .collect();

        let pitch = font_px * rng.gen_range(0.95..1.08);
        let line_w = pitch * n_chars as f32;
        let line_h = font_px * 1.05;

        // Pick foreground color contrasting with local center background
        let bg_luma = sample_luma(rgb, self.width, self.height, cx as usize, cy as usize);
        let fg: [u8; 3] = if bg_luma < 128.0 {
            if force_high_contrast {
                [245, 245, 250]
            } else {
                [
                    rng.gen_range(215..=255),
                    rng.gen_range(215..=255),
                    rng.gen_range(215..=255),
                ]
            }
        } else {
            [
                rng.gen_range(5..=45),
                rng.gen_range(5..=45),
                rng.gen_range(5..=45),
            ]
        };

        let rad = angle_deg.to_radians();
        let cos_a = rad.cos();
        let sin_a = rad.sin();
        let use_shadow = rng.gen_bool(0.35);

        for (i, &ch) in text.iter().enumerate() {
            let lx = (i as f32 + 0.5) * pitch - line_w * 0.5;
            let gx = cx + lx * cos_a;
            let gy = cy + lx * sin_a;
            if use_shadow {
                let sh = if bg_luma < 128.0 { [10, 10, 14] } else { [180, 180, 180] };
                draw_glyph_rotated(rgb, self.width, self.height, font, ch, font_px, gx + 1.2, gy + 1.2, rad, sh);
            }
            draw_glyph_rotated(rgb, self.width, self.height, font, ch, font_px, gx, gy, rad, fg);
        }

        // Fill target maps at out_stride resolution
        let oh = self.height / self.out_stride;
        let ow = self.width / self.out_stride;
        let ohw = oh * ow;
        let half_w = line_w * 0.5;
        let half_h = line_h * 0.5;
        let kern_half_w = (half_w - font_px * 0.15).max(half_w * 0.85);
        let kern_half_h = (half_h * 0.45).max(1.5);
        let cos_2t = (2.0 * rad).cos();
        let sin_2t = (2.0 * rad).sin();

        for oy in 0..oh {
            let py = (oy as f32 + 0.5) * self.out_stride as f32;
            for ox in 0..ow {
                let px = (ox as f32 + 0.5) * self.out_stride as f32;
                let dx = px - cx;
                let dy = py - cy;
                let rx = dx * cos_a + dy * sin_a;
                let ry = -dx * sin_a + dy * cos_a;
                if rx.abs() <= half_w && ry.abs() <= half_h {
                    let idx = oy * ow + ox;
                    target[idx] = 1.0;
                    if rx.abs() <= kern_half_w && ry.abs() <= kern_half_h {
                        target[ohw + idx] = 1.0;
                        target[2 * ohw + idx] = cos_2t;
                        target[3 * ohw + idx] = sin_2t;
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_vertical_line<R: Rng>(
        &self,
        rgb: &mut [u8],
        target: &mut [f32],
        cx: f32,
        cy: f32,
        font_px: f32,
        n_chars: usize,
        rng: &mut R,
    ) {
        let font = self.fonts.get(rng.gen_range(0..self.fonts.len()));
        let pitch = font_px * rng.gen_range(0.95..1.08);
        let col_h = pitch * n_chars as f32;
        let col_w = font_px * 1.05;

        let bg_luma = sample_luma(rgb, self.width, self.height, cx as usize, cy as usize);
        let fg: [u8; 3] = if bg_luma < 128.0 {
            [240, 240, 245]
        } else {
            [20, 20, 25]
        };

        for i in 0..n_chars {
            let ch = JP_CORPUS_CHARS[rng.gen_range(0..JP_CORPUS_CHARS.len())];
            let ly = (i as f32 + 0.5) * pitch - col_h * 0.5;
            draw_glyph_rotated(rgb, self.width, self.height, font, ch, font_px, cx, cy + ly, 0.0, fg);
        }

        let oh = self.height / self.out_stride;
        let ow = self.width / self.out_stride;
        let ohw = oh * ow;
        let half_w = col_w * 0.5;
        let half_h = col_h * 0.5;
        let kern_half_w = (half_w * 0.45).max(1.5);
        let kern_half_h = (half_h - font_px * 0.15).max(half_h * 0.85);

        for oy in 0..oh {
            let py = (oy as f32 + 0.5) * self.out_stride as f32;
            let dy = (py - cy).abs();
            if dy > half_h {
                continue;
            }
            for ox in 0..ow {
                let px = (ox as f32 + 0.5) * self.out_stride as f32;
                let dx = (px - cx).abs();
                if dx <= half_w {
                    let idx = oy * ow + ox;
                    target[idx] = 1.0;
                    if dx <= kern_half_w && dy <= kern_half_h {
                        target[ohw + idx] = 1.0;
                        target[2 * ohw + idx] = -1.0; // cos(2 * pi/2) = -1
                        target[3 * ohw + idx] = 0.0;
                    }
                }
            }
        }
    }

    fn draw_unlabeled_furigana<R: Rng>(
        &self,
        rgb: &mut [u8],
        cx: f32,
        cy: f32,
        font_px: f32,
        rng: &mut R,
    ) {
        let font = self.fonts.get(rng.gen_range(0..self.fonts.len()));
        let n = rng.gen_range(2..=4);
        let bg_luma = sample_luma(rgb, self.width, self.height, cx as usize, cy as usize);
        let fg: [u8; 3] = if bg_luma < 128.0 { [230, 230, 235] } else { [30, 30, 35] };
        let start_x = cx - (n as f32 * font_px) * 0.5;
        for i in 0..n {
            let ch = JP_CORPUS_CHARS[rng.gen_range(0..45)]; // hiragana
            draw_glyph_rotated(
                rgb,
                self.width,
                self.height,
                font,
                ch,
                font_px,
                start_x + i as f32 * font_px,
                cy,
                0.0,
                fg,
            );
        }
    }
}

fn sample_luma(rgb: &[u8], w: usize, h: usize, x: usize, y: usize) -> f32 {
    let cx = x.min(w.saturating_sub(1));
    let cy = y.min(h.saturating_sub(1));
    let idx = (cy * w + cx) * 3;
    0.299 * rgb[idx] as f32 + 0.587 * rgb[idx + 1] as f32 + 0.114 * rgb[idx + 2] as f32
}

#[allow(clippy::too_many_arguments)]
fn draw_glyph_rotated(
    rgb: &mut [u8],
    w: usize,
    h: usize,
    font: &FontVec,
    ch: char,
    px: f32,
    cx: f32,
    cy: f32,
    angle_rad: f32,
    color: [u8; 3],
) {
    let scaled = font.as_scaled(PxScale::from(px));
    let glyph = scaled.scaled_glyph(ch);
    let Some(outlined) = font.outline_glyph(glyph) else {
        return;
    };
    let bounds = outlined.px_bounds();
    let gw = (bounds.width().ceil() as usize).max(1);
    let gh = (bounds.height().ceil() as usize).max(1);
    let gcx = gw as f32 * 0.5;
    let gcy = gh as f32 * 0.5;
    let cos_a = angle_rad.cos();
    let sin_a = angle_rad.sin();

    outlined.draw(|gx, gy, cov| {
        if cov <= 0.02 {
            return;
        }
        let lx = gx as f32 - gcx;
        let ly = gy as f32 - gcy;
        let px_f = cx + lx * cos_a - ly * sin_a;
        let py_f = cy + lx * sin_a + ly * cos_a;
        let ix = px_f.round() as i32;
        let iy = py_f.round() as i32;
        if ix >= 0 && ix < w as i32 && iy >= 0 && iy < h as i32 {
            let idx = (iy as usize * w + ix as usize) * 3;
            let a = cov.clamp(0.0, 1.0);
            for c in 0..3 {
                let bg = rgb[idx + c] as f32;
                rgb[idx + c] = (bg * (1.0 - a) + color[c] as f32 * a).clamp(0.0, 255.0) as u8;
            }
        }
    });
}

/// Run pure-Rust `det_v4` fine-tuning starting from `warm_start_ldet`, saving to `out_ldet`.
pub fn train_det_v4(
    warm_start_ldet: impl AsRef<Path>,
    fonts_dir: impl AsRef<Path>,
    bg_dir: impl AsRef<Path>,
    out_ldet: impl AsRef<Path>,
    cfg: &DetTrainConfig,
) -> Result<(), String> {
    let mut model = TrainableDetector::from_ldet_path(warm_start_ldet.as_ref())
        .map_err(|e| format!("Failed to load warm-start .ldet: {e}"))?;
    let gen = DetSceneGenerator::load(
        fonts_dir.as_ref(),
        bg_dir.as_ref(),
        cfg.width,
        cfg.height,
        model.header.config.out_stride,
    )?;

    println!(
        "[det_v4] Warm-started from {} ({} tensors) | fonts={} bgs={} | steps={} bs={} lr={:.1e}",
        warm_start_ldet.as_ref().display(),
        model.params.len(),
        gen.fonts.len(),
        gen.backgrounds.len(),
        cfg.steps,
        cfg.batch_size,
        cfg.lr
    );

    let t0 = Instant::now();
    let mut master_rng = SmallRng::seed_from_u64(cfg.seed);

    for step in 1..=cfg.steps {
        let seeds: Vec<u64> = (0..cfg.batch_size).map(|_| master_rng.gen()).collect();
        let samples: Vec<(Vec<f32>, Vec<f32>)> = seeds
            .par_iter()
            .map(|&s| {
                let mut rng = SmallRng::seed_from_u64(s);
                gen.sample(&mut rng)
            })
            .collect();

        let batch_results: Vec<(DetLossStats, BTreeMap<String, Vec<f32>>)> = samples
            .par_iter()
            .map(|(x, tgt)| {
                let mut local_grads = model.zero_grads();
                let stats = model.forward_backward_sample(
                    x,
                    cfg.height,
                    cfg.width,
                    tgt,
                    cfg,
                    &mut local_grads,
                );
                (stats, local_grads)
            })
            .collect();

        let mut acc_grads = model.zero_grads();
        let mut avg = DetLossStats::default();
        for (st, lg) in batch_results {
            avg.total += st.total;
            avg.mask += st.mask;
            avg.kernel += st.kernel;
            avg.orient += st.orient;
            for (k, v) in lg {
                let dst = acc_grads.get_mut(&k).unwrap();
                for (d, s) in dst.iter_mut().zip(v.iter()) {
                    *d += *s;
                }
            }
        }
        let inv_b = 1.0 / cfg.batch_size as f32;
        avg.total *= inv_b;
        avg.mask *= inv_b;
        avg.kernel *= inv_b;
        avg.orient *= inv_b;

        let progress = (step - 1) as f32 / (cfg.steps.max(1)) as f32;
        let cosine = 0.5 * (1.0 + (std::f32::consts::PI * progress).cos());
        let lr = cfg.min_lr + (cfg.lr - cfg.min_lr) * cosine;

        model.adamw_step(&acc_grads, inv_b, lr, cfg.weight_decay, cfg.grad_clip);

        if step == 1 || step % cfg.log_every == 0 || step == cfg.steps {
            println!(
                "  step {:4}/{} | loss={:.4} (mask={:.4} kern={:.4} ori={:.4}) | lr={:.2e} | {:.1}s",
                step,
                cfg.steps,
                avg.total,
                avg.mask,
                avg.kernel,
                avg.orient,
                lr,
                t0.elapsed().as_secs_f64()
            );
        }
    }

    let ldet_out = model.to_ldet_file();
    ldet_out
        .save(out_ldet.as_ref())
        .map_err(|e| format!("Failed to save det_v4 .ldet: {e}"))?;
    println!(
        "[det_v4] Saved Q8 .ldet to {} in {:.1}s",
        out_ldet.as_ref().display(),
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

/// Build a tiny synthetic `LdetConfig` for unit testing gradient correctness.
pub fn tiny_test_config() -> LdetConfig {
    LdetConfig {
        in_channels: 3,
        stem_channels: 4,
        stage_channels: [4, 4, 4],
        stage_blocks: [1, 1, 1],
        expand_ratio: 2,
        fpn_channels: 4,
        out_stride: 2,
        out_channels: 4,
        quant_mode: "fp32".to_string(),
        eps: 1e-6,
    }
}
