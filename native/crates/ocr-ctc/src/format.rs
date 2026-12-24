//! `.lctc` binary format (FP32 / Q8) and low-RAM Q8 single-line inference runtime.

use crate::config::CtcConfig;
use crate::model::CtcModel;
use crate::ops::{
    avgpool2x1_nhwc_fwd, conv3x3_fwd, dot_f32, dwconv3x3_fwd, l2_norm_fwd, nchw_to_nhwc,
    nhwc_to_nchw, q8_matmul_nt, quantize_q8_matrix, rmsnorm_fwd, silu,
};
use half::f16;
use ocr_formats::{Q8PackFile, BLOCK_Q8};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::Path;

pub const LCTC_MAGIC: &[u8; 4] = b"LCTC";
pub const LCTC_VERSION: u32 = 1;

#[derive(Debug, Clone)]
pub enum LctcTensor {
    Fp32 {
        shape: Vec<usize>,
        data: Vec<f32>,
    },
    Q8 {
        out_features: usize,
        in_features: usize,
        wq: Vec<i8>,
        ws: Vec<u16>,
    },
}

impl LctcTensor {
    pub fn to_fp32(&self) -> Vec<f32> {
        match self {
            LctcTensor::Fp32 { data, .. } => data.clone(),
            LctcTensor::Q8 {
                out_features,
                in_features,
                wq,
                ws,
            } => {
                let nb = in_features.div_ceil(BLOCK_Q8);
                let mut out = vec![0.0f32; out_features * in_features];
                for r in 0..*out_features {
                    for b in 0..nb {
                        let s0 = b * BLOCK_Q8;
                        let s1 = (s0 + BLOCK_Q8).min(*in_features);
                        let sc = f16::from_bits(ws[r * nb + b]).to_f32();
                        for k in s0..s1 {
                            out[r * in_features + k] = (wq[r * in_features + k] as f32) * sc;
                        }
                    }
                }
                out
            }
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct LctcTensorMeta {
    name: String,
    format: String,
    shape: Vec<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    offset: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    nbytes: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    scales_offset: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    scales_nbytes: Option<usize>,
}

#[derive(Debug, Serialize, Deserialize)]
struct LctcHeader {
    format: String,
    version: u32,
    quantized: bool,
    config: CtcConfig,
    blank_bias: f32,
    tensors: Vec<LctcTensorMeta>,
}

pub struct LctcFile {
    pub config: CtcConfig,
    pub quantized: bool,
    pub blank_bias: f32,
    pub tensors: BTreeMap<String, LctcTensor>,
}

fn push_fp32(
    tensors: &mut Vec<LctcTensorMeta>,
    payload: &mut Vec<u8>,
    name: &str,
    shape: Vec<usize>,
    data: &[f32],
) {
    let offset = payload.len();
    payload.reserve(data.len() * 4);
    for &v in data {
        payload.extend_from_slice(&v.to_le_bytes());
    }
    tensors.push(LctcTensorMeta {
        name: name.to_string(),
        format: "fp32".to_string(),
        shape,
        offset: Some(offset),
        nbytes: Some(data.len() * 4),
        scales_offset: None,
        scales_nbytes: None,
    });
}

fn push_q8(
    tensors: &mut Vec<LctcTensorMeta>,
    payload: &mut Vec<u8>,
    name: &str,
    out_features: usize,
    in_features: usize,
    data: &[f32],
) {
    let (wq, ws) = quantize_q8_matrix(data, out_features, in_features);
    let offset = payload.len();
    payload.reserve(wq.len() + ws.len() * 2);
    for &q in &wq {
        payload.push(q as u8);
    }
    let scales_offset = payload.len();
    for &s in &ws {
        payload.extend_from_slice(&s.to_le_bytes());
    }
    tensors.push(LctcTensorMeta {
        name: name.to_string(),
        format: "q8".to_string(),
        shape: vec![out_features, in_features],
        offset: Some(offset),
        nbytes: Some(wq.len()),
        scales_offset: Some(scales_offset),
        scales_nbytes: Some(ws.len() * 2),
    });
}

pub fn save_lctc(model: &CtcModel, path: impl AsRef<Path>, quantize_q8: bool) -> Result<(), String> {
    let cfg = &model.cfg;
    let c0 = cfg.stem_c0;
    let c1 = cfg.stem_c1;
    let c2 = cfg.stem_c2;
    let h = cfg.hidden;
    let d = cfg.embed_dim;
    let ffn = cfg.ffn;

    let mut metas = Vec::new();
    let mut payload = Vec::new();

    let push_mat = |m: &mut Vec<LctcTensorMeta>, p: &mut Vec<u8>, name: &str, out_f: usize, in_f: usize, data: &[f32]| {
        if quantize_q8 && in_f % BLOCK_Q8 == 0 {
            push_q8(m, p, name, out_f, in_f, data);
        } else {
            push_fp32(m, p, name, vec![out_f, in_f], data);
        }
    };

    push_fp32(&mut metas, &mut payload, "conv0_w", vec![c0, 1, 3, 3], &model.conv0_w);
    push_fp32(&mut metas, &mut payload, "conv0_b", vec![c0], &model.conv0_b);
    push_fp32(&mut metas, &mut payload, "norm0", vec![c0], &model.norm0);

    push_fp32(&mut metas, &mut payload, "dw1_w", vec![c0, 1, 3, 3], &model.dw1_w);
    push_fp32(&mut metas, &mut payload, "dw1_b", vec![c0], &model.dw1_b);
    push_mat(&mut metas, &mut payload, "pw1_w", c1, c0, &model.pw1_w);
    push_fp32(&mut metas, &mut payload, "pw1_b", vec![c1], &model.pw1_b);
    push_fp32(&mut metas, &mut payload, "norm1", vec![c1], &model.norm1);

    push_fp32(&mut metas, &mut payload, "dw2_w", vec![c1, 1, 3, 3], &model.dw2_w);
    push_fp32(&mut metas, &mut payload, "dw2_b", vec![c1], &model.dw2_b);
    push_mat(&mut metas, &mut payload, "pw2_w", c2, c1, &model.pw2_w);
    push_fp32(&mut metas, &mut payload, "pw2_b", vec![c2], &model.pw2_b);
    push_fp32(&mut metas, &mut payload, "norm2", vec![c2], &model.norm2);

    push_fp32(&mut metas, &mut payload, "dw3_w", vec![c2, 1, 3, 3], &model.dw3_w);
    push_fp32(&mut metas, &mut payload, "dw3_b", vec![c2], &model.dw3_b);
    push_mat(&mut metas, &mut payload, "pw3_w", h, c2, &model.pw3_w);
    push_fp32(&mut metas, &mut payload, "pw3_b", vec![h], &model.pw3_b);
    push_fp32(&mut metas, &mut payload, "norm3", vec![h], &model.norm3);

    if cfg.stem_res_block {
        push_fp32(&mut metas, &mut payload, "dw4_w", vec![h, 1, 3, 3], &model.dw4_w);
        push_fp32(&mut metas, &mut payload, "dw4_b", vec![h], &model.dw4_b);
        push_mat(&mut metas, &mut payload, "pw4_w", h, h, &model.pw4_w);
        push_fp32(&mut metas, &mut payload, "pw4_b", vec![h], &model.pw4_b);
        push_fp32(&mut metas, &mut payload, "norm4", vec![h], &model.norm4);
    }

    for (i, l) in model.layers.iter().enumerate() {
        push_fp32(&mut metas, &mut payload, &format!("l{i}.norm1"), vec![h], &l.norm1);
        push_mat(&mut metas, &mut payload, &format!("l{i}.wq"), h, h, &l.wq);
        push_mat(&mut metas, &mut payload, &format!("l{i}.wk"), h, h, &l.wk);
        push_mat(&mut metas, &mut payload, &format!("l{i}.wv"), h, h, &l.wv);
        push_mat(&mut metas, &mut payload, &format!("l{i}.wo"), h, h, &l.wo);
        push_fp32(
            &mut metas,
            &mut payload,
            &format!("l{i}.rel_bias"),
            vec![cfg.n_heads, cfg.rel_bias_len()],
            &l.rel_bias,
        );
        push_fp32(&mut metas, &mut payload, &format!("l{i}.norm2"), vec![h], &l.norm2);
        push_mat(&mut metas, &mut payload, &format!("l{i}.w_gate"), ffn, h, &l.w_gate);
        push_mat(&mut metas, &mut payload, &format!("l{i}.w_up"), ffn, h, &l.w_up);
        push_mat(&mut metas, &mut payload, &format!("l{i}.w_down"), h, ffn, &l.w_down);
    }

    push_fp32(&mut metas, &mut payload, "norm_f", vec![h], &model.norm_f);
    push_mat(&mut metas, &mut payload, "proj_w", d, h, &model.proj_w);
    push_fp32(&mut metas, &mut payload, "blank_vec", vec![d], &model.blank_vec);

    let header = LctcHeader {
        format: "lctc".to_string(),
        version: LCTC_VERSION,
        quantized: quantize_q8,
        config: cfg.clone(),
        blank_bias: model.blank_bias,
        tensors: metas,
    };
    let header_bytes = serde_json::to_vec(&header).map_err(|e| e.to_string())?;
    let path = path.as_ref();
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }
    let mut f = fs::File::create(path).map_err(|e| e.to_string())?;
    f.write_all(LCTC_MAGIC).map_err(|e| e.to_string())?;
    f.write_all(&LCTC_VERSION.to_le_bytes()).map_err(|e| e.to_string())?;
    f.write_all(&(header_bytes.len() as u32).to_le_bytes()).map_err(|e| e.to_string())?;
    f.write_all(&header_bytes).map_err(|e| e.to_string())?;
    f.write_all(&payload).map_err(|e| e.to_string())?;
    Ok(())
}

impl LctcFile {
    pub fn load(path: impl AsRef<Path>) -> Result<Self, String> {
        let raw = fs::read(path.as_ref()).map_err(|e| e.to_string())?;
        if raw.len() < 12 || &raw[..4] != LCTC_MAGIC {
            return Err(format!("invalid .lctc magic in {}", path.as_ref().display()));
        }
        let version = u32::from_le_bytes(raw[4..8].try_into().unwrap());
        let hlen = u32::from_le_bytes(raw[8..12].try_into().unwrap()) as usize;
        if version != LCTC_VERSION {
            return Err(format!("unsupported .lctc version {version}"));
        }
        let hend = 12usize.checked_add(hlen).ok_or("header length overflow")?;
        if hend > raw.len() {
            return Err("header extends past EOF".into());
        }
        let header: LctcHeader = serde_json::from_slice(&raw[12..hend]).map_err(|e| e.to_string())?;
        let payload = &raw[hend..];
        let mut tensors = BTreeMap::new();
        for t in header.tensors {
            match t.format.as_str() {
                "fp32" => {
                    let off = t.offset.ok_or("missing offset")?;
                    let nb = t.nbytes.ok_or("missing nbytes")?;
                    if off + nb > payload.len() || nb % 4 != 0 {
                        return Err(format!("invalid fp32 slice for {}", t.name));
                    }
                    let mut data = Vec::with_capacity(nb / 4);
                    for c in payload[off..off + nb].chunks_exact(4) {
                        data.push(f32::from_le_bytes(c.try_into().unwrap()));
                    }
                    tensors.insert(t.name, LctcTensor::Fp32 { shape: t.shape, data });
                }
                "q8" => {
                    if t.shape.len() != 2 {
                        return Err(format!("q8 tensor {} must be 2D", t.name));
                    }
                    let off = t.offset.ok_or("missing offset")?;
                    let nb = t.nbytes.ok_or("missing nbytes")?;
                    let soff = t.scales_offset.ok_or("missing scales_offset")?;
                    let snb = t.scales_nbytes.ok_or("missing scales_nbytes")?;
                    if off + nb > payload.len() || soff + snb > payload.len() || snb % 2 != 0 {
                        return Err(format!("invalid q8 slice for {}", t.name));
                    }
                    let wq = payload[off..off + nb].iter().map(|&b| b as i8).collect();
                    let mut ws = Vec::with_capacity(snb / 2);
                    for c in payload[soff..soff + snb].chunks_exact(2) {
                        ws.push(u16::from_le_bytes(c.try_into().unwrap()));
                    }
                    tensors.insert(
                        t.name,
                        LctcTensor::Q8 {
                            out_features: t.shape[0],
                            in_features: t.shape[1],
                            wq,
                            ws,
                        },
                    );
                }
                other => return Err(format!("unknown tensor format {other}")),
            }
        }
        Ok(Self {
            config: header.config,
            quantized: header.quantized,
            blank_bias: header.blank_bias,
            tensors,
        })
    }

    pub fn get_fp32(&self, name: &str) -> Result<Vec<f32>, String> {
        self.tensors
            .get(name)
            .map(|t| t.to_fp32())
            .ok_or_else(|| format!("missing tensor {name}"))
    }

    pub fn to_fp32_model(&self) -> Result<CtcModel, String> {
        let cfg = self.config.clone();
        cfg.validate()?;
        let mut model = CtcModel::new(cfg.clone(), 0);
        model.conv0_w = self.get_fp32("conv0_w")?;
        model.conv0_b = self.get_fp32("conv0_b")?;
        model.norm0 = self.get_fp32("norm0")?;
        model.dw1_w = self.get_fp32("dw1_w")?;
        model.dw1_b = self.get_fp32("dw1_b")?;
        model.pw1_w = self.get_fp32("pw1_w")?;
        model.pw1_b = self.get_fp32("pw1_b")?;
        model.norm1 = self.get_fp32("norm1")?;
        model.dw2_w = self.get_fp32("dw2_w")?;
        model.dw2_b = self.get_fp32("dw2_b")?;
        model.pw2_w = self.get_fp32("pw2_w")?;
        model.pw2_b = self.get_fp32("pw2_b")?;
        model.norm2 = self.get_fp32("norm2")?;
        model.dw3_w = self.get_fp32("dw3_w")?;
        model.dw3_b = self.get_fp32("dw3_b")?;
        model.pw3_w = self.get_fp32("pw3_w")?;
        model.pw3_b = self.get_fp32("pw3_b")?;
        model.norm3 = self.get_fp32("norm3")?;
        if cfg.stem_res_block {
            model.dw4_w = self.get_fp32("dw4_w")?;
            model.dw4_b = self.get_fp32("dw4_b")?;
            model.pw4_w = self.get_fp32("pw4_w")?;
            model.pw4_b = self.get_fp32("pw4_b")?;
            model.norm4 = self.get_fp32("norm4")?;
        }
        for (i, l) in model.layers.iter_mut().enumerate() {
            l.norm1 = self.get_fp32(&format!("l{i}.norm1"))?;
            l.wq = self.get_fp32(&format!("l{i}.wq"))?;
            l.wk = self.get_fp32(&format!("l{i}.wk"))?;
            l.wv = self.get_fp32(&format!("l{i}.wv"))?;
            l.wo = self.get_fp32(&format!("l{i}.wo"))?;
            l.rel_bias = self.get_fp32(&format!("l{i}.rel_bias"))?;
            l.norm2 = self.get_fp32(&format!("l{i}.norm2"))?;
            l.w_gate = self.get_fp32(&format!("l{i}.w_gate"))?;
            l.w_up = self.get_fp32(&format!("l{i}.w_up"))?;
            l.w_down = self.get_fp32(&format!("l{i}.w_down"))?;
        }
        model.norm_f = self.get_fp32("norm_f")?;
        model.proj_w = self.get_fp32("proj_w")?;
        model.blank_vec = self.get_fp32("blank_vec")?;
        model.blank_bias = self.blank_bias;
        Ok(model)
    }
}

/// Matrix stored natively as Q8 (for low-RAM inference) or FP32 fallback.
enum InferMat {
    Q8 {
        out_f: usize,
        in_f: usize,
        wq: Vec<i8>,
        ws: Vec<u16>,
    },
    Fp32 {
        out_f: usize,
        in_f: usize,
        w: Vec<f32>,
    },
}

impl InferMat {
    fn from_tensor(t: &LctcTensor) -> Result<Self, String> {
        match t {
            LctcTensor::Q8 {
                out_features,
                in_features,
                wq,
                ws,
            } => Ok(Self::Q8 {
                out_f: *out_features,
                in_f: *in_features,
                wq: wq.clone(),
                ws: ws.clone(),
            }),
            LctcTensor::Fp32 { shape, data } => {
                if shape.len() != 2 {
                    return Err("expected 2D matrix tensor".into());
                }
                Ok(Self::Fp32 {
                    out_f: shape[0],
                    in_f: shape[1],
                    w: data.clone(),
                })
            }
        }
    }

    fn forward(&self, x: &[f32], m: usize, out: &mut [f32]) {
        match self {
            InferMat::Q8 { out_f, in_f, wq, ws } => {
                q8_matmul_nt(x, m, wq, ws, *out_f, *in_f, out);
            }
            InferMat::Fp32 { out_f, in_f, w } => {
                crate::ops::matmul_nt(x, w, out, m, *out_f, *in_f);
            }
        }
    }
}

struct InferLayer {
    norm1: Vec<f32>,
    wq: InferMat,
    wk: InferMat,
    wv: InferMat,
    wo: InferMat,
    rel_bias: Vec<f32>,
    norm2: Vec<f32>,
    w_gate: InferMat,
    w_up: InferMat,
    w_down: InferMat,
}

/// Ultra-low-RAM pure-CPU Q8 inference runtime for V6 CTC line recognition.
pub struct CtcRuntime {
    pub cfg: CtcConfig,
    conv0_w: Vec<f32>,
    conv0_b: Vec<f32>,
    norm0: Vec<f32>,
    dw1_w: Vec<f32>,
    dw1_b: Vec<f32>,
    pw1_w: InferMat,
    pw1_b: Vec<f32>,
    norm1: Vec<f32>,
    dw2_w: Vec<f32>,
    dw2_b: Vec<f32>,
    pw2_w: InferMat,
    pw2_b: Vec<f32>,
    norm2: Vec<f32>,
    dw3_w: Vec<f32>,
    dw3_b: Vec<f32>,
    pw3_w: InferMat,
    pw3_b: Vec<f32>,
    norm3: Vec<f32>,
    dw4_w: Vec<f32>,
    dw4_b: Vec<f32>,
    pw4_w: Option<InferMat>,
    pw4_b: Vec<f32>,
    norm4: Vec<f32>,
    layers: Vec<InferLayer>,
    norm_f: Vec<f32>,
    proj_w: InferMat,
    blank_unit: Vec<f32>,
    blank_bias: f32,
    pub pack: Q8PackFile,
    id_to_char: Vec<char>,
}

impl CtcRuntime {
    pub fn load(lctc_path: impl AsRef<Path>, pack_path: impl AsRef<Path>) -> Result<Self, String> {
        let f = LctcFile::load(lctc_path)?;
        let pack = Q8PackFile::load(pack_path).map_err(|e| e.to_string())?;
        let cfg = f.config.clone();
        cfg.validate()?;
        if pack.n_prototypes != cfg.vocab_size || pack.embed_dim != cfg.embed_dim {
            return Err(format!(
                "pack mismatch: pack has {}x{}, model expects {}x{}",
                pack.n_prototypes, pack.embed_dim, cfg.vocab_size, cfg.embed_dim
            ));
        }

        let mat = |name: &str| -> Result<InferMat, String> {
            let t = f.tensors.get(name).ok_or_else(|| format!("missing tensor {name}"))?;
            InferMat::from_tensor(t)
        };

        let (dw4_w, dw4_b, pw4_w, pw4_b, norm4) = if cfg.stem_res_block {
            (
                f.get_fp32("dw4_w")?,
                f.get_fp32("dw4_b")?,
                Some(mat("pw4_w")?),
                f.get_fp32("pw4_b")?,
                f.get_fp32("norm4")?,
            )
        } else {
            (Vec::new(), Vec::new(), None, Vec::new(), Vec::new())
        };

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            layers.push(InferLayer {
                norm1: f.get_fp32(&format!("l{i}.norm1"))?,
                wq: mat(&format!("l{i}.wq"))?,
                wk: mat(&format!("l{i}.wk"))?,
                wv: mat(&format!("l{i}.wv"))?,
                wo: mat(&format!("l{i}.wo"))?,
                rel_bias: f.get_fp32(&format!("l{i}.rel_bias"))?,
                norm2: f.get_fp32(&format!("l{i}.norm2"))?,
                w_gate: mat(&format!("l{i}.w_gate"))?,
                w_up: mat(&format!("l{i}.w_up"))?,
                w_down: mat(&format!("l{i}.w_down"))?,
            });
        }

        let blank_vec = f.get_fp32("blank_vec")?;
        let bnorm = blank_vec.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
        let blank_unit = blank_vec.iter().map(|v| v / bnorm).collect();
        let id_to_char: Vec<char> = pack
            .entries
            .iter()
            .map(|e| e.ch.chars().next().unwrap_or('\u{FFFD}'))
            .collect();

        Ok(Self {
            cfg,
            conv0_w: f.get_fp32("conv0_w")?,
            conv0_b: f.get_fp32("conv0_b")?,
            norm0: f.get_fp32("norm0")?,
            dw1_w: f.get_fp32("dw1_w")?,
            dw1_b: f.get_fp32("dw1_b")?,
            pw1_w: mat("pw1_w")?,
            pw1_b: f.get_fp32("pw1_b")?,
            norm1: f.get_fp32("norm1")?,
            dw2_w: f.get_fp32("dw2_w")?,
            dw2_b: f.get_fp32("dw2_b")?,
            pw2_w: mat("pw2_w")?,
            pw2_b: f.get_fp32("pw2_b")?,
            norm2: f.get_fp32("norm2")?,
            dw3_w: f.get_fp32("dw3_w")?,
            dw3_b: f.get_fp32("dw3_b")?,
            pw3_w: mat("pw3_w")?,
            pw3_b: f.get_fp32("pw3_b")?,
            norm3: f.get_fp32("norm3")?,
            dw4_w,
            dw4_b,
            pw4_w,
            pw4_b,
            norm4,
            layers,
            norm_f: f.get_fp32("norm_f")?,
            proj_w: mat("proj_w")?,
            blank_unit,
            blank_bias: f.blank_bias,
            pack,
            id_to_char,
        })
    }

    /// Recognize a preprocessed grayscale line `[1, 32, W]` normalized to `[-1, 1]` (`W % 4 == 0`).
    pub fn recognize_normalized(&self, input: &[f32], w: usize, valid_t: usize) -> String {
        assert_eq!(w % 4, 0, "input width must be divisible by 4");
        let cfg = &self.cfg;
        let c0 = cfg.stem_c0;
        let c1 = cfg.stem_c1;
        let c2 = cfg.stem_c2;
        let h = cfg.hidden;
        let d = cfg.embed_dim;
        let eps = cfg.eps;
        let w2 = w / 2;
        let t = w / 4;
        let vt = valid_t.min(t);

        let add_bias = |buf: &mut [f32], bias: &[f32], rows: usize, dim: usize| {
            for r in 0..rows {
                let row = &mut buf[r * dim..(r + 1) * dim];
                for i in 0..dim {
                    row[i] += bias[i];
                }
            }
        };

        let stem_len = (16 * w2 * c0).max(8 * t * c1).max(4 * t * c2).max(2 * t * h);
        let mut a = vec![0.0; stem_len];
        let mut b = vec![0.0; stem_len];

        // Stage 0
        let s0_conv = &mut a[..c0 * 16 * w2];
        conv3x3_fwd(input, &self.conv0_w, &self.conv0_b, 1, 1, c0, 32, w, 2, 2, s0_conv);
        let m0 = 16 * w2;
        let s0_nhwc = &mut b[..m0 * c0];
        nchw_to_nhwc(s0_conv, 1, c0, m0, s0_nhwc);
        let s0_norm = &mut a[..m0 * c0];
        let mut rstd = vec![0.0; m0.max(t)];
        rmsnorm_fwd(s0_nhwc, &self.norm0, m0, c0, eps, s0_norm, &mut rstd[..m0]);
        for v in s0_norm.iter_mut() {
            *v = silu(*v);
        }
        let s0_nchw = &mut b[..m0 * c0];
        nhwc_to_nchw(s0_norm, 1, c0, m0, s0_nchw);

        // Stage 1
        let s1_dw = &mut a[..c0 * 8 * t];
        dwconv3x3_fwd(s0_nchw, &self.dw1_w, &self.dw1_b, 1, c0, 16, w2, 2, 2, s1_dw);
        let m1 = 8 * t;
        let s1_dw_nhwc = &mut b[..m1 * c0];
        nchw_to_nhwc(s1_dw, 1, c0, m1, s1_dw_nhwc);
        let s1_pw = &mut a[..m1 * c1];
        self.pw1_w.forward(s1_dw_nhwc, m1, s1_pw);
        add_bias(s1_pw, &self.pw1_b, m1, c1);
        let s1_norm = &mut b[..m1 * c1];
        rmsnorm_fwd(s1_pw, &self.norm1, m1, c1, eps, s1_norm, &mut rstd[..m1]);
        for v in s1_norm.iter_mut() {
            *v = silu(*v);
        }
        let s1_nchw = &mut a[..m1 * c1];
        nhwc_to_nchw(s1_norm, 1, c1, m1, s1_nchw);

        // Stage 2
        let s2_dw = &mut b[..c1 * 4 * t];
        dwconv3x3_fwd(s1_nchw, &self.dw2_w, &self.dw2_b, 1, c1, 8, t, 2, 1, s2_dw);
        let m2 = 4 * t;
        let s2_dw_nhwc = &mut a[..m2 * c1];
        nchw_to_nhwc(s2_dw, 1, c1, m2, s2_dw_nhwc);
        let s2_pw = &mut b[..m2 * c2];
        self.pw2_w.forward(s2_dw_nhwc, m2, s2_pw);
        add_bias(s2_pw, &self.pw2_b, m2, c2);
        let s2_norm = &mut a[..m2 * c2];
        rmsnorm_fwd(s2_pw, &self.norm2, m2, c2, eps, s2_norm, &mut rstd[..m2]);
        for v in s2_norm.iter_mut() {
            *v = silu(*v);
        }
        let s2_nchw = &mut b[..m2 * c2];
        nhwc_to_nchw(s2_norm, 1, c2, m2, s2_nchw);

        // Stage 3
        let s3_dw = &mut a[..c2 * 2 * t];
        dwconv3x3_fwd(s2_nchw, &self.dw3_w, &self.dw3_b, 1, c2, 4, t, 2, 1, s3_dw);
        let m3 = 2 * t;
        let s3_dw_nhwc = &mut b[..m3 * c2];
        nchw_to_nhwc(s3_dw, 1, c2, m3, s3_dw_nhwc);
        let s3_pw = &mut a[..m3 * h];
        self.pw3_w.forward(s3_dw_nhwc, m3, s3_pw);
        add_bias(s3_pw, &self.pw3_b, m3, h);
        let s3_norm = &mut b[..m3 * h];
        rmsnorm_fwd(s3_pw, &self.norm3, m3, h, eps, s3_norm, &mut rstd[..m3]);
        for v in s3_norm.iter_mut() {
            *v = silu(*v);
        }

        // Optional Stage 4 residual
        if let Some(pw4) = &self.pw4_w {
            let mut s3_nchw = vec![0.0; m3 * h];
            nhwc_to_nchw(s3_norm, 1, h, m3, &mut s3_nchw);
            let mut s4_dw = vec![0.0; m3 * h];
            dwconv3x3_fwd(&s3_nchw, &self.dw4_w, &self.dw4_b, 1, h, 2, t, 1, 1, &mut s4_dw);
            let mut s4_dw_nhwc = vec![0.0; m3 * h];
            nchw_to_nhwc(&s4_dw, 1, h, m3, &mut s4_dw_nhwc);
            let mut s4_pw = vec![0.0; m3 * h];
            pw4.forward(&s4_dw_nhwc, m3, &mut s4_pw);
            add_bias(&mut s4_pw, &self.pw4_b, m3, h);
            let mut s4_norm = vec![0.0; m3 * h];
            rmsnorm_fwd(&s4_pw, &self.norm4, m3, h, eps, &mut s4_norm, &mut rstd[..m3]);
            for i in 0..m3 * h {
                s3_norm[i] += silu(s4_norm[i]);
            }
        }

        let mut x = vec![0.0; t * h];
        avgpool2x1_nhwc_fwd(s3_norm, 1, t, h, &mut x);
        drop((a, b));

        let n_heads = cfg.n_heads;
        let head_dim = cfg.head_dim();
        let max_rel = cfg.max_rel_pos as isize;
        let rel_len = cfg.rel_bias_len();
        let attn_scale = 1.0 / (head_dim as f32).sqrt();
        let ffn = cfg.ffn;

        let mut n1 = vec![0.0; t * h];
        let mut q = vec![0.0; t * h];
        let mut k = vec![0.0; t * h];
        let mut v = vec![0.0; t * h];
        let mut ctx = vec![0.0; t * h];
        let mut attn_out = vec![0.0; t * h];
        let mut scores = vec![0.0; t];
        let mut gate = vec![0.0; t * ffn];
        let mut up = vec![0.0; t * ffn];
        let mut ffn_out = vec![0.0; t * h];

        for l in &self.layers {
            rmsnorm_fwd(&x, &l.norm1, t, h, eps, &mut n1, &mut rstd[..t]);
            l.wq.forward(&n1, t, &mut q);
            l.wk.forward(&n1, t, &mut k);
            l.wv.forward(&n1, t, &mut v);

            for hd in 0..n_heads {
                let off = hd * head_dim;
                let rb = &l.rel_bias[hd * rel_len..(hd + 1) * rel_len];
                for i in 0..vt {
                    let qi = &q[i * h + off..i * h + off + head_dim];
                    let mut max_s = f32::NEG_INFINITY;
                    for j in 0..vt {
                        let kj = &k[j * h + off..j * h + off + head_dim];
                        let rel = ((j as isize - i as isize).clamp(-max_rel, max_rel) + max_rel) as usize;
                        let s = dot_f32(qi, kj) * attn_scale + rb[rel];
                        scores[j] = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }
                    let mut sum_e = 0.0f32;
                    for j in 0..vt {
                        let e = (scores[j] - max_s).exp();
                        scores[j] = e;
                        sum_e += e;
                    }
                    let inv = 1.0 / sum_e.max(1e-12);
                    let ci = &mut ctx[i * h + off..i * h + off + head_dim];
                    ci.fill(0.0);
                    for j in 0..vt {
                        let pv = scores[j] * inv;
                        let vj = &v[j * h + off..j * h + off + head_dim];
                        for u in 0..head_dim {
                            ci[u] += pv * vj[u];
                        }
                    }
                }
            }
            for i in vt..t {
                ctx[i * h..(i + 1) * h].fill(0.0);
            }
            l.wo.forward(&ctx, t, &mut attn_out);
            for i in 0..t * h {
                x[i] += attn_out[i];
            }

            rmsnorm_fwd(&x, &l.norm2, t, h, eps, &mut n1, &mut rstd[..t]);
            l.w_gate.forward(&n1, t, &mut gate);
            l.w_up.forward(&n1, t, &mut up);
            for i in 0..t * ffn {
                gate[i] = silu(gate[i]) * up[i];
            }
            l.w_down.forward(&gate, t, &mut ffn_out);
            for i in 0..t * h {
                x[i] += ffn_out[i];
            }
        }

        rmsnorm_fwd(&x, &self.norm_f, t, h, eps, &mut n1, &mut rstd[..t]);
        let mut u = vec![0.0; t * d];
        self.proj_w.forward(&n1, t, &mut u);
        let mut z = vec![0.0; t * d];
        l2_norm_fwd(&u, t, d, 1e-6, &mut z, &mut rstd[..t]);

        // Stream greedy argmax over Q8 prototype blocks (512 classes at a time)
        // instead of allocating full [vt, vocab_size] + [vt, vocab_size + 1] logit matrices.
        let ids = stream_ctc_greedy_decode(
            &z,
            vt,
            d,
            &self.pack.wq,
            &self.pack.ws,
            cfg.vocab_size,
            &self.blank_unit,
            self.blank_bias,
            cfg.cos_scale,
            512,
        );
        ids.into_iter().map(|id| self.id_to_char[id]).collect()
    }

    /// Resize an arbitrary grayscale line crop `[h, w]` (0..=255) to height=32 preserving aspect
    /// ratio, pad width right-side to multiple of 4, normalize to `[-1, 1]`, and run greedy CTC.
    pub fn recognize_line_u8(&self, gray: &[u8], width: usize, height: usize) -> String {
        let (input, padded_w, valid_t) = preprocess_line_u8(gray, width, height, 1536);
        if input.is_empty() {
            return String::new();
        }
        self.recognize_normalized(&input, padded_w, valid_t)
    }
}

/// Stream greedy CTC argmax over Q8 prototype blocks of `block_cls` classes at a time.
/// Reduces peak logit scratch RAM from `O(T * V)` (~19.7 MiB) to `O(T * block_cls)` (~0.2 MiB)
/// with exact argmax parity against full-matrix `ctc_greedy_decode`.
fn stream_ctc_greedy_decode(
    z: &[f32],
    vt: usize,
    d: usize,
    wq: &[i8],
    ws: &[u16],
    v_size: usize,
    blank_unit: &[f32],
    blank_bias: f32,
    scale: f32,
    block_cls: usize,
) -> Vec<usize> {
    if vt == 0 {
        return Vec::new();
    }
    let nb = d / BLOCK_Q8;
    let blk = block_cls.max(1);
    let mut best_val = vec![f32::NEG_INFINITY; vt];
    let mut best_id = vec![v_size; vt];

    let mut block_logits = vec![0.0f32; vt * blk.min(v_size.max(1))];
    let mut c0 = 0usize;
    while c0 < v_size {
        let c_len = blk.min(v_size - c0);
        let wq_slice = &wq[c0 * d..(c0 + c_len) * d];
        let ws_slice = &ws[c0 * nb..(c0 + c_len) * nb];
        let out_slice = &mut block_logits[..vt * c_len];
        q8_matmul_nt(&z[..vt * d], vt, wq_slice, ws_slice, c_len, d, out_slice);
        for i in 0..vt {
            let row = &out_slice[i * c_len..(i + 1) * c_len];
            let mut bv = best_val[i];
            let mut bi = best_id[i];
            for c in 0..c_len {
                let v = row[c] * scale;
                if v > bv {
                    bv = v;
                    bi = c0 + c;
                }
            }
            best_val[i] = bv;
            best_id[i] = bi;
        }
        c0 += c_len;
    }

    for i in 0..vt {
        let bv = dot_f32(&z[i * d..(i + 1) * d], blank_unit) * scale + blank_bias;
        if bv > best_val[i] {
            best_val[i] = bv;
            best_id[i] = v_size;
        }
    }

    let mut out = Vec::new();
    let mut prev = v_size;
    for &id in &best_id {
        if id != prev && id != v_size {
            out.push(id);
        }
        prev = id;
    }
    out
}

/// Empty on invalid input.
pub fn preprocess_line_u8(
    gray: &[u8],
    width: usize,
    height: usize,
    max_width: usize,
) -> (Vec<f32>, usize, usize) {
    if gray.is_empty() || max_width == 0 || width.checked_mul(height) != Some(gray.len()) {
        return Default::default();
    }
    let (Ok(w), Ok(h)) = (u32::try_from(width), u32::try_from(height)) else {
        return Default::default();
    };
    let Some(img) = image::ImageBuffer::<image::Luma<u8>, _>::from_raw(w, h, gray) else {
        return Default::default();
    };
    let scale = 32.0 / height as f32;
    let raw_w = ((width as f32) * scale).round().max(4.0) as usize;
    let content_w = raw_w.min(max_width);
    let Ok(target_w) = u32::try_from(content_w) else {
        return Default::default();
    };
    if content_w > isize::MAX as usize / (32 * size_of::<f32>()) - 3 {
        return Default::default();
    }
    let padded_w = content_w.max(16).div_ceil(4) * 4;
    let valid_t = content_w.div_ceil(4);
    let resized =
        image::imageops::resize(&img, target_w, 32, image::imageops::FilterType::Triangle);

    // Use median of left/right border column for right-padding so dark/light panels blend naturally.
    let mut border_vals = Vec::with_capacity(64);
    for y in 0..32 {
        border_vals.push(resized.get_pixel(0, y)[0]);
        border_vals.push(resized.get_pixel((content_w - 1) as u32, y)[0]);
    }
    border_vals.sort_unstable();
    let pad_val = border_vals[border_vals.len() / 2] as f32 / 127.5 - 1.0;

    let mut out = vec![pad_val; 32 * padded_w];
    for y in 0..32 {
        let row_off = y * padded_w;
        for x in 0..content_w {
            out[row_off + x] = resized.get_pixel(x as u32, y as u32)[0] as f32 / 127.5 - 1.0;
        }
    }
    (out, padded_w, valid_t)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ctc::ctc_greedy_decode;

    #[test]
    fn test_stream_ctc_greedy_decode_exact_parity() {
        let vt = 48usize;
        let d = 64usize;
        let v_size = 1300usize; // non-multiple of 512 to test tail block
        let scale = 14.0f32;
        let blank_bias = -0.35f32;

        // Deterministic pseudo-random inputs.
        let mut s: u64 = 0x1234_5678_9ABC_DEF0;
        let mut next_f32 = || -> f32 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / ((1u64 << 24) as f32)) * 2.0 - 1.0
        };

        let mut z = vec![0.0f32; vt * d];
        for i in 0..vt {
            let mut ss = 0.0f32;
            for k in 0..d {
                let v = next_f32();
                z[i * d + k] = v;
                ss += v * v;
            }
            let inv = 1.0 / ss.sqrt().max(1e-6);
            for k in 0..d {
                z[i * d + k] *= inv;
            }
        }

        let mut proto_fp32 = vec![0.0f32; v_size * d];
        for r in 0..v_size {
            let mut ss = 0.0f32;
            for k in 0..d {
                let v = next_f32();
                proto_fp32[r * d + k] = v;
                ss += v * v;
            }
            let inv = 1.0 / ss.sqrt().max(1e-6);
            for k in 0..d {
                proto_fp32[r * d + k] *= inv;
            }
        }
        let (wq, ws) = quantize_q8_matrix(&proto_fp32, v_size, d);

        let mut blank_unit = vec![0.0f32; d];
        let mut bss = 0.0f32;
        for k in 0..d {
            let v = next_f32();
            blank_unit[k] = v;
            bss += v * v;
        }
        let binv = 1.0 / bss.sqrt().max(1e-6);
        for v in &mut blank_unit {
            *v *= binv;
        }

        // Reference full-matrix decode.
        let n_cls = v_size + 1;
        let mut logits_v = vec![0.0f32; vt * v_size];
        q8_matmul_nt(&z, vt, &wq, &ws, v_size, d, &mut logits_v);
        let mut logits = vec![0.0f32; vt * n_cls];
        for i in 0..vt {
            let lv = &logits_v[i * v_size..(i + 1) * v_size];
            let row = &mut logits[i * n_cls..(i + 1) * n_cls];
            for c in 0..v_size {
                row[c] = lv[c] * scale;
            }
            row[v_size] = dot_f32(&z[i * d..(i + 1) * d], &blank_unit) * scale + blank_bias;
        }
        let expected = ctc_greedy_decode(&logits, vt, n_cls, v_size);

        let streamed_512 = stream_ctc_greedy_decode(
            &z, vt, d, &wq, &ws, v_size, &blank_unit, blank_bias, scale, 512,
        );
        let streamed_128 = stream_ctc_greedy_decode(
            &z, vt, d, &wq, &ws, v_size, &blank_unit, blank_bias, scale, 128,
        );
        assert_eq!(streamed_512, expected);
        assert_eq!(streamed_128, expected);
        assert!(!expected.is_empty());
    }
}
