use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::io;
use std::path::Path;

use half::f16;
use serde::{Deserialize, Serialize};

pub const LDET_MAGIC: &[u8; 4] = b"LDET";
pub const LDET_VERSION: u32 = 1;
pub const BLOCK_T2: usize = 128;
pub const BLOCK_Q8: usize = 32;
pub const QMAX: f32 = 127.0;

#[derive(Debug)]
pub enum LdetError {
    Io(io::Error),
    Json(serde_json::Error),
    InvalidFormat(String),
}

impl fmt::Display for LdetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LdetError::Io(e) => write!(f, "I/O error: {e}"),
            LdetError::Json(e) => write!(f, "JSON error: {e}"),
            LdetError::InvalidFormat(msg) => write!(f, "Invalid .ldet format: {msg}"),
        }
    }
}

impl std::error::Error for LdetError {}

impl From<io::Error> for LdetError {
    fn from(e: io::Error) -> Self {
        LdetError::Io(e)
    }
}

impl From<serde_json::Error> for LdetError {
    fn from(e: serde_json::Error) -> Self {
        LdetError::Json(e)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TensorFormat {
    Fp32,
    Q8,
    T2,
}

impl TensorFormat {
    pub fn as_str(self) -> &'static str {
        match self {
            TensorFormat::Fp32 => "fp32",
            TensorFormat::Q8 => "q8",
            TensorFormat::T2 => "t2",
        }
    }

    pub fn from_str_tag(s: &str) -> Result<Self, LdetError> {
        match s {
            "fp32" => Ok(TensorFormat::Fp32),
            "q8" => Ok(TensorFormat::Q8),
            "t2" => Ok(TensorFormat::T2),
            other => Err(LdetError::InvalidFormat(format!(
                "unknown tensor format '{other}'"
            ))),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LdetConfig {
    #[serde(default = "default_in_channels")]
    pub in_channels: usize,
    pub stem_channels: usize,
    pub stage_channels: [usize; 3],
    pub stage_blocks: [usize; 3],
    #[serde(default = "default_expand_ratio")]
    pub expand_ratio: usize,
    #[serde(default = "default_fpn_channels")]
    pub fpn_channels: usize,
    #[serde(default = "default_out_stride")]
    pub out_stride: usize,
    #[serde(default = "default_out_channels")]
    pub out_channels: usize,
    #[serde(default = "default_quant_mode")]
    pub quant_mode: String,
    #[serde(default = "default_eps")]
    pub eps: f32,
}

fn default_in_channels() -> usize {
    3
}
fn default_expand_ratio() -> usize {
    2
}
fn default_fpn_channels() -> usize {
    24
}
fn default_out_stride() -> usize {
    2
}
fn default_out_channels() -> usize {
    4
}
fn default_quant_mode() -> String {
    "fp32".to_string()
}
fn default_eps() -> f32 {
    1e-6
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LdetTensorEntry {
    pub name: String,
    pub format: String,
    pub shape: Vec<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub offset: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub nbytes: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub out_features: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub in_features: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub n_blocks: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub codes_offset: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub codes_nbytes: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub packed_offset: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub packed_nbytes: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scales_offset: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scales_nbytes: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LdetHeader {
    pub format: String,
    pub version: u32,
    pub config: LdetConfig,
    pub tensors: Vec<LdetTensorEntry>,
}

#[derive(Debug, Clone)]
pub struct LdetTensor {
    pub format: TensorFormat,
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct LdetFile {
    pub header: LdetHeader,
    pub tensors: BTreeMap<String, LdetTensor>,
    pub file_bytes: usize,
}

fn block_count(k: usize, block: usize) -> usize {
    k.div_ceil(block)
}

pub fn pack_t2_matrix(w: &[f32], out_f: usize, in_f: usize) -> (Vec<u8>, Vec<u8>) {
    let nb = block_count(in_f, BLOCK_T2);
    let mut packed = vec![0u8; out_f * nb * (BLOCK_T2 / 4)];
    let mut scales_raw = Vec::with_capacity(out_f * nb * 2);

    for r in 0..out_f {
        let row = &w[r * in_f..(r + 1) * in_f];
        for b in 0..nb {
            let start = b * BLOCK_T2;
            let end = (start + BLOCK_T2).min(in_f);
            let count = (end - start) as f64;
            let mut sum = 0.0f64;
            for &v in &row[start..end] {
                sum += (v as f64).abs();
            }
            let abs_mean = (sum / count) as f32;
            let s_f16 = f16::from_f32(abs_mean);
            scales_raw.extend_from_slice(&s_f16.to_le_bytes());
            let s_f32 = s_f16.to_f32();
            let inv_s = if s_f32 > 0.0 { 1.0 / s_f32 } else { 0.0 };

            let mut codes = [1u8; BLOCK_T2]; // code 0 + 1 = 1
            if s_f32 > 0.0 {
                for (i, &v) in row[start..end].iter().enumerate() {
                    let q = (v * inv_s).round_ties_even().clamp(-1.0, 1.0) as i8;
                    codes[i] = (q + 1) as u8;
                }
            }
            let p_base = (r * nb + b) * 32;
            for j in 0..32 {
                packed[p_base + j] = codes[j]
                    | (codes[32 + j] << 2)
                    | (codes[64 + j] << 4)
                    | (codes[96 + j] << 6);
            }
        }
    }
    (packed, scales_raw)
}

pub fn unpack_t2_matrix(
    packed: &[u8],
    scales_raw: &[u8],
    out_f: usize,
    in_f: usize,
) -> Result<Vec<f32>, LdetError> {
    let nb = block_count(in_f, BLOCK_T2);
    let expected_packed = out_f * nb * (BLOCK_T2 / 4);
    let expected_scales = out_f * nb * 2;
    if packed.len() != expected_packed {
        return Err(LdetError::InvalidFormat(format!(
            "t2 packed size mismatch: expected {expected_packed}, got {}",
            packed.len()
        )));
    }
    if scales_raw.len() != expected_scales {
        return Err(LdetError::InvalidFormat(format!(
            "t2 scales size mismatch: expected {expected_scales}, got {}",
            scales_raw.len()
        )));
    }

    let mut out = vec![0.0f32; out_f * in_f];
    for r in 0..out_f {
        let out_row = &mut out[r * in_f..(r + 1) * in_f];
        for b in 0..nb {
            let s_idx = (r * nb + b) * 2;
            let scale = f16::from_le_bytes([scales_raw[s_idx], scales_raw[s_idx + 1]]).to_f32();
            let p_base = (r * nb + b) * 32;
            let col_base = b * BLOCK_T2;
            for j in 0..32 {
                let byte = packed[p_base + j];
                let c0 = ((byte & 0x03) as i8 - 1) as f32 * scale;
                let c1 = (((byte >> 2) & 0x03) as i8 - 1) as f32 * scale;
                let c2 = (((byte >> 4) & 0x03) as i8 - 1) as f32 * scale;
                let c3 = (((byte >> 6) & 0x03) as i8 - 1) as f32 * scale;
                if col_base + j < in_f {
                    out_row[col_base + j] = c0;
                }
                if col_base + 32 + j < in_f {
                    out_row[col_base + 32 + j] = c1;
                }
                if col_base + 64 + j < in_f {
                    out_row[col_base + 64 + j] = c2;
                }
                if col_base + 96 + j < in_f {
                    out_row[col_base + 96 + j] = c3;
                }
            }
        }
    }
    Ok(out)
}

pub fn pack_q8_matrix(w: &[f32], out_f: usize, in_f: usize) -> (Vec<u8>, Vec<u8>, usize) {
    let block_size = if in_f % BLOCK_Q8 == 0 { BLOCK_Q8 } else { in_f };
    let nb = in_f / block_size;
    let mut codes = vec![0u8; out_f * in_f];
    let mut scales_raw = Vec::with_capacity(out_f * nb * 2);

    for r in 0..out_f {
        let row = &w[r * in_f..(r + 1) * in_f];
        let c_row = &mut codes[r * in_f..(r + 1) * in_f];
        for b in 0..nb {
            let start = b * block_size;
            let end = start + block_size;
            let mut amax = 0.0f32;
            for &v in &row[start..end] {
                amax = amax.max(v.abs());
            }
            let s_f16 = f16::from_f32(amax / QMAX);
            scales_raw.extend_from_slice(&s_f16.to_le_bytes());
            let s_f32 = s_f16.to_f32();
            if s_f32 > 0.0 {
                let inv_s = 1.0 / s_f32;
                for i in start..end {
                    let q = (row[i] * inv_s).round_ties_even().clamp(-QMAX, QMAX) as i8;
                    c_row[i] = q as u8;
                }
            }
        }
    }
    (codes, scales_raw, nb)
}

pub fn unpack_q8_matrix(
    codes_raw: &[u8],
    scales_raw: &[u8],
    out_f: usize,
    in_f: usize,
) -> Result<Vec<f32>, LdetError> {
    let block_size = if in_f % BLOCK_Q8 == 0 { BLOCK_Q8 } else { in_f };
    let nb = in_f / block_size;
    let expected_codes = out_f * in_f;
    let expected_scales = out_f * nb * 2;
    if codes_raw.len() != expected_codes {
        return Err(LdetError::InvalidFormat(format!(
            "q8 codes size mismatch: expected {expected_codes}, got {}",
            codes_raw.len()
        )));
    }
    if scales_raw.len() != expected_scales {
        return Err(LdetError::InvalidFormat(format!(
            "q8 scales size mismatch: expected {expected_scales}, got {}",
            scales_raw.len()
        )));
    }

    let mut out = vec![0.0f32; out_f * in_f];
    for r in 0..out_f {
        for b in 0..nb {
            let s_idx = (r * nb + b) * 2;
            let scale = f16::from_le_bytes([scales_raw[s_idx], scales_raw[s_idx + 1]]).to_f32();
            let base = r * in_f + b * block_size;
            for i in 0..block_size {
                let q = codes_raw[base + i] as i8;
                out[base + i] = (q as f32) * scale;
            }
        }
    }
    Ok(out)
}

fn slice_payload<'a>(payload: &'a [u8], offset: usize, len: usize) -> Result<&'a [u8], LdetError> {
    let end = offset
        .checked_add(len)
        .ok_or_else(|| LdetError::InvalidFormat("payload offset overflow".into()))?;
    payload.get(offset..end).ok_or_else(|| {
        LdetError::InvalidFormat(format!(
            "payload out of bounds: {offset}..{end} > {}",
            payload.len()
        ))
    })
}

impl LdetFile {
    pub fn load(path: impl AsRef<Path>) -> Result<Self, LdetError> {
        let raw = fs::read(path)?;
        let file_bytes = raw.len();
        if raw.len() < 12 || &raw[0..4] != LDET_MAGIC {
            return Err(LdetError::InvalidFormat(
                "missing or invalid LDET magic".into(),
            ));
        }
        let version = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]);
        if version != LDET_VERSION {
            return Err(LdetError::InvalidFormat(format!(
                "unsupported .ldet version {version}"
            )));
        }
        let header_len = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize;
        let header_end = 12usize
            .checked_add(header_len)
            .ok_or_else(|| LdetError::InvalidFormat("header length overflow".into()))?;
        if header_end > raw.len() {
            return Err(LdetError::InvalidFormat(
                "header extends past end of file".into(),
            ));
        }

        let header: LdetHeader = serde_json::from_slice(&raw[12..header_end])?;
        let payload = &raw[header_end..];

        let mut tensors = BTreeMap::new();
        for entry in &header.tensors {
            let fmt = TensorFormat::from_str_tag(&entry.format)?;
            let numel: usize = entry.shape.iter().product();
            let data = match fmt {
                TensorFormat::Fp32 => {
                    let off = entry.offset.ok_or_else(|| {
                        LdetError::InvalidFormat(format!("fp32 {} missing offset", entry.name))
                    })?;
                    let nb = entry.nbytes.ok_or_else(|| {
                        LdetError::InvalidFormat(format!("fp32 {} missing nbytes", entry.name))
                    })?;
                    if nb != numel * 4 {
                        return Err(LdetError::InvalidFormat(format!(
                            "fp32 {} nbytes {} != {}",
                            entry.name,
                            nb,
                            numel * 4
                        )));
                    }
                    let bytes = slice_payload(payload, off, nb)?;
                    bytes
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect()
                }
                TensorFormat::Q8 => {
                    let c_off = entry.codes_offset.ok_or_else(|| {
                        LdetError::InvalidFormat(format!("q8 {} missing codes_offset", entry.name))
                    })?;
                    let c_nb = entry.codes_nbytes.ok_or_else(|| {
                        LdetError::InvalidFormat(format!("q8 {} missing codes_nbytes", entry.name))
                    })?;
                    let s_off = entry.scales_offset.ok_or_else(|| {
                        LdetError::InvalidFormat(format!("q8 {} missing scales_offset", entry.name))
                    })?;
                    let s_nb = entry.scales_nbytes.ok_or_else(|| {
                        LdetError::InvalidFormat(format!("q8 {} missing scales_nbytes", entry.name))
                    })?;
                    let out_f = entry.out_features.ok_or_else(|| {
                        LdetError::InvalidFormat(format!("q8 {} missing out_features", entry.name))
                    })?;
                    let in_f = entry.in_features.ok_or_else(|| {
                        LdetError::InvalidFormat(format!("q8 {} missing in_features", entry.name))
                    })?;
                    let codes = slice_payload(payload, c_off, c_nb)?;
                    let scales = slice_payload(payload, s_off, s_nb)?;
                    unpack_q8_matrix(codes, scales, out_f, in_f)?
                }
                TensorFormat::T2 => {
                    let p_off = entry.packed_offset.ok_or_else(|| {
                        LdetError::InvalidFormat(format!("t2 {} missing packed_offset", entry.name))
                    })?;
                    let p_nb = entry.packed_nbytes.ok_or_else(|| {
                        LdetError::InvalidFormat(format!("t2 {} missing packed_nbytes", entry.name))
                    })?;
                    let s_off = entry.scales_offset.ok_or_else(|| {
                        LdetError::InvalidFormat(format!("t2 {} missing scales_offset", entry.name))
                    })?;
                    let s_nb = entry.scales_nbytes.ok_or_else(|| {
                        LdetError::InvalidFormat(format!("t2 {} missing scales_nbytes", entry.name))
                    })?;
                    let out_f = entry.out_features.ok_or_else(|| {
                        LdetError::InvalidFormat(format!("t2 {} missing out_features", entry.name))
                    })?;
                    let in_f = entry.in_features.ok_or_else(|| {
                        LdetError::InvalidFormat(format!("t2 {} missing in_features", entry.name))
                    })?;
                    let packed = slice_payload(payload, p_off, p_nb)?;
                    let scales = slice_payload(payload, s_off, s_nb)?;
                    unpack_t2_matrix(packed, scales, out_f, in_f)?
                }
            };
            if data.len() != numel {
                return Err(LdetError::InvalidFormat(format!(
                    "tensor {} decoded length {} != expected {}",
                    entry.name,
                    data.len(),
                    numel
                )));
            }
            tensors.insert(
                entry.name.clone(),
                LdetTensor {
                    format: fmt,
                    shape: entry.shape.clone(),
                    data,
                },
            );
        }

        Ok(Self {
            header,
            tensors,
            file_bytes,
        })
    }

    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), LdetError> {
        let mut entries = Vec::with_capacity(self.tensors.len());
        let mut payload = Vec::new();

        for (name, tensor) in &self.tensors {
            let numel: usize = tensor.shape.iter().product();
            if tensor.data.len() != numel {
                return Err(LdetError::InvalidFormat(format!(
                    "tensor {name} data length {} != shape product {numel}",
                    tensor.data.len()
                )));
            }
            match tensor.format {
                TensorFormat::Fp32 => {
                    let offset = payload.len();
                    let nbytes = tensor.data.len() * 4;
                    payload.reserve(nbytes);
                    for &v in &tensor.data {
                        payload.extend_from_slice(&v.to_le_bytes());
                    }
                    entries.push(LdetTensorEntry {
                        name: name.clone(),
                        format: "fp32".to_string(),
                        shape: tensor.shape.clone(),
                        offset: Some(offset),
                        nbytes: Some(nbytes),
                        out_features: None,
                        in_features: None,
                        n_blocks: None,
                        codes_offset: None,
                        codes_nbytes: None,
                        packed_offset: None,
                        packed_nbytes: None,
                        scales_offset: None,
                        scales_nbytes: None,
                    });
                }
                TensorFormat::Q8 => {
                    let out_f = *tensor.shape.first().ok_or_else(|| {
                        LdetError::InvalidFormat(format!("q8 tensor {name} has empty shape"))
                    })?;
                    let in_f = numel / out_f;
                    let (codes, scales, nb) = pack_q8_matrix(&tensor.data, out_f, in_f);
                    let codes_offset = payload.len();
                    let codes_nbytes = codes.len();
                    payload.extend_from_slice(&codes);
                    let scales_offset = payload.len();
                    let scales_nbytes = scales.len();
                    payload.extend_from_slice(&scales);
                    entries.push(LdetTensorEntry {
                        name: name.clone(),
                        format: "q8".to_string(),
                        shape: tensor.shape.clone(),
                        offset: None,
                        nbytes: None,
                        out_features: Some(out_f),
                        in_features: Some(in_f),
                        n_blocks: Some(nb),
                        codes_offset: Some(codes_offset),
                        codes_nbytes: Some(codes_nbytes),
                        packed_offset: None,
                        packed_nbytes: None,
                        scales_offset: Some(scales_offset),
                        scales_nbytes: Some(scales_nbytes),
                    });
                }
                TensorFormat::T2 => {
                    let out_f = *tensor.shape.first().ok_or_else(|| {
                        LdetError::InvalidFormat(format!("t2 tensor {name} has empty shape"))
                    })?;
                    let in_f = numel / out_f;
                    let (packed, scales) = pack_t2_matrix(&tensor.data, out_f, in_f);
                    let nb = block_count(in_f, BLOCK_T2);
                    let packed_offset = payload.len();
                    let packed_nbytes = packed.len();
                    payload.extend_from_slice(&packed);
                    let scales_offset = payload.len();
                    let scales_nbytes = scales.len();
                    payload.extend_from_slice(&scales);
                    entries.push(LdetTensorEntry {
                        name: name.clone(),
                        format: "t2".to_string(),
                        shape: tensor.shape.clone(),
                        offset: None,
                        nbytes: None,
                        out_features: Some(out_f),
                        in_features: Some(in_f),
                        n_blocks: Some(nb),
                        codes_offset: None,
                        codes_nbytes: None,
                        packed_offset: Some(packed_offset),
                        packed_nbytes: Some(packed_nbytes),
                        scales_offset: Some(scales_offset),
                        scales_nbytes: Some(scales_nbytes),
                    });
                }
            }
        }

        let header = LdetHeader {
            format: "ldet".to_string(),
            version: LDET_VERSION,
            config: self.header.config.clone(),
            tensors: entries,
        };
        let header_bytes = serde_json::to_vec(&header)?;
        let header_len = u32::try_from(header_bytes.len())
            .map_err(|_| LdetError::InvalidFormat("header exceeds u32 length".into()))?;

        if let Some(parent) = path.as_ref().parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let mut out = Vec::with_capacity(12 + header_bytes.len() + payload.len());
        out.extend_from_slice(LDET_MAGIC);
        out.extend_from_slice(&LDET_VERSION.to_le_bytes());
        out.extend_from_slice(&header_len.to_le_bytes());
        out.extend_from_slice(&header_bytes);
        out.extend_from_slice(&payload);
        fs::write(path, out)?;
        Ok(())
    }
}
