use half::f16;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;
use std::fs;
use std::io::Write;
use std::path::Path;

pub const LOCR_MAGIC: &[u8; 4] = b"LOCR";
pub const LOCR_VERSION: u32 = 1;
pub const Q8PK_MAGIC: &[u8; 4] = b"Q8PK";
pub const Q8PK_VERSION: u32 = 1;

pub const BLOCK_T2: usize = 128;
pub const BLOCK_Q8: usize = 32;
pub const QMAX: f32 = 127.0;

#[inline]
pub fn block_count(k: usize, block: usize) -> usize {
    k.div_ceil(block)
}

#[derive(Debug)]
pub enum FormatError {
    Io(std::io::Error),
    Json(serde_json::Error),
    InvalidFormat(String),
}

impl fmt::Display for FormatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FormatError::Io(e) => write!(f, "IO error: {e}"),
            FormatError::Json(e) => write!(f, "JSON error: {e}"),
            FormatError::InvalidFormat(msg) => write!(f, "Invalid format: {msg}"),
        }
    }
}

impl std::error::Error for FormatError {}

impl From<std::io::Error> for FormatError {
    fn from(e: std::io::Error) -> Self {
        FormatError::Io(e)
    }
}

impl From<serde_json::Error> for FormatError {
    fn from(e: serde_json::Error) -> Self {
        FormatError::Json(e)
    }
}

fn default_quant_mode() -> String {
    "t2".to_string()
}

fn default_cos_scale() -> f32 {
    24.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LocrConfig {
    pub img_size: usize,
    pub patch_size: usize,
    pub stride: usize,
    pub padding: usize,
    pub hidden: usize,
    pub n_heads: usize,
    pub n_layers: usize,
    pub ffn: usize,
    pub embed_dim: usize,
    pub eps: f32,
    pub ternary: bool,
    #[serde(default = "default_quant_mode")]
    pub quant_mode: String,
    pub final_cls_only: bool,
    #[serde(default = "default_cos_scale")]
    pub cos_scale: f32,
    #[serde(flatten)]
    pub extra: BTreeMap<String, serde_json::Value>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum LocrTensor {
    Fp32 {
        shape: Vec<usize>,
        data: Vec<f32>,
    },
    T2 {
        out_features: usize,
        in_features: usize,
        n_blocks: usize,
        packed: Vec<u8>,
        scales: Vec<u16>,
    },
    Q8 {
        out_features: usize,
        in_features: usize,
        n_blocks: usize,
        wq: Vec<i8>,
        scales: Vec<u16>,
    },
}

#[derive(Debug, Serialize, Deserialize)]
struct LocrHeaderJson {
    format: String,
    version: u32,
    config: LocrConfig,
    tensors: Vec<LocrTensorEntryJson>,
}

#[derive(Debug, Serialize, Deserialize)]
struct LocrTensorEntryJson {
    name: String,
    format: String,
    shape: Vec<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    offset: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    nbytes: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    out_features: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    in_features: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    n_blocks: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    packed_offset: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    packed_nbytes: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    scales_offset: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    scales_nbytes: Option<usize>,
}

#[derive(Debug, Clone)]
pub struct LocrFile {
    pub config: LocrConfig,
    pub tensors: BTreeMap<String, LocrTensor>,
}

impl LocrFile {
    pub fn load(path: impl AsRef<Path>) -> Result<Self, FormatError> {
        let raw = fs::read(path.as_ref())?;
        if raw.len() < 12 || &raw[..4] != LOCR_MAGIC {
            return Err(FormatError::InvalidFormat(format!(
                "Invalid .locr file magic in {}",
                path.as_ref().display()
            )));
        }
        let version = u32::from_le_bytes(raw[4..8].try_into().unwrap());
        let header_len = u32::from_le_bytes(raw[8..12].try_into().unwrap()) as usize;
        if version != LOCR_VERSION {
            return Err(FormatError::InvalidFormat(format!(
                "Unsupported .locr version {version}"
            )));
        }
        let header_end = 12usize
            .checked_add(header_len)
            .ok_or_else(|| FormatError::InvalidFormat("Header length overflow".into()))?;
        if header_end > raw.len() {
            return Err(FormatError::InvalidFormat(
                "Header extends past end of file".into(),
            ));
        }

        let header: LocrHeaderJson = serde_json::from_slice(&raw[12..header_end])?;
        let payload = &raw[header_end..];
        let mut tensors = BTreeMap::new();

        for entry in header.tensors {
            match entry.format.as_str() {
                "fp32" => {
                    let off = entry.offset.ok_or_else(|| {
                        FormatError::InvalidFormat(format!("Missing offset for {}", entry.name))
                    })?;
                    let nb = entry.nbytes.ok_or_else(|| {
                        FormatError::InvalidFormat(format!("Missing nbytes for {}", entry.name))
                    })?;
                    if off + nb > payload.len() || nb % 4 != 0 {
                        return Err(FormatError::InvalidFormat(format!(
                            "Invalid fp32 slice for {}",
                            entry.name
                        )));
                    }
                    let slice = &payload[off..off + nb];
                    let mut data = Vec::with_capacity(nb / 4);
                    for chunk in slice.chunks_exact(4) {
                        data.push(f32::from_le_bytes(chunk.try_into().unwrap()));
                    }
                    tensors.insert(
                        entry.name,
                        LocrTensor::Fp32 {
                            shape: entry.shape,
                            data,
                        },
                    );
                }
                "t2" => {
                    let p_off = entry.packed_offset.ok_or_else(|| {
                        FormatError::InvalidFormat(format!(
                            "Missing packed_offset for {}",
                            entry.name
                        ))
                    })?;
                    let p_nb = entry.packed_nbytes.ok_or_else(|| {
                        FormatError::InvalidFormat(format!(
                            "Missing packed_nbytes for {}",
                            entry.name
                        ))
                    })?;
                    let s_off = entry.scales_offset.ok_or_else(|| {
                        FormatError::InvalidFormat(format!(
                            "Missing scales_offset for {}",
                            entry.name
                        ))
                    })?;
                    let s_nb = entry.scales_nbytes.ok_or_else(|| {
                        FormatError::InvalidFormat(format!(
                            "Missing scales_nbytes for {}",
                            entry.name
                        ))
                    })?;
                    let out_features = entry.out_features.ok_or_else(|| {
                        FormatError::InvalidFormat(format!(
                            "Missing out_features for {}",
                            entry.name
                        ))
                    })?;
                    let in_features = entry.in_features.ok_or_else(|| {
                        FormatError::InvalidFormat(format!(
                            "Missing in_features for {}",
                            entry.name
                        ))
                    })?;
                    let n_blocks = entry.n_blocks.ok_or_else(|| {
                        FormatError::InvalidFormat(format!("Missing n_blocks for {}", entry.name))
                    })?;
                    if p_off + p_nb > payload.len()
                        || s_off + s_nb > payload.len()
                        || s_nb != out_features * n_blocks * 2
                    {
                        return Err(FormatError::InvalidFormat(format!(
                            "Invalid t2 slice for {}",
                            entry.name
                        )));
                    }
                    let packed = payload[p_off..p_off + p_nb].to_vec();
                    let scales_raw = &payload[s_off..s_off + s_nb];
                    let mut scales = Vec::with_capacity(out_features * n_blocks);
                    for chunk in scales_raw.chunks_exact(2) {
                        scales.push(u16::from_le_bytes(chunk.try_into().unwrap()));
                    }
                    tensors.insert(
                        entry.name,
                        LocrTensor::T2 {
                            out_features,
                            in_features,
                            n_blocks,
                            packed,
                            scales,
                        },
                    );
                }
                "q8" => {
                    let p_off = entry.packed_offset.ok_or_else(|| {
                        FormatError::InvalidFormat(format!(
                            "Missing packed_offset for {}",
                            entry.name
                        ))
                    })?;
                    let p_nb = entry.packed_nbytes.ok_or_else(|| {
                        FormatError::InvalidFormat(format!(
                            "Missing packed_nbytes for {}",
                            entry.name
                        ))
                    })?;
                    let s_off = entry.scales_offset.ok_or_else(|| {
                        FormatError::InvalidFormat(format!(
                            "Missing scales_offset for {}",
                            entry.name
                        ))
                    })?;
                    let s_nb = entry.scales_nbytes.ok_or_else(|| {
                        FormatError::InvalidFormat(format!(
                            "Missing scales_nbytes for {}",
                            entry.name
                        ))
                    })?;
                    let out_features = entry.out_features.ok_or_else(|| {
                        FormatError::InvalidFormat(format!(
                            "Missing out_features for {}",
                            entry.name
                        ))
                    })?;
                    let in_features = entry.in_features.ok_or_else(|| {
                        FormatError::InvalidFormat(format!(
                            "Missing in_features for {}",
                            entry.name
                        ))
                    })?;
                    let n_blocks = entry.n_blocks.ok_or_else(|| {
                        FormatError::InvalidFormat(format!("Missing n_blocks for {}", entry.name))
                    })?;
                    if p_off + p_nb > payload.len()
                        || s_off + s_nb > payload.len()
                        || p_nb != out_features * in_features
                        || s_nb != out_features * n_blocks * 2
                    {
                        return Err(FormatError::InvalidFormat(format!(
                            "Invalid q8 slice for {}",
                            entry.name
                        )));
                    }
                    let wq: Vec<i8> = payload[p_off..p_off + p_nb]
                        .iter()
                        .map(|&b| b as i8)
                        .collect();
                    let scales_raw = &payload[s_off..s_off + s_nb];
                    let mut scales = Vec::with_capacity(out_features * n_blocks);
                    for chunk in scales_raw.chunks_exact(2) {
                        scales.push(u16::from_le_bytes(chunk.try_into().unwrap()));
                    }
                    tensors.insert(
                        entry.name,
                        LocrTensor::Q8 {
                            out_features,
                            in_features,
                            n_blocks,
                            wq,
                            scales,
                        },
                    );
                }
                other => {
                    return Err(FormatError::InvalidFormat(format!(
                        "Unknown tensor format {other:?} for {}",
                        entry.name
                    )));
                }
            }
        }

        Ok(Self {
            config: header.config,
            tensors,
        })
    }

    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), FormatError> {
        let mut payload: Vec<u8> = Vec::new();
        let mut tensor_entries: Vec<LocrTensorEntryJson> = Vec::with_capacity(self.tensors.len());

        for (name, tensor) in &self.tensors {
            match tensor {
                LocrTensor::Fp32 { shape, data } => {
                    let offset = payload.len();
                    let nbytes = data.len() * 4;
                    payload.reserve(nbytes);
                    for &v in data {
                        payload.extend_from_slice(&v.to_le_bytes());
                    }
                    tensor_entries.push(LocrTensorEntryJson {
                        name: name.clone(),
                        format: "fp32".to_string(),
                        shape: shape.clone(),
                        offset: Some(offset),
                        nbytes: Some(nbytes),
                        out_features: None,
                        in_features: None,
                        n_blocks: None,
                        packed_offset: None,
                        packed_nbytes: None,
                        scales_offset: None,
                        scales_nbytes: None,
                    });
                }
                LocrTensor::T2 {
                    out_features,
                    in_features,
                    n_blocks,
                    packed,
                    scales,
                } => {
                    let packed_offset = payload.len();
                    let packed_nbytes = packed.len();
                    payload.extend_from_slice(packed);
                    let scales_offset = payload.len();
                    let scales_nbytes = scales.len() * 2;
                    payload.reserve(scales_nbytes);
                    for &s in scales {
                        payload.extend_from_slice(&s.to_le_bytes());
                    }
                    tensor_entries.push(LocrTensorEntryJson {
                        name: name.clone(),
                        format: "t2".to_string(),
                        shape: vec![*out_features, *in_features],
                        offset: None,
                        nbytes: None,
                        out_features: Some(*out_features),
                        in_features: Some(*in_features),
                        n_blocks: Some(*n_blocks),
                        packed_offset: Some(packed_offset),
                        packed_nbytes: Some(packed_nbytes),
                        scales_offset: Some(scales_offset),
                        scales_nbytes: Some(scales_nbytes),
                    });
                }
                LocrTensor::Q8 {
                    out_features,
                    in_features,
                    n_blocks,
                    wq,
                    scales,
                } => {
                    let packed_offset = payload.len();
                    let packed_nbytes = wq.len();
                    payload.reserve(packed_nbytes + scales.len() * 2);
                    for &v in wq {
                        payload.push(v as u8);
                    }
                    let scales_offset = payload.len();
                    let scales_nbytes = scales.len() * 2;
                    for &s in scales {
                        payload.extend_from_slice(&s.to_le_bytes());
                    }
                    tensor_entries.push(LocrTensorEntryJson {
                        name: name.clone(),
                        format: "q8".to_string(),
                        shape: vec![*out_features, *in_features],
                        offset: None,
                        nbytes: None,
                        out_features: Some(*out_features),
                        in_features: Some(*in_features),
                        n_blocks: Some(*n_blocks),
                        packed_offset: Some(packed_offset),
                        packed_nbytes: Some(packed_nbytes),
                        scales_offset: Some(scales_offset),
                        scales_nbytes: Some(scales_nbytes),
                    });
                }
            }
        }

        let header = LocrHeaderJson {
            format: "locr".to_string(),
            version: LOCR_VERSION,
            config: self.config.clone(),
            tensors: tensor_entries,
        };
        let header_bytes = serde_json::to_vec(&header)?;
        if let Some(parent) = path.as_ref().parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let mut f = fs::File::create(path.as_ref())?;
        f.write_all(LOCR_MAGIC)?;
        f.write_all(&LOCR_VERSION.to_le_bytes())?;
        f.write_all(&(header_bytes.len() as u32).to_le_bytes())?;
        f.write_all(&header_bytes)?;
        f.write_all(&payload)?;
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Q8PackEntry {
    pub prototype_id: usize,
    pub character_id: i64,
    #[serde(rename = "char")]
    pub ch: String,
    pub script_id: String,
}

#[derive(Debug, Serialize, Deserialize)]
struct Q8PackHeaderJson {
    format: String,
    version: u32,
    pack_name: String,
    embed_dim: usize,
    n_prototypes: usize,
    #[serde(default = "default_cos_scale")]
    cos_scale: f32,
    #[serde(default = "default_block_size")]
    block_size: usize,
    #[serde(default)]
    bytes_per_prototype: usize,
    entries: Vec<Q8PackEntry>,
}

fn default_block_size() -> usize {
    BLOCK_Q8
}

#[derive(Debug, Clone, PartialEq)]
pub struct Q8PackFile {
    pub pack_name: String,
    pub embed_dim: usize,
    pub n_prototypes: usize,
    pub cos_scale: f32,
    pub block_size: usize,
    pub entries: Vec<Q8PackEntry>,
    pub wq: Vec<i8>,
    pub ws: Vec<u16>,
}

impl Q8PackFile {
    pub fn load(path: impl AsRef<Path>) -> Result<Self, FormatError> {
        let raw = fs::read(path.as_ref())?;
        if raw.len() < 12 || &raw[..4] != Q8PK_MAGIC {
            return Err(FormatError::InvalidFormat(format!(
                "Invalid .q8pack file magic in {}",
                path.as_ref().display()
            )));
        }
        let version = u32::from_le_bytes(raw[4..8].try_into().unwrap());
        let header_len = u32::from_le_bytes(raw[8..12].try_into().unwrap()) as usize;
        if version != Q8PK_VERSION {
            return Err(FormatError::InvalidFormat(format!(
                "Unsupported .q8pack version {version}"
            )));
        }
        let header_end = 12usize
            .checked_add(header_len)
            .ok_or_else(|| FormatError::InvalidFormat("Header length overflow".into()))?;
        if header_end > raw.len() {
            return Err(FormatError::InvalidFormat(
                "Header extends past end of file".into(),
            ));
        }

        let header: Q8PackHeaderJson = serde_json::from_slice(&raw[12..header_end])?;
        let payload = &raw[header_end..];
        if header.embed_dim % BLOCK_Q8 != 0 {
            return Err(FormatError::InvalidFormat(format!(
                "embed_dim {} must be divisible by BLOCK_Q8={BLOCK_Q8}",
                header.embed_dim
            )));
        }
        let n_blocks = header.embed_dim / BLOCK_Q8;
        let wq_nbytes = header.n_prototypes * header.embed_dim;
        let ws_nbytes = header.n_prototypes * n_blocks * 2;
        if payload.len() != wq_nbytes + ws_nbytes {
            return Err(FormatError::InvalidFormat(format!(
                "Expected {} payload bytes, got {}",
                wq_nbytes + ws_nbytes,
                payload.len()
            )));
        }

        let wq: Vec<i8> = payload[..wq_nbytes].iter().map(|&b| b as i8).collect();
        let mut ws = Vec::with_capacity(header.n_prototypes * n_blocks);
        for chunk in payload[wq_nbytes..].chunks_exact(2) {
            ws.push(u16::from_le_bytes(chunk.try_into().unwrap()));
        }

        Ok(Self {
            pack_name: header.pack_name,
            embed_dim: header.embed_dim,
            n_prototypes: header.n_prototypes,
            cos_scale: header.cos_scale,
            block_size: header.block_size,
            entries: header.entries,
            wq,
            ws,
        })
    }

    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), FormatError> {
        if self.embed_dim % BLOCK_Q8 != 0 {
            return Err(FormatError::InvalidFormat(format!(
                "embed_dim {} must be divisible by BLOCK_Q8={BLOCK_Q8}",
                self.embed_dim
            )));
        }
        let n_blocks = self.embed_dim / BLOCK_Q8;
        if self.wq.len() != self.n_prototypes * self.embed_dim {
            return Err(FormatError::InvalidFormat("wq length mismatch".into()));
        }
        if self.ws.len() != self.n_prototypes * n_blocks {
            return Err(FormatError::InvalidFormat("ws length mismatch".into()));
        }
        let bytes_per_prototype = self.embed_dim + n_blocks * 2;
        let header = Q8PackHeaderJson {
            format: "q8pack".to_string(),
            version: Q8PK_VERSION,
            pack_name: self.pack_name.clone(),
            embed_dim: self.embed_dim,
            n_prototypes: self.n_prototypes,
            cos_scale: self.cos_scale,
            block_size: self.block_size,
            bytes_per_prototype,
            entries: self.entries.clone(),
        };
        let header_bytes = serde_json::to_vec(&header)?;
        if let Some(parent) = path.as_ref().parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let mut f = fs::File::create(path.as_ref())?;
        f.write_all(Q8PK_MAGIC)?;
        f.write_all(&Q8PK_VERSION.to_le_bytes())?;
        f.write_all(&(header_bytes.len() as u32).to_le_bytes())?;
        f.write_all(&header_bytes)?;

        let wq_u8: Vec<u8> = self.wq.iter().map(|&v| v as u8).collect();
        f.write_all(&wq_u8)?;
        let mut ws_raw = Vec::with_capacity(self.ws.len() * 2);
        for &s in &self.ws {
            ws_raw.extend_from_slice(&s.to_le_bytes());
        }
        f.write_all(&ws_raw)?;
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegistryEntry {
    pub character_id: i64,
    pub ch: String,
    pub script_id: String,
}

#[derive(Debug, Default, Clone)]
pub struct TaxonomyRegistry {
    entries: Vec<RegistryEntry>,
    char_to_id: HashMap<String, i64>,
    used_char_ids: HashSet<i64>,
    next_char_id: i64,
}

impl TaxonomyRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_pack(&mut self, pack: &Q8PackFile) {
        self.entries.reserve(pack.entries.len());
        for item in &pack.entries {
            let cid = if let Some(&existing) = self.char_to_id.get(&item.ch) {
                existing
            } else {
                let assigned =
                    if item.character_id >= 0 && !self.used_char_ids.contains(&item.character_id) {
                        item.character_id
                    } else {
                        while self.used_char_ids.contains(&self.next_char_id) {
                            self.next_char_id += 1;
                        }
                        self.next_char_id
                    };
                self.char_to_id.insert(item.ch.clone(), assigned);
                self.used_char_ids.insert(assigned);
                if assigned + 1 > self.next_char_id {
                    self.next_char_id = assigned + 1;
                }
                assigned
            };
            self.entries.push(RegistryEntry {
                character_id: cid,
                ch: item.ch.clone(),
                script_id: item.script_id.clone(),
            });
        }
    }

    pub fn entries(&self) -> &[RegistryEntry] {
        &self.entries
    }

    pub fn is_unique_chars(&self) -> bool {
        self.used_char_ids.len() == self.entries.len()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Pack a row-major `[out_features, in_features]` fp32 matrix into little-infer t2 format.
pub fn pack_t2_matrix(w: &[f32], out_features: usize, in_features: usize) -> (Vec<u8>, Vec<u16>) {
    assert_eq!(w.len(), out_features * in_features);
    let nb = block_count(in_features, BLOCK_T2);
    let mut packed = vec![0u8; out_features * nb * 32];
    let mut scales = vec![0u16; out_features * nb];

    for row in 0..out_features {
        let w_row = &w[row * in_features..(row + 1) * in_features];
        for b in 0..nb {
            let start = b * BLOCK_T2;
            let count = (in_features - start).min(BLOCK_T2);
            let mut sum = 0.0f64;
            for j in 0..count {
                sum += (w_row[start + j] as f64).abs();
            }
            let abs_mean = (sum / count as f64) as f32;
            let scale_f16 = f16::from_f32(abs_mean);
            let scale_f32 = scale_f16.to_f32();
            scales[row * nb + b] = scale_f16.to_bits();

            let mut codes = [1u8; BLOCK_T2]; // 0 weight -> code 1
            if scale_f32 > 0.0 {
                for j in 0..count {
                    let c = (w_row[start + j] / scale_f32)
                        .round_ties_even()
                        .clamp(-1.0, 1.0) as i8;
                    codes[j] = (c + 1) as u8;
                }
            }
            let p_base = (row * nb + b) * 32;
            for j in 0..32 {
                packed[p_base + j] = codes[j]
                    | (codes[j + 32] << 2)
                    | (codes[j + 64] << 4)
                    | (codes[j + 96] << 6);
            }
        }
    }
    (packed, scales)
}

/// Unpack little-infer t2 bytes + fp16 scales back to row-major fp32 `[out_features, in_features]`.
pub fn unpack_t2_matrix(
    packed: &[u8],
    scales: &[u16],
    out_features: usize,
    in_features: usize,
) -> Vec<f32> {
    let nb = block_count(in_features, BLOCK_T2);
    assert_eq!(packed.len(), out_features * nb * 32);
    assert_eq!(scales.len(), out_features * nb);
    let mut out = vec![0.0f32; out_features * in_features];

    for row in 0..out_features {
        let out_row = &mut out[row * in_features..(row + 1) * in_features];
        for b in 0..nb {
            let scale = f16::from_bits(scales[row * nb + b]).to_f32();
            let p_base = (row * nb + b) * 32;
            let col_base = b * BLOCK_T2;
            for j in 0..32 {
                let byte = packed[p_base + j];
                let c0 = ((byte & 0x03) as i8 - 1) as f32 * scale;
                let c1 = (((byte >> 2) & 0x03) as i8 - 1) as f32 * scale;
                let c2 = (((byte >> 4) & 0x03) as i8 - 1) as f32 * scale;
                let c3 = (((byte >> 6) & 0x03) as i8 - 1) as f32 * scale;
                if col_base + j < in_features {
                    out_row[col_base + j] = c0;
                }
                if col_base + j + 32 < in_features {
                    out_row[col_base + j + 32] = c1;
                }
                if col_base + j + 64 < in_features {
                    out_row[col_base + j + 64] = c2;
                }
                if col_base + j + 96 < in_features {
                    out_row[col_base + j + 96] = c3;
                }
            }
        }
    }
    out
}

/// Quantize a row-major `[n, d]` fp32 matrix into int8 + fp16 scales (block size 32).
pub fn quantize_q8_matrix(w: &[f32], n: usize, d: usize) -> (Vec<i8>, Vec<u16>) {
    assert_eq!(w.len(), n * d);
    assert_eq!(d % BLOCK_Q8, 0);
    let nb = d / BLOCK_Q8;
    let mut wq = vec![0i8; n * d];
    let mut ws = vec![0u16; n * nb];

    for row in 0..n {
        for b in 0..nb {
            let base = row * d + b * BLOCK_Q8;
            let mut amax = 0.0f32;
            for j in 0..BLOCK_Q8 {
                amax = amax.max(w[base + j].abs());
            }
            let scale_f16 = f16::from_f32(amax / QMAX);
            let scale_f32 = scale_f16.to_f32();
            ws[row * nb + b] = scale_f16.to_bits();
            if scale_f32 > 0.0 {
                for j in 0..BLOCK_Q8 {
                    wq[base + j] = (w[base + j] / scale_f32)
                        .round_ties_even()
                        .clamp(-QMAX, QMAX) as i8;
                }
            }
        }
    }
    (wq, ws)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_locr_all_tensor_formats() {
        let cfg = LocrConfig {
            img_size: 32,
            patch_size: 6,
            stride: 4,
            padding: 1,
            hidden: 64,
            n_heads: 4,
            n_layers: 1,
            ffn: 128,
            embed_dim: 64,
            eps: 1e-6,
            ternary: true,
            quant_mode: "t2".to_string(),
            final_cls_only: true,
            cos_scale: 24.0,
            extra: BTreeMap::new(),
        };
        let w_t2: Vec<f32> = (0..4 * 130).map(|i| ((i % 7) as f32 - 3.0) * 0.25).collect();
        let (packed, scales_t2) = pack_t2_matrix(&w_t2, 4, 130);
        let w_q8: Vec<f32> = (0..4 * 64).map(|i| ((i % 11) as f32 - 5.0) * 0.1).collect();
        let (wq, scales_q8) = quantize_q8_matrix(&w_q8, 4, 64);

        let mut tensors = BTreeMap::new();
        tensors.insert(
            "norm.weight".to_string(),
            LocrTensor::Fp32 {
                shape: vec![64],
                data: vec![1.0; 64],
            },
        );
        tensors.insert(
            "blocks.0.attn.out.weight".to_string(),
            LocrTensor::T2 {
                out_features: 4,
                in_features: 130,
                n_blocks: block_count(130, BLOCK_T2),
                packed,
                scales: scales_t2,
            },
        );
        tensors.insert(
            "blocks.0.mlp.down.weight".to_string(),
            LocrTensor::Q8 {
                out_features: 4,
                in_features: 64,
                n_blocks: 2,
                wq,
                scales: scales_q8,
            },
        );

        let locr = LocrFile {
            config: cfg,
            tensors,
        };
        let tmp = std::env::temp_dir().join("ocr_formats_test_roundtrip.locr");
        locr.save(&tmp).unwrap();
        let loaded = LocrFile::load(&tmp).unwrap();
        let _ = fs::remove_file(&tmp);

        assert_eq!(loaded.config.hidden, 64);
        assert_eq!(loaded.tensors, locr.tensors);
    }

    #[test]
    fn roundtrip_q8pack_and_registry_dedup() {
        let w: Vec<f32> = (0..2 * 32).map(|i| ((i % 5) as f32 - 2.0) * 0.2).collect();
        let (wq, ws) = quantize_q8_matrix(&w, 2, 32);
        let pack1 = Q8PackFile {
            pack_name: "p1".to_string(),
            embed_dim: 32,
            n_prototypes: 2,
            cos_scale: 24.0,
            block_size: BLOCK_Q8,
            entries: vec![
                Q8PackEntry {
                    prototype_id: 0,
                    character_id: 65,
                    ch: "A".to_string(),
                    script_id: "latin".to_string(),
                },
                Q8PackEntry {
                    prototype_id: 1,
                    character_id: 66,
                    ch: "B".to_string(),
                    script_id: "latin".to_string(),
                },
            ],
            wq: wq.clone(),
            ws: ws.clone(),
        };
        let tmp = std::env::temp_dir().join("ocr_formats_test_roundtrip.q8pack");
        pack1.save(&tmp).unwrap();
        let loaded = Q8PackFile::load(&tmp).unwrap();
        let _ = fs::remove_file(&tmp);
        assert_eq!(loaded, pack1);

        // Second pack overlaps "A" and collides preferred id 66 with "C"
        let pack2 = Q8PackFile {
            pack_name: "p2".to_string(),
            embed_dim: 32,
            n_prototypes: 2,
            cos_scale: 24.0,
            block_size: BLOCK_Q8,
            entries: vec![
                Q8PackEntry {
                    prototype_id: 0,
                    character_id: 999,
                    ch: "A".to_string(),
                    script_id: "latin".to_string(),
                },
                Q8PackEntry {
                    prototype_id: 1,
                    character_id: 66,
                    ch: "C".to_string(),
                    script_id: "latin".to_string(),
                },
            ],
            wq,
            ws,
        };
        let mut reg = TaxonomyRegistry::new();
        reg.add_pack(&pack1);
        assert!(reg.is_unique_chars());
        reg.add_pack(&pack2);
        assert!(!reg.is_unique_chars());
        assert_eq!(reg.len(), 4);
        assert_eq!(reg.entries()[2].character_id, 65); // deduplicated "A"
        assert_eq!(reg.entries()[3].character_id, 67); // reassigned "C"
    }
}
