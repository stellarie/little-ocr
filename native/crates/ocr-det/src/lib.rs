pub mod ldet;
pub mod postprocess;
pub mod runtime;

pub use ldet::{
    LdetConfig, LdetError, LdetFile, LdetHeader, LdetTensor, LdetTensorEntry, TensorFormat,
    BLOCK_Q8, BLOCK_T2, LDET_MAGIC, LDET_VERSION, QMAX,
};
pub use postprocess::{
    decode_orientation, extract_lines, DetectedLineRegion, ExtractOptions,
};
pub use runtime::{MemoryFootprint, StandaloneDetector};
