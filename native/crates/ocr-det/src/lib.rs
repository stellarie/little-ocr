pub mod e2e_bench;
pub mod ldet;
pub mod postprocess;
pub mod runtime;
pub mod train;

pub use ldet::{
    LdetConfig, LdetError, LdetFile, LdetHeader, LdetTensor, LdetTensorEntry, TensorFormat,
    BLOCK_Q8, BLOCK_T2, LDET_MAGIC, LDET_VERSION, QMAX,
};
pub use postprocess::{
    box_iou, crop_polygon_masked_gray, decode_orientation, dedup_contained_boxes, extract_lines,
    nms_boxes, stitch_split_lines, unclip_box, DetectedLineRegion, ExtractOptions,
};
pub use runtime::{
    find_closest_aspect_ratio, merge_tiled_regions, MemoryFootprint, StandaloneDetector,
};
