"""little-ocr v2 package."""
from .model import CosFaceHead, RecogniserV2, V2Config
from .quant import (
    dequantize_prototypes_q8,
    q8_prototype_logits,
    quantize_prototypes_q8,
)

__all__ = [
    "V2Config",
    "RecogniserV2",
    "CosFaceHead",
    "quantize_prototypes_q8",
    "dequantize_prototypes_q8",
    "q8_prototype_logits",
]
