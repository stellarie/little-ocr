"""little-det: lightweight text detector for little-ocr."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .config import DetConfig
from .export import (
    LDET_MAGIC,
    LDET_VERSION,
    export_ldet,
    load_ldet,
    pack_q8_matrix,
    unpack_q8_matrix,
)

if TYPE_CHECKING:
    from .model import DwSepBlock, LittleDet, RMSNorm2d
    from .quant import QuantConv1x1, q8_weight_ste

__all__ = [
    "DetConfig",
    "LittleDet",
    "RMSNorm2d",
    "DwSepBlock",
    "QuantConv1x1",
    "q8_weight_ste",
    "LDET_MAGIC",
    "LDET_VERSION",
    "pack_q8_matrix",
    "unpack_q8_matrix",
    "export_ldet",
    "load_ldet",
]

_LAZY_MODEL = {"LittleDet", "RMSNorm2d", "DwSepBlock"}
_LAZY_QUANT = {"QuantConv1x1", "q8_weight_ste"}


def __getattr__(name: str) -> Any:
    if name in _LAZY_MODEL:
        from . import model

        return getattr(model, name)
    if name in _LAZY_QUANT:
        from . import quant

        return getattr(quant, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
