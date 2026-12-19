"""Configuration for little-det text detector."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class DetConfig:
    """Architecture and quantization configuration for LittleDet."""

    in_channels: int = 3
    stem_channels: int = 24
    stage_channels: tuple[int, int, int] = (24, 48, 64)
    stage_blocks: tuple[int, int, int] = (2, 2, 2)
    expand_ratio: int = 2
    fpn_channels: int = 24
    out_stride: int = 2
    out_channels: int = 4
    quant_mode: str = "fp32"
    eps: float = 1e-6

    def __post_init__(self) -> None:
        if self.out_stride not in (2, 4):
            raise ValueError(f"out_stride must be 2 or 4, got {self.out_stride}")
        if self.quant_mode not in ("fp32", "q8", "t2"):
            raise ValueError(
                f"quant_mode must be 'fp32', 'q8', or 't2', got {self.quant_mode!r}"
            )
        if len(self.stage_channels) != 3:
            raise ValueError(
                f"stage_channels must have length 3, got {len(self.stage_channels)}"
            )
        if len(self.stage_blocks) != 3:
            raise ValueError(
                f"stage_blocks must have length 3, got {len(self.stage_blocks)}"
            )

    @classmethod
    def nano(cls, quant_mode: str = "q8", **kwargs: Any) -> "DetConfig":
        """Compact nano detector preset (default q8 weights)."""
        return cls(quant_mode=quant_mode, **kwargs)

    @classmethod
    def nano_t2(cls, **kwargs: Any) -> "DetConfig":
        """Compact nano detector preset with ternary (t2) 1x1 convs."""
        return cls(quant_mode="t2", **kwargs)

    def dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "in_channels": self.in_channels,
            "stem_channels": self.stem_channels,
            "stage_channels": list(self.stage_channels),
            "stage_blocks": list(self.stage_blocks),
            "expand_ratio": self.expand_ratio,
            "fpn_channels": self.fpn_channels,
            "out_stride": self.out_stride,
            "out_channels": self.out_channels,
            "quant_mode": self.quant_mode,
            "eps": self.eps,
        }
