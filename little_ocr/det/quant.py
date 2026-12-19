"""Quantization primitives for little-det."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from little_ocr.v2.quant import (
    BLOCK_Q8,
    BLOCK_T2,
    QMAX,
    _PassThrough,
    act_int8_ste,
    round_to_f16,
    ternary_weight_ste,
)

__all__ = [
    "BLOCK_T2",
    "BLOCK_Q8",
    "QMAX",
    "ternary_weight_ste",
    "act_int8_ste",
    "_PassThrough",
    "q8_weight_ste",
    "QuantConv1x1",
]


@torch.no_grad()
def _q8_quantize_dequantize(w: torch.Tensor) -> torch.Tensor:
    """Per-row (or 32-block) symmetric int8 quantize+dequantize with fp16 scale."""
    orig_shape = w.shape
    w2d = w.reshape(orig_shape[0], -1)
    out_c, in_c = w2d.shape
    block_size = BLOCK_Q8 if in_c % BLOCK_Q8 == 0 else in_c
    nb = in_c // block_size

    blocks = w2d.float().reshape(out_c, nb, block_size)
    amax = blocks.abs().amax(dim=-1)
    safe_amax = torch.where(amax > 0, amax, torch.ones_like(amax))
    scales = torch.where(amax > 0, round_to_f16(safe_amax / QMAX), torch.zeros_like(amax))
    safe_scales = torch.where(scales > 0, scales, torch.ones_like(scales))

    q = torch.round(blocks / safe_scales.unsqueeze(-1)).clamp(-QMAX, QMAX)
    q = torch.where(scales.unsqueeze(-1) > 0, q, torch.zeros_like(q))
    deq = (q * scales.unsqueeze(-1)).reshape(orig_shape)
    return deq.to(dtype=w.dtype)


def q8_weight_ste(w: torch.Tensor) -> torch.Tensor:
    """Symmetric int8 weight STE for 2D or 4D weights."""
    return _PassThrough.apply(w, _q8_quantize_dequantize(w))


class QuantConv1x1(nn.Module):
    """1x1 convolution with configurable fp32, q8, or t2 quantization."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        quant_mode: str = "fp32",
        bias: bool = False,
    ) -> None:
        super().__init__()
        if quant_mode not in ("fp32", "q8", "t2"):
            raise ValueError(f"Unsupported quant_mode: {quant_mode!r}")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.quant_mode = quant_mode
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels, 1, 1))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_channels))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in = self.in_channels
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0.0
            nn.init.uniform_(self.bias, -bound, bound)

    @property
    def effective_quant_mode(self) -> str:
        """Actual quantization format used (t2 falls back to q8 when in_channels < 32)."""
        if self.quant_mode == "t2":
            return "t2" if self.in_channels >= 32 else "q8"
        return self.quant_mode

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mode = self.effective_quant_mode
        if mode == "fp32":
            return F.conv2d(x, self.weight, self.bias)
        if mode == "q8":
            return F.conv2d(x, q8_weight_ste(self.weight), self.bias)
        # mode == "t2" (in_channels >= 32)
        x_q = act_int8_ste(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        w2d = self.weight.reshape(self.out_channels, self.in_channels)
        w_q = ternary_weight_ste(w2d).reshape(self.weight.shape)
        return F.conv2d(x_q, w_q, self.bias)
