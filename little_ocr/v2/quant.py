"""Quantization primitives for little-ocr v2.

Matches the C kernels in little-infer/gemm/:
- ``t2`` ternary weights: per output row, 128-element blocks, fp16-rounded
  mean(|w|) scale, codes in {-1, 0, 1} (34 bytes per 128-block).
- Dynamic int8 activations: per token row, symmetric amax / 127.0.
- ``q8`` prototypes: per prototype row, 32-element blocks, symmetric
  amax / 127.0 with fp16 scale (136 bytes per 128-d prototype).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

BLOCK_T2 = 128
BLOCK_Q8 = 32
QMAX = 127.0


class _PassThrough(torch.autograd.Function):
    """Forward returns the quantized tensor; backward is the identity."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, quantized: torch.Tensor) -> torch.Tensor:
        return quantized

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        return grad, None


def round_to_f16(s: torch.Tensor) -> torch.Tensor:
    """Round non-negative float32 values to nearest fp16 (ties to even)."""
    e = torch.floor(torch.log2(s)).clamp_min(-14.0)
    ulp = torch.exp2(e - 10.0)
    return torch.round(s / ulp) * ulp


def _block_count(k: int, block: int = BLOCK_T2) -> int:
    return (k + block - 1) // block


def _block_abs_mean(w: torch.Tensor) -> torch.Tensor:
    """Mean |w| per 128-block of each row. Shape (N, nb), float32."""
    n, k = w.shape
    nb = _block_count(k, BLOCK_T2)
    pad = nb * BLOCK_T2 - k
    wp = F.pad(w, (0, pad)) if pad else w
    acc = torch.float64 if w.device.type == "cpu" else torch.float32
    sums = wp.abs().reshape(n, nb, BLOCK_T2).sum(-1, dtype=acc)
    counts = torch.full((nb,), float(BLOCK_T2), dtype=acc, device=w.device)
    counts[-1] = k - (nb - 1) * BLOCK_T2
    return (sums / counts).to(torch.float32)


@torch.no_grad()
def ternary_quantize(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (codes, scales) matching ``little_t2_quantize``."""
    n, k = w.shape
    nb = _block_count(k, BLOCK_T2)
    pad = nb * BLOCK_T2 - k
    d = round_to_f16(_block_abs_mean(w))
    safe = torch.where(d == 0, torch.ones_like(d), d)
    wp = F.pad(w, (0, pad)) if pad else w
    codes = torch.round(wp.reshape(n, nb, BLOCK_T2) / safe[:, :, None])
    codes = codes.clamp(-1, 1) * (d > 0).to(w.dtype)[:, :, None]
    return codes.reshape(n, nb * BLOCK_T2)[:, :k], d


def ternary_dequantize(codes: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    n, k = codes.shape
    nb = d.shape[1]
    pad = nb * BLOCK_T2 - k
    cp = F.pad(codes, (0, pad)) if pad else codes
    return (cp.reshape(n, nb, BLOCK_T2) * d[:, :, None]).reshape(n, nb * BLOCK_T2)[:, :k]


def ternary_weight_ste(w: torch.Tensor) -> torch.Tensor:
    """Per-row 128-block ternary STE matching ``little_t2_quantize``."""
    codes, d = ternary_quantize(w)
    return _PassThrough.apply(w, ternary_dequantize(codes, d))


@torch.no_grad()
def act_quantize_int8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token symmetric int8 quantization (amax / 127.0)."""
    amax = x.abs().amax(-1, keepdim=True)
    safe = torch.where(amax > 0, amax, torch.ones_like(amax))
    qmax = torch.full_like(amax, QMAX)
    codes = torch.round(x * (qmax / safe)).clamp(-QMAX, QMAX)
    return codes, amax / qmax


def act_int8_ste(x: torch.Tensor) -> torch.Tensor:
    """Per-token dynamic int8 symmetric STE."""
    codes, scale = act_quantize_int8(x)
    return _PassThrough.apply(x, codes * scale)


class QuantLinear(nn.Module):
    """Bias-free linear layer with optional ternary (t2) or q8 weight + int8 activation STE."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        ternary: bool = False,
        quant_mode: str = "t2",
    ):
        super().__init__()
        if quant_mode not in ("t2", "q8"):
            raise ValueError(f"Unsupported quant_mode {quant_mode!r}; expected 't2' or 'q8'")
        self.in_features = in_features
        self.out_features = out_features
        self.ternary = ternary
        self.quant_mode = quant_mode
        self.weight = nn.Parameter(torch.empty(out_features, in_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.ternary:
            return F.linear(x, self.weight)
        w_q = (
            q8_weight_ste(self.weight)
            if self.quant_mode == "q8"
            else ternary_weight_ste(self.weight)
        )
        return F.linear(act_int8_ste(x), w_q)


@torch.no_grad()
def quantize_prototypes_q8(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize [N, D] fp32 prototypes into int8 [N, D] + fp16 scales [N, D // 32].

    Uses 32-element symmetric blocks (amax / 127.0), matching ``little_q8_quantize``
    (136 bytes per 128-d prototype: 128 int8 codes + 4 fp16 scales).
    """
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D prototype weight, got shape {tuple(weight.shape)}")
    n, d = weight.shape
    if d % BLOCK_Q8 != 0:
        raise ValueError(f"Prototype dim {d} must be divisible by BLOCK_Q8={BLOCK_Q8}")
    nb = d // BLOCK_Q8
    blocks = weight.detach().float().reshape(n, nb, BLOCK_Q8)
    amax = blocks.abs().amax(dim=-1)
    scales_f16 = (amax / QMAX).to(torch.float16)
    scales_f32 = scales_f16.float()
    safe = torch.where(scales_f32 > 0, scales_f32, torch.ones_like(scales_f32))
    q = torch.round(blocks / safe.unsqueeze(-1)).clamp(-QMAX, QMAX)
    q = torch.where(scales_f32.unsqueeze(-1) > 0, q, torch.zeros_like(q))
    return q.to(torch.int8).reshape(n, d), scales_f16


def dequantize_prototypes_q8(q_weight: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Reconstruct fp32 [N, D] prototypes from q8 codes and fp16 scales."""
    n, d = q_weight.shape
    nb = scales.shape[1]
    return (
        q_weight.float().reshape(n, nb, BLOCK_Q8) * scales.float().unsqueeze(-1)
    ).reshape(n, d)


def q8_weight_ste(w: torch.Tensor) -> torch.Tensor:
    """Per-row 32-block symmetric int8 STE matching ``little_q8_quantize``."""
    q, scales = quantize_prototypes_q8(w)
    deq = dequantize_prototypes_q8(q, scales).to(device=w.device, dtype=w.dtype)
    return _PassThrough.apply(w, deq)


def q8_prototype_logits(
    emb: torch.Tensor,
    q_weight: torch.Tensor,
    scales: torch.Tensor,
    scale: float = 24.0,
) -> torch.Tensor:
    """Compute scaled cosine logits using q8-quantized prototypes."""
    w = dequantize_prototypes_q8(q_weight, scales).to(device=emb.device, dtype=emb.dtype)
    return F.linear(F.normalize(emb, dim=-1), w) * scale
