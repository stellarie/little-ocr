"""little-ocr v2: Nano/Base overlapping-patch ViT with final-block CLS opt & CosFace."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .quant import (
    BLOCK_Q8,
    BLOCK_T2,
    QuantLinear,
    act_int8_ste,
    q8_weight_ste,
    ternary_weight_ste,
)


@dataclass(frozen=True)
class V2Config:
    img_size: int = 32
    patch_size: int = 6
    stride: int = 4
    padding: int = 1
    hidden: int = 128
    n_heads: int = 4
    n_layers: int = 4
    ffn: int = 256
    embed_dim: int = 128
    n_prototypes: int = 10000
    cos_scale: float = 24.0
    eps: float = 1e-6
    ternary: bool = False
    quant_mode: str = "t2"
    final_cls_only: bool = True

    @classmethod
    def nano(cls, n_prototypes: int = 10000, ternary: bool = False, **kwargs) -> "V2Config":
        defaults = dict(
            img_size=32,
            patch_size=6,
            stride=4,
            padding=1,
            hidden=128,
            n_heads=4,
            n_layers=4,
            ffn=256,
            embed_dim=128,
            n_prototypes=n_prototypes,
            cos_scale=24.0,
            ternary=ternary,
            final_cls_only=True,
        )
        defaults.update(kwargs)
        return cls(**defaults)

    @classmethod
    def nano_wide(cls, n_prototypes: int = 10000, ternary: bool = False, **kwargs) -> "V2Config":
        defaults = dict(
            img_size=32,
            patch_size=6,
            stride=4,
            padding=1,
            hidden=192,
            n_heads=6,
            n_layers=4,
            ffn=384,
            embed_dim=128,
            n_prototypes=n_prototypes,
            cos_scale=24.0,
            ternary=ternary,
            final_cls_only=True,
        )
        defaults.update(kwargs)
        return cls(**defaults)

    @classmethod
    def base(cls, n_prototypes: int = 10000, ternary: bool = False, **kwargs) -> "V2Config":
        defaults = dict(
            img_size=32,
            patch_size=6,
            stride=4,
            padding=1,
            hidden=256,
            n_heads=8,
            n_layers=4,
            ffn=512,
            embed_dim=128,
            n_prototypes=n_prototypes,
            cos_scale=24.0,
            ternary=ternary,
            final_cls_only=True,
        )
        defaults.update(kwargs)
        return cls(**defaults)

    @property
    def grid_size(self) -> int:
        return (self.img_size + 2 * self.padding - self.patch_size) // self.stride + 1

    @property
    def n_patches(self) -> int:
        return self.grid_size * self.grid_size

    @property
    def n_tokens(self) -> int:
        return self.n_patches + 1

    def dict(self) -> dict:
        return asdict(self)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = x.pow(2).mean(-1, keepdim=True)
        return x * torch.rsqrt(var + self.eps) * self.weight


class Attention(nn.Module):
    def __init__(self, cfg: V2Config):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.hidden // cfg.n_heads
        self.qkv = QuantLinear(
            cfg.hidden, 3 * cfg.hidden, ternary=cfg.ternary, quant_mode=cfg.quant_mode
        )
        self.out = QuantLinear(
            cfg.hidden, cfg.hidden, ternary=cfg.ternary, quant_mode=cfg.quant_mode
        )

    def forward(self, x: torch.Tensor, cls_only: bool = False) -> torch.Tensor:
        b, t, h = x.shape
        if cls_only:
            q_w = self.qkv.weight[:h]
            kv_w = self.qkv.weight[h:]
            if self.qkv.ternary:
                w_ste = q8_weight_ste if self.qkv.quant_mode == "q8" else ternary_weight_ste
                q = F.linear(act_int8_ste(x[:, :1]), w_ste(q_w))
                kv = F.linear(act_int8_ste(x), w_ste(kv_w))
            else:
                q = F.linear(x[:, :1], q_w)
                kv = F.linear(x, kv_w)
            k, v = kv.split(h, -1)
            q = q.view(b, 1, self.n_heads, self.head_dim).transpose(1, 2)
            k = k.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
            v = v.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
            y = F.scaled_dot_product_attention(q, k, v, is_causal=False)
            return self.out(y.transpose(1, 2).reshape(b, 1, h))

        q, k, v = self.qkv(x).split(h, -1)
        q = q.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        return self.out(y.transpose(1, 2).reshape(b, t, h))


class SwiGLU(nn.Module):
    def __init__(self, cfg: V2Config):
        super().__init__()
        self.ffn = cfg.ffn
        self.gate_up = QuantLinear(
            cfg.hidden, 2 * cfg.ffn, ternary=cfg.ternary, quant_mode=cfg.quant_mode
        )
        self.down = QuantLinear(
            cfg.ffn, cfg.hidden, ternary=cfg.ternary, quant_mode=cfg.quant_mode
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.gate_up(x).split([self.ffn, self.ffn], -1)
        return self.down(F.silu(gate) * up)


class Block(nn.Module):
    def __init__(self, cfg: V2Config):
        super().__init__()
        self.n1 = RMSNorm(cfg.hidden, cfg.eps)
        self.attn = Attention(cfg)
        self.n2 = RMSNorm(cfg.hidden, cfg.eps)
        self.mlp = SwiGLU(cfg)

    def forward(self, x: torch.Tensor, cls_only: bool = False) -> torch.Tensor:
        if cls_only:
            cls_x = x[:, :1] + self.attn(self.n1(x), cls_only=True)
            return cls_x + self.mlp(self.n2(cls_x))
        x = x + self.attn(self.n1(x), cls_only=False)
        return x + self.mlp(self.n2(x))


class CosFaceHead(nn.Module):
    """L2-normalized prototype classifier with optional additive CosFace margin."""

    def __init__(self, embed_dim: int, n_prototypes: int, scale: float = 24.0):
        super().__init__()
        self.embed_dim = embed_dim
        self.n_prototypes = n_prototypes
        self.scale = scale
        self.weight = nn.Parameter(torch.empty(n_prototypes, embed_dim))
        nn.init.normal_(self.weight, std=0.02)

    def forward(
        self,
        emb: torch.Tensor,
        targets: torch.Tensor | None = None,
        margin: float = 0.0,
    ) -> torch.Tensor:
        w_norm = F.normalize(self.weight, dim=-1)
        emb_norm = F.normalize(emb, dim=-1)
        cos = F.linear(emb_norm, w_norm)
        if targets is not None and margin > 0.0:
            cos = cos.clone()
            idx = torch.arange(cos.shape[0], device=cos.device)
            cos[idx, targets] = cos[idx, targets] - margin
        return cos * self.scale


class RecogniserV2(nn.Module):
    """Overlapping-patch ViT recogniser with L2 embedding head and CosFace prototypes."""

    def __init__(self, cfg: V2Config | None = None):
        super().__init__()
        self.cfg = cfg or V2Config.nano()
        c = self.cfg
        if c.quant_mode not in ("t2", "q8"):
            raise ValueError(f"Unsupported quant_mode {c.quant_mode!r}; expected 't2' or 'q8'")
        if c.hidden % c.n_heads != 0:
            raise ValueError(f"hidden ({c.hidden}) must be divisible by n_heads ({c.n_heads})")
        if c.ffn % BLOCK_T2 != 0:
            raise ValueError(f"ffn ({c.ffn}) must be aligned to BLOCK_T2={BLOCK_T2}")
        if c.embed_dim % BLOCK_Q8 != 0:
            raise ValueError(f"embed_dim ({c.embed_dim}) must be aligned to BLOCK_Q8={BLOCK_Q8}")

        self.patch_embed = nn.Linear(c.patch_size * c.patch_size, c.hidden, bias=False)
        self.cls = nn.Parameter(torch.empty(1, 1, c.hidden))
        self.pos = nn.Parameter(torch.empty(1, c.n_tokens, c.hidden))
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.n_layers))
        self.norm = RMSNorm(c.hidden, c.eps)
        self.embed_proj: nn.Module = (
            nn.Identity()
            if c.hidden == c.embed_dim
            else nn.Linear(c.hidden, c.embed_dim, bias=False)
        )
        self.head = CosFaceHead(c.embed_dim, c.n_prototypes, scale=c.cos_scale)
        self._init_weights()

    def _init_weights(self) -> None:
        std = 0.02
        resid_std = std / math.sqrt(2 * self.cfg.n_layers)
        nn.init.normal_(self.patch_embed.weight, std=std)
        nn.init.normal_(self.cls, std=std)
        nn.init.normal_(self.pos, std=std)
        for blk in self.blocks:
            nn.init.normal_(blk.attn.qkv.weight, std=std)
            nn.init.normal_(blk.attn.out.weight, std=resid_std)
            nn.init.normal_(blk.mlp.gate_up.weight, std=std)
            nn.init.normal_(blk.mlp.down.weight, std=resid_std)
        if isinstance(self.embed_proj, nn.Linear):
            nn.init.orthogonal_(self.embed_proj.weight)
        nn.init.normal_(self.head.weight, std=std)

    def patchify(self, x: torch.Tensor) -> torch.Tensor:
        """Extract overlapping patches via pure ``F.unfold`` (no Conv2d)."""
        c = self.cfg
        if x.ndim == 3:
            x = x.unsqueeze(1)
        patches = F.unfold(
            x,
            kernel_size=c.patch_size,
            stride=c.stride,
            padding=c.padding,
        )
        return patches.transpose(1, 2)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Return L2-normalized embedding of shape (B, embed_dim)."""
        t = self.patch_embed(self.patchify(x))
        t = torch.cat([self.cls.expand(t.shape[0], -1, -1), t], dim=1) + self.pos
        last_idx = len(self.blocks) - 1
        for i, blk in enumerate(self.blocks):
            t = blk(t, cls_only=(self.cfg.final_cls_only and i == last_idx))
        cls_tok = self.norm(t[:, 0])
        return F.normalize(self.embed_proj(cls_tok), dim=-1)

    def encode_masked(
        self,
        x: torch.Tensor,
        mask_ratio: float,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Encode with a deterministic random fraction of patch tokens zeroed out."""
        if mask_ratio <= 0.0:
            return self.encode(x)
        t = self.patch_embed(self.patchify(x))
        b, n_patches, _ = t.shape
        n_mask = int(round(n_patches * min(max(mask_ratio, 0.0), 1.0)))
        if n_mask > 0:
            scores = torch.rand((b, n_patches), generator=generator)
            mask_idx = scores.argsort(dim=1)[:, :n_mask]
            keep = torch.ones((b, n_patches), dtype=t.dtype)
            keep.scatter_(1, mask_idx, 0.0)
            t = t * keep.to(device=t.device, dtype=t.dtype).unsqueeze(-1)
        t = torch.cat([self.cls.expand(b, -1, -1), t], dim=1) + self.pos
        last_idx = len(self.blocks) - 1
        for i, blk in enumerate(self.blocks):
            t = blk(t, cls_only=(self.cfg.final_cls_only and i == last_idx))
        cls_tok = self.norm(t[:, 0])
        return F.normalize(self.embed_proj(cls_tok), dim=-1)

    def forward(
        self,
        x: torch.Tensor,
        targets: torch.Tensor | None = None,
        margin: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        emb = self.encode(x)
        logits = self.head(emb, targets=targets, margin=margin)
        return logits, emb

    def quant_linears(self):
        for i, blk in enumerate(self.blocks):
            yield f"blocks.{i}.attn.qkv", blk.attn.qkv
            yield f"blocks.{i}.attn.out", blk.attn.out
            yield f"blocks.{i}.mlp.gate_up", blk.mlp.gate_up
            yield f"blocks.{i}.mlp.down", blk.mlp.down

    def estimate_bytes(self) -> dict[str, int]:
        """Exact byte breakdown for t2/q8 backbone, fp32 backbone, and q8 prototypes."""
        t2_bytes = 0
        q8_backbone_bytes = 0
        quant_param_ids: set[int] = set()
        for _, m in self.quant_linears():
            out_f, in_f = m.weight.shape
            if self.cfg.quant_mode == "q8":
                # in_f int8 codes + (in_f // 32) fp16 scales
                q8_backbone_bytes += out_f * (in_f + (in_f // BLOCK_Q8) * 2)
            else:
                nb = (in_f + BLOCK_T2 - 1) // BLOCK_T2
                # 128 ternary codes packed 4/byte (32 B) + 1 fp16 scale (2 B) = 34 B/block
                t2_bytes += out_f * nb * (BLOCK_T2 // 4 + 2)
            quant_param_ids.add(id(m.weight))

        head_param_id = id(self.head.weight)
        fp32_backbone_bytes = sum(
            p.numel() * 4
            for p in self.parameters()
            if id(p) not in quant_param_ids and id(p) != head_param_id
        )

        # q8 prototypes: D int8 codes + (D // 32) fp16 scales = 136 B per 128-d row
        n_proto, d = self.head.weight.shape
        q8_proto_bytes = n_proto * (d + (d // BLOCK_Q8) * 2)

        total_fp32_bytes = sum(p.numel() * 4 for p in self.parameters())
        total_quantized_bytes = t2_bytes + q8_backbone_bytes + fp32_backbone_bytes + q8_proto_bytes

        return {
            "t2_backbone_bytes": t2_bytes,
            "q8_backbone_bytes": q8_backbone_bytes,
            "fp32_backbone_bytes": fp32_backbone_bytes,
            "q8_prototype_bytes": q8_proto_bytes,
            "total_quantized_bytes": total_quantized_bytes,
            "total_fp32_bytes": total_fp32_bytes,
        }
