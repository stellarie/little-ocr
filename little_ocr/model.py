"""Patch-token transformer encoder for one 32 by 32 character cell.

One architecture serves both arms. ``Config.ternary`` is the only difference.
Arm B runs the attention and FFN matrices through the ternary and int8
quantisers. The patch embedding, positions, norms, and classifier head stay
fp32 in both arms.

``RMSNorm`` and ``QuantLinear`` copy little-infer/train/model.py and keep its
behaviour. Only the gemm and vk dispatch branches are dropped.
"""
import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .quant import act_ste, ternary_weight


@dataclass(frozen=True)
class Config:
    classes: int = 6628
    cell: int = 32
    patch: int = 4
    hidden: int = 256
    n_layers: int = 6
    n_heads: int = 8
    ffn: int = 683
    eps: float = 1e-6
    ternary: bool = False

    @property
    def tokens(self):
        return (self.cell // self.patch) ** 2

    def dict(self):
        return asdict(self)


class RMSNorm(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        var = x.pow(2).mean(-1, keepdim=True)
        return x * torch.rsqrt(var + self.eps) * self.weight


class QuantLinear(nn.Module):
    """Bias-free linear layer. Weight shape (out, in) matches the gemm W[N,K]."""

    def __init__(self, in_features, out_features, ternary):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.ternary = ternary

    def forward(self, x):
        if not self.ternary:
            return F.linear(x, self.weight)
        return F.linear(act_ste(x), ternary_weight(self.weight))


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.hidden // cfg.n_heads
        self.qkv = QuantLinear(cfg.hidden, 3 * cfg.hidden, cfg.ternary)
        self.out = QuantLinear(cfg.hidden, cfg.hidden, cfg.ternary)

    def forward(self, x):
        b, t, h = x.shape
        q, k, v = self.qkv(x).split(h, -1)
        q = q.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        return self.out(y.transpose(1, 2).reshape(b, t, h))


class SwiGLU(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ffn = cfg.ffn
        self.gate_up = QuantLinear(cfg.hidden, 2 * cfg.ffn, cfg.ternary)
        self.down = QuantLinear(cfg.ffn, cfg.hidden, cfg.ternary)

    def forward(self, x):
        gate, up = self.gate_up(x).split([self.ffn, self.ffn], -1)
        return self.down(F.silu(gate) * up)


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n1 = RMSNorm(cfg.hidden, cfg.eps)
        self.attn = Attention(cfg)
        self.n2 = RMSNorm(cfg.hidden, cfg.eps)
        self.mlp = SwiGLU(cfg)

    def forward(self, x):
        x = x + self.attn(self.n1(x))
        return x + self.mlp(self.n2(x))


class Recogniser(nn.Module):
    def __init__(self, cfg=None):
        super().__init__()
        self.cfg = cfg or Config()
        c = self.cfg
        if c.cell % c.patch:
            raise ValueError("cell must be a multiple of patch")
        # No convolution: a strided conv equals this matmul over patches.
        self.patch_embed = nn.Linear(c.patch * c.patch, c.hidden, bias=False)
        self.cls = nn.Parameter(torch.empty(1, 1, c.hidden))
        self.pos = nn.Parameter(torch.empty(1, c.tokens + 1, c.hidden))
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.n_layers))
        self.norm = RMSNorm(c.hidden, c.eps)
        self.head = nn.Linear(c.hidden, c.classes, bias=False)
        self._init_weights()

    def _init_weights(self):
        # The draw order does not depend on cfg.ternary, so one seed gives
        # the same init in both arms.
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
        nn.init.normal_(self.head.weight, std=std)

    def patchify(self, x):
        """(B, 32, 32) float to (B, 64, 16). Views only."""
        c = self.cfg
        b, n = x.shape[0], c.cell // c.patch
        x = x.reshape(b, n, c.patch, n, c.patch).permute(0, 1, 3, 2, 4)
        return x.reshape(b, n * n, c.patch * c.patch)

    def forward(self, x):
        """x holds values in [-1, 1], shape (B, 32, 32). Returns (B, classes)."""
        t = self.patch_embed(self.patchify(x))
        t = torch.cat([self.cls.expand(t.shape[0], -1, -1), t], dim=1) + self.pos
        for blk in self.blocks:
            t = blk(t)
        return self.head(self.norm(t[:, 0]))

    def param_groups(self, weight_decay):
        """Decay matrices. Skip norm gains, CLS, and the position table."""
        decay, no_decay = [], []
        for name, p in self.named_parameters():
            skip = p.ndim < 2 or name in ("cls", "pos")
            (no_decay if skip else decay).append(p)
        return [{"params": decay, "weight_decay": weight_decay},
                {"params": no_decay, "weight_decay": 0.0}]

    def quant_linears(self):
        """Yield (name, module) for every matrix arm B quantises."""
        for i, blk in enumerate(self.blocks):
            yield f"blocks.{i}.attn.qkv", blk.attn.qkv
            yield f"blocks.{i}.attn.out", blk.attn.out
            yield f"blocks.{i}.mlp.gate_up", blk.mlp.gate_up
            yield f"blocks.{i}.mlp.down", blk.mlp.down


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def quantised_params(model):
    return sum(m.weight.numel() for _, m in model.quant_linears())


def normalise(x_u8):
    """uint8 cells to float in [-1, 1]. The same map serves both arms."""
    return x_u8.float().div_(127.5).sub_(1.0)


if __name__ == "__main__":
    for arm, tern in (("A", False), ("B", True)):
        m = Recogniser(Config(ternary=tern))
        total, q = count_params(m), quantised_params(m)
        print(f"arm {arm}: params {total:,}  quantised {q if tern else 0:,}"
              f"  fp32 {total - (q if tern else 0):,}  head {m.head.weight.numel():,}")
