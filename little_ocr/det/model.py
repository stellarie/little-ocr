"""LittleDet lightweight text detector architecture."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import DetConfig
from .quant import QuantConv1x1


class RMSNorm2d(nn.Module):
    """Channel-wise RMSNorm for NCHW feature maps."""

    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=1, keepdim=True) + self.eps)
        return x * rms * self.weight


class DwSepBlock(nn.Module):
    """Inverted residual depthwise-separable block with QuantConv1x1."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: int = 1,
        expand_ratio: int = 2,
        dilation: int = 1,
        quant_mode: str = "fp32",
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.use_residual = stride == 1 and in_ch == out_ch
        mid_ch = in_ch * expand_ratio

        if mid_ch != in_ch:
            self.expand = nn.Sequential(
                QuantConv1x1(in_ch, mid_ch, quant_mode=quant_mode, bias=False),
                RMSNorm2d(mid_ch, eps=eps),
                nn.SiLU(inplace=True),
            )
        else:
            self.expand = nn.Identity()

        self.dw = nn.Sequential(
            nn.Conv2d(
                mid_ch,
                mid_ch,
                kernel_size=3,
                stride=stride,
                padding=dilation,
                dilation=dilation,
                groups=mid_ch,
                bias=False,
            ),
            RMSNorm2d(mid_ch, eps=eps),
            nn.SiLU(inplace=True),
        )
        self.project = nn.Sequential(
            QuantConv1x1(mid_ch, out_ch, quant_mode=quant_mode, bias=False),
            RMSNorm2d(out_ch, eps=eps),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.project(self.dw(self.expand(x)))
        if self.use_residual:
            out = out + x
        return out


class _FpnFuse(nn.Module):
    """3x3 depthwise + 1x1 pointwise FPN fusion block."""

    def __init__(self, channels: int, quant_mode: str = "fp32", eps: float = 1e-6) -> None:
        super().__init__()
        self.dw = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=channels,
            bias=False,
        )
        self.pw = QuantConv1x1(channels, channels, quant_mode=quant_mode, bias=False)
        self.norm = RMSNorm2d(channels, eps=eps)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.pw(self.dw(x))))


class LittleDet(nn.Module):
    """Compact FPN text detector predicting mask, kernel, and orientation."""

    def __init__(self, cfg: DetConfig) -> None:
        super().__init__()
        self.cfg = cfg
        qm = cfg.quant_mode
        eps = cfg.eps

        self.stem = nn.Sequential(
            nn.Conv2d(
                cfg.in_channels,
                cfg.stem_channels,
                kernel_size=3,
                stride=2,
                padding=1,
                bias=False,
            ),
            RMSNorm2d(cfg.stem_channels, eps=eps),
            nn.SiLU(inplace=True),
        )

        c1, c2, c3 = cfg.stage_channels
        b1, b2, b3 = cfg.stage_blocks

        self.stage1 = self._make_stage(
            cfg.stem_channels, c1, b1, cfg.expand_ratio, qm, eps, dilate_last=False
        )
        self.stage2 = self._make_stage(
            c1, c2, b2, cfg.expand_ratio, qm, eps, dilate_last=False
        )
        self.stage3 = self._make_stage(
            c2, c3, b3, cfg.expand_ratio, qm, eps, dilate_last=True
        )

        fpn_c = cfg.fpn_channels
        self.lat3 = QuantConv1x1(c3, fpn_c, quant_mode=qm, bias=False)
        self.lat2 = QuantConv1x1(c2, fpn_c, quant_mode=qm, bias=False)
        self.lat1 = QuantConv1x1(c1, fpn_c, quant_mode=qm, bias=False)

        self.fuse2 = _FpnFuse(fpn_c, quant_mode=qm, eps=eps)
        self.fuse1 = _FpnFuse(fpn_c, quant_mode=qm, eps=eps)

        if cfg.out_stride == 2:
            self.stem_skip: QuantConv1x1 | None = QuantConv1x1(
                cfg.stem_channels, fpn_c, quant_mode=qm, bias=False
            )
        else:
            self.stem_skip = None

        self.head_dw = nn.Conv2d(
            fpn_c, fpn_c, kernel_size=3, stride=1, padding=1, groups=fpn_c, bias=False
        )
        self.head_norm = RMSNorm2d(fpn_c, eps=eps)
        self.head_act = nn.SiLU(inplace=True)
        self.head_pw = nn.Conv2d(fpn_c, cfg.out_channels, kernel_size=1, bias=True)

    @staticmethod
    def _make_stage(
        in_ch: int,
        out_ch: int,
        num_blocks: int,
        expand_ratio: int,
        quant_mode: str,
        eps: float,
        dilate_last: bool,
    ) -> nn.Sequential:
        blocks: list[nn.Module] = []
        for idx in range(num_blocks):
            stride = 2 if idx == 0 else 1
            dilation = 2 if (dilate_last and idx == num_blocks - 1) else 1
            blocks.append(
                DwSepBlock(
                    in_ch if idx == 0 else out_ch,
                    out_ch,
                    stride=stride,
                    expand_ratio=expand_ratio,
                    dilation=dilation,
                    quant_mode=quant_mode,
                    eps=eps,
                )
            )
        return nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s0 = self.stem(x)
        s1 = self.stage1(s0)
        s2 = self.stage2(s1)
        s3 = self.stage3(s2)

        p3 = self.lat3(s3)
        p2 = self.fuse2(
            self.lat2(s2) + F.interpolate(p3, size=s2.shape[-2:], mode="bilinear", align_corners=False)
        )
        p1 = self.fuse1(
            self.lat1(s1) + F.interpolate(p2, size=s1.shape[-2:], mode="bilinear", align_corners=False)
        )

        if self.cfg.out_stride == 2:
            assert self.stem_skip is not None
            feat = (
                F.interpolate(p1, size=s0.shape[-2:], mode="bilinear", align_corners=False)
                + self.stem_skip(s0)
            )
        else:
            feat = p1

        return self.head_pw(self.head_act(self.head_norm(self.head_dw(feat))))

    def param_count(self) -> int:
        """Total number of parameters in the detector."""
        return sum(p.numel() for p in self.parameters())

    def quant_convs(self) -> list[tuple[str, QuantConv1x1]]:
        """List all (name, QuantConv1x1) modules in deterministic order."""
        return [
            (name, mod)
            for name, mod in self.named_modules()
            if isinstance(mod, QuantConv1x1)
        ]
