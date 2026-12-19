"""Deterministic unit tests for LittleDet model and quantization."""
from __future__ import annotations

import json

import pytest
import torch

from little_ocr.det import DetConfig, LittleDet, QuantConv1x1, q8_weight_ste


def test_det_config_presets_and_dict() -> None:
    cfg_q8 = DetConfig.nano()
    assert cfg_q8.quant_mode == "q8"
    assert cfg_q8.out_stride == 2
    assert cfg_q8.out_channels == 4

    cfg_t2 = DetConfig.nano_t2(out_stride=4)
    assert cfg_t2.quant_mode == "t2"
    assert cfg_t2.out_stride == 4

    d = cfg_t2.dict()
    assert isinstance(d["stage_channels"], list)
    assert isinstance(d["stage_blocks"], list)
    assert json.loads(json.dumps(d)) == d


@pytest.mark.parametrize("out_stride", [2, 4])
@pytest.mark.parametrize("hw", [(360, 640), (180, 320), (181, 321)])
def test_little_det_output_shapes(out_stride: int, hw: tuple[int, int]) -> None:
    torch.manual_seed(0)
    h, w = hw
    cfg = DetConfig.nano(quant_mode="fp32", out_stride=out_stride)
    model = LittleDet(cfg).eval()
    x = torch.randn(1, 3, h, w)

    with torch.no_grad():
        y = model(x)

    # Stem is stride-2 conv (kernel=3, pad=1): out = (in + 1) // 2
    h_s2, w_s2 = (h + 1) // 2, (w + 1) // 2
    if out_stride == 2:
        expected = (1, 4, h_s2, w_s2)
    else:
        expected = (1, 4, (h_s2 + 1) // 2, (w_s2 + 1) // 2)
    assert tuple(y.shape) == expected
    assert torch.isfinite(y).all()


@pytest.mark.parametrize("quant_mode", ["fp32", "q8", "t2"])
@pytest.mark.parametrize("out_stride", [2, 4])
def test_little_det_forward_backward_grads(quant_mode: str, out_stride: int) -> None:
    torch.manual_seed(42)
    cfg = DetConfig.nano(quant_mode=quant_mode, out_stride=out_stride)
    model = LittleDet(cfg).train()
    x = torch.randn(2, 3, 64, 96, requires_grad=True)

    y = model(x)
    loss = y.pow(2).mean()
    loss.backward()

    assert x.grad is not None and torch.isfinite(x.grad).all()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"Missing grad for {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad for {name}"
        assert p.grad.abs().sum().item() > 0.0, f"Zero grad for {name}"


def test_quant_conv_t2_fallback_and_ste() -> None:
    torch.manual_seed(7)
    conv_small = QuantConv1x1(24, 48, quant_mode="t2")
    assert conv_small.effective_quant_mode == "q8"

    conv_large = QuantConv1x1(48, 64, quant_mode="t2")
    assert conv_large.effective_quant_mode == "t2"

    w = torch.randn(16, 24, 1, 1, requires_grad=True)
    wq = q8_weight_ste(w)
    assert wq.shape == w.shape
    wq.sum().backward()
    assert w.grad is not None and torch.allclose(w.grad, torch.ones_like(w))


def test_param_count_and_quant_convs() -> None:
    model = LittleDet(DetConfig.nano())
    assert model.param_count() == sum(p.numel() for p in model.parameters())
    assert len(model.quant_convs()) > 0
