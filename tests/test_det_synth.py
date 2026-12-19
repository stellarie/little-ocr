from __future__ import annotations

import math

import numpy as np
import pytest

from little_ocr.det.synth import SynthConfig, SynthDetDataset, generate_sample
from little_ocr.det.targets import (
    DetSample,
    decode_orientation,
    encode_orientation,
)


def _count_connected_components(mask: np.ndarray) -> int:
    """Count 4-connected foreground components in a binary 2D array."""
    binary = mask > 0.5
    h, w = binary.shape
    visited = np.zeros((h, w), dtype=bool)
    count = 0
    for y in range(h):
        for x in range(w):
            if not binary[y, x] or visited[y, x]:
                continue
            count += 1
            stack = [(y, x)]
            visited[y, x] = True
            while stack:
                cy, cx = stack.pop()
                for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                    if 0 <= ny < h and 0 <= nx < w and binary[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        stack.append((ny, nx))
    return count


def test_deterministic_reproducibility() -> None:
    cfg = SynthConfig(width=320, height=180, out_stride=2)
    s1 = generate_sample(np.random.default_rng(42), cfg=cfg)
    s2 = generate_sample(np.random.default_rng(42), cfg=cfg)

    assert isinstance(s1, DetSample)
    assert np.array_equal(s1.image, s2.image)
    assert np.array_equal(s1.text_mask, s2.text_mask)
    assert np.array_equal(s1.line_kernel, s2.line_kernel)
    assert np.array_equal(s1.cos_2theta, s2.cos_2theta)
    assert np.array_equal(s1.sin_2theta, s2.sin_2theta)
    assert np.array_equal(s1.orient_mask, s2.orient_mask)
    assert s1.lines == s2.lines

    ds = SynthDetDataset(length=10, cfg=cfg, base_seed=100)
    a = ds[3]
    b = ds[3]
    assert np.array_equal(a.image, b.image)
    assert np.array_equal(a.line_kernel, b.line_kernel)
    assert len(ds) == 10


@pytest.mark.parametrize("out_stride", [2, 4])
def test_output_shapes_and_value_ranges(out_stride: int) -> None:
    cfg = SynthConfig(width=320, height=180, out_stride=out_stride, p_hard_neg_only=0.0)
    sample = generate_sample(np.random.default_rng(7), cfg=cfg)

    h_out = cfg.height // out_stride
    w_out = cfg.width // out_stride

    assert sample.image.shape == (cfg.height, cfg.width, 3)
    assert sample.image.dtype == np.uint8

    for arr in (
        sample.text_mask,
        sample.line_kernel,
        sample.cos_2theta,
        sample.sin_2theta,
        sample.orient_mask,
    ):
        assert arr.shape == (h_out, w_out)
        assert arr.dtype == np.float32

    assert float(sample.text_mask.min()) >= 0.0
    assert float(sample.text_mask.max()) <= 1.0
    assert set(np.unique(sample.line_kernel).tolist()).issubset({0.0, 1.0})
    assert set(np.unique(sample.orient_mask).tolist()).issubset({0.0, 1.0})
    assert float(sample.cos_2theta.min()) >= -1.0001
    assert float(sample.cos_2theta.max()) <= 1.0001
    assert float(sample.sin_2theta.min()) >= -1.0001
    assert float(sample.sin_2theta.max()) <= 1.0001


@pytest.mark.parametrize(
    ("angle_deg", "expected_vertical"),
    [
        (0.0, False),
        (45.0, False),
        (-45.0, False),
        (90.0, True),
        (-90.0, True),
    ],
)
def test_orientation_round_trip(angle_deg: float, expected_vertical: bool) -> None:
    angle_rad = math.radians(angle_deg)
    c2t, s2t = encode_orientation(angle_rad)
    dec_rad, is_vertical = decode_orientation(c2t, s2t)

    assert is_vertical is expected_vertical
    # Modulo pi equivalence: cos(2*dec) == cos(2*orig) and sin(2*dec) == sin(2*orig)
    c2t_dec, s2t_dec = encode_orientation(dec_rad)
    assert math.isclose(c2t_dec, c2t, abs_tol=1e-6)
    assert math.isclose(s2t_dec, s2t, abs_tol=1e-6)
    assert -math.pi / 2.0 - 1e-6 <= dec_rad <= math.pi / 2.0 + 1e-6


def test_hard_negative_only_has_zero_targets() -> None:
    cfg = SynthConfig(width=320, height=180, out_stride=2, p_hard_neg_only=1.0)
    sample = generate_sample(np.random.default_rng(123), cfg=cfg)

    assert sample.lines == []
    assert float(sample.text_mask.max()) == 0.0
    assert float(sample.line_kernel.max()) == 0.0
    assert float(sample.orient_mask.max()) == 0.0


def test_multiline_vn_scene_has_separated_line_kernels() -> None:
    cfg = SynthConfig(
        width=320,
        height=180,
        out_stride=2,
        p_vertical=0.0,
        p_tilted=0.0,
        p_vn_box=1.0,
        p_nameplate=1.0,
        p_hard_neg_only=0.0,
    )
    sample = generate_sample(np.random.default_rng(99), cfg=cfg)

    assert len(sample.lines) >= 2
    n_components = _count_connected_components(sample.line_kernel)
    assert n_components >= 2
    assert float(sample.text_mask.max()) > 0.2
