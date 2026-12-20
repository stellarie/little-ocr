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


@pytest.mark.parametrize(
    ("p_ui_chrome", "p_anime_textures"),
    [
        (1.0, 0.0),
        (0.0, 1.0),
        (1.0, 1.0),
    ],
)
def test_anime_ui_hard_negative_scenes_are_zero_target_and_deterministic(
    p_ui_chrome: float, p_anime_textures: float
) -> None:
    cfg = SynthConfig(
        width=320,
        height=180,
        out_stride=2,
        p_hard_neg_only=1.0,
        p_ui_chrome=p_ui_chrome,
        p_anime_textures=p_anime_textures,
    )
    s1 = generate_sample(np.random.default_rng(777), cfg=cfg)
    s2 = generate_sample(np.random.default_rng(777), cfg=cfg)

    assert s1.image.shape == (180, 320, 3)
    assert s1.image.dtype == np.uint8
    assert np.array_equal(s1.image, s2.image)
    assert s1.lines == []
    assert float(s1.text_mask.max()) == 0.0
    assert float(s1.line_kernel.max()) == 0.0
    assert float(s1.orient_mask.max()) == 0.0
    assert float(np.abs(s1.cos_2theta).max()) == 0.0
    assert float(np.abs(s1.sin_2theta).max()) == 0.0
    # Hard-negative distractors should produce non-trivial visual contrast
    assert float(s1.image.std()) > 10.0


def test_hard_negative_distractor_toggles_affect_output() -> None:
    cfg_none = SynthConfig(
        width=256,
        height=144,
        out_stride=2,
        p_hard_neg_only=1.0,
        p_ui_chrome=0.0,
        p_anime_textures=0.0,
    )
    cfg_both = SynthConfig(
        width=256,
        height=144,
        out_stride=2,
        p_hard_neg_only=1.0,
        p_ui_chrome=1.0,
        p_anime_textures=1.0,
    )
    s_none = generate_sample(np.random.default_rng(2025), cfg=cfg_none)
    s_both = generate_sample(np.random.default_rng(2025), cfg=cfg_both)

    assert not np.array_equal(s_none.image, s_both.image)
    assert s_both.lines == []
    assert float(s_both.text_mask.max()) == 0.0


def test_anime_ui_distractor_primitives_render_safely_across_seeds() -> None:
    from PIL import Image
    from little_ocr.det import synth as det_synth

    primitives = (
        det_synth._draw_screentone_halftone,
        det_synth._draw_speed_lines,
        det_synth._draw_hair_eye_strokes,
        det_synth._draw_speech_bubble_tail,
        det_synth._draw_starburst_floral_corners,
        det_synth._draw_ornate_dialog_frame,
        det_synth._draw_beveled_buttons,
        det_synth._draw_status_bars,
        det_synth._draw_menu_dividers_and_grids,
        det_synth._draw_ui_icons_badges,
        det_synth._draw_nameplate_bars_and_hairlines,
    )
    w, h = 160, 96
    for idx, fn in enumerate(primitives):
        base_a = Image.new("RGBA", (w, h), (120, 120, 120, 255))
        base_b = Image.new("RGBA", (w, h), (120, 120, 120, 255))
        fn(base_a, np.random.default_rng(500 + idx), w, h)
        fn(base_b, np.random.default_rng(500 + idx), w, h)
        arr_a = np.asarray(base_a)
        arr_b = np.asarray(base_b)
        assert np.array_equal(arr_a, arr_b)
        assert not np.all(arr_a == np.array([120, 120, 120, 255], dtype=np.uint8))


def test_furigana_renders_on_image_without_expanding_line_kernel() -> None:
    base_kwargs = dict(
        width=320,
        height=180,
        out_stride=2,
        p_vertical=0.0,
        p_tilted=0.0,
        p_vn_box=1.0,
        p_nameplate=0.0,
        p_hard_neg_only=0.0,
        p_ui_chrome=0.0,
        p_anime_textures=0.0,
    )
    s_no_furi = generate_sample(
        np.random.default_rng(42), cfg=SynthConfig(**base_kwargs, p_furigana=0.0)
    )
    s_with_furi = generate_sample(
        np.random.default_rng(42), cfg=SynthConfig(**base_kwargs, p_furigana=1.0)
    )

    assert len(s_with_furi.lines) >= 1
    # Furigana must be visually rendered on the image
    diff = np.abs(s_with_furi.image.astype(np.int16) - s_no_furi.image.astype(np.int16)).max(axis=-1)
    assert int((diff > 10).sum()) > 15
    # Body line_kernel and text_mask must be strictly unchanged (furigana excluded)
    assert np.array_equal(s_no_furi.line_kernel, s_with_furi.line_kernel)
    assert np.array_equal(s_no_furi.text_mask, s_with_furi.text_mask)
    assert s_no_furi.lines == s_with_furi.lines
