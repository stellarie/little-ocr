"""Tests for zero-PyTorch standalone runtime and post-processing."""
from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from little_ocr.det.config import DetConfig
from little_ocr.det.export import export_ldet
from little_ocr.det.model import LittleDet
from little_ocr.det.postprocess import DetectedLineRegion, extract_lines
from little_ocr.det.runtime import StandaloneDetector
from little_ocr.det.targets import encode_orientation, rasterize_line_kernel

DET_DIR = Path(__file__).resolve().parents[1] / "little_ocr" / "det"


@pytest.mark.parametrize("filename", ["runtime.py", "postprocess.py", "export.py"])
def test_zero_torch_imports(filename: str) -> None:
    """Verify runtime, postprocess, and export have zero PyTorch imports."""
    src = (DET_DIR / filename).read_text(encoding="utf-8")
    tree = ast.parse(src, filename=filename)
    torch_imports: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "torch" or alias.name.startswith("torch."):
                    torch_imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == "torch" or mod.startswith("torch."):
                torch_imports.append(mod)
    assert torch_imports == [], f"Unexpected torch imports in {filename}: {torch_imports}"


@pytest.mark.parametrize("quant_mode", ["fp32", "q8", "t2"])
def test_torch_numpy_parity(tmp_path: Path, quant_mode: str) -> None:
    """Verify LittleDet -> .ldet -> StandaloneDetector matches PyTorch within 1e-4."""
    torch.manual_seed(42)
    cfg = DetConfig.nano(quant_mode=quant_mode)
    model = LittleDet(cfg).eval()

    ldet_path = tmp_path / f"det_{quant_mode}.ldet"
    export_ldet(model, ldet_path)
    detector = StandaloneDetector(ldet_path)

    rng = np.random.default_rng(123)
    img_u8 = rng.integers(0, 256, size=(96, 128, 3), dtype=np.uint8)

    with torch.no_grad():
        x_t = torch.from_numpy(img_u8).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        torch_out = model(x_t)[0].cpu().numpy()

    numpy_out = detector.predict(img_u8)
    assert numpy_out.shape == torch_out.shape
    max_diff = float(np.max(np.abs(torch_out - numpy_out)))
    print(f"[parity {quant_mode}] max_abs_diff={max_diff:.2e}")
    assert max_diff < 1e-4, f"{quant_mode} max_abs_diff={max_diff:.6e} >= 1e-4"


def _make_synthetic_logits(
    h: int,
    w: int,
    lines: list[tuple[tuple[float, float], float, float, float]],
) -> np.ndarray:
    """Build synthetic 4-ch logit map for [(center_xy, length, thickness, angle_deg), ...]."""
    text_logits = np.full((h, w), -6.0, dtype=np.float32)
    kernel_logits = np.full((h, w), -6.0, dtype=np.float32)
    cos_map = np.zeros((h, w), dtype=np.float32)
    sin_map = np.zeros((h, w), dtype=np.float32)

    for center_xy, length, thickness, angle_deg in lines:
        angle_rad = math.radians(angle_deg)
        c2, s2 = encode_orientation(angle_rad)
        t_mask = rasterize_line_kernel(
            h, w, center_xy, length, thickness, angle_rad, shrink_thickness=1.0, shrink_length=1.0
        )
        k_mask = rasterize_line_kernel(
            h, w, center_xy, length, thickness, angle_rad, shrink_thickness=0.5, shrink_length=0.9
        )
        text_logits[t_mask > 0.5] = 6.0
        kernel_logits[k_mask > 0.5] = 6.0
        cos_map[t_mask > 0.5] = c2
        sin_map[t_mask > 0.5] = s2

    return np.stack([text_logits, kernel_logits, cos_map, sin_map], axis=0)


@pytest.mark.parametrize(
    "angle_deg,expected_vertical,expected_deskew",
    [
        (0.0, False, 0.0),
        (30.0, False, -30.0),
        (-35.0, False, 35.0),
        (90.0, True, 0.0),
    ],
)
def test_extract_lines_orientations(
    angle_deg: float,
    expected_vertical: bool,
    expected_deskew: float,
) -> None:
    """Verify extract_lines recovers count, is_vertical, and deskew_deg."""
    pred = _make_synthetic_logits(
        h=96,
        w=128,
        lines=[((64.0, 48.0), 40.0, 10.0, angle_deg)],
    )
    regions = extract_lines(pred, out_stride=2, kernel_thresh=0.5, mask_thresh=0.5, min_area=4)
    assert len(regions) == 1
    r = regions[0]
    assert isinstance(r, DetectedLineRegion)
    assert r.is_vertical is expected_vertical
    assert abs(r.deskew_deg - expected_deskew) < 1e-3
    assert r.score > 0.9
    assert r.area_px > 0


def test_extract_lines_multiple_and_reading_order() -> None:
    """Verify multiple lines are separated and sorted in reading order."""
    pred = _make_synthetic_logits(
        h=96,
        w=128,
        lines=[
            ((64.0, 72.0), 50.0, 8.0, 0.0),
            ((64.0, 24.0), 50.0, 8.0, 0.0),
        ],
    )
    regions = extract_lines(pred, out_stride=2)
    assert len(regions) == 2
    assert regions[0].center_xy[1] < regions[1].center_xy[1]


def test_memory_footprint_and_benchmark(tmp_path: Path) -> None:
    """Verify memory_footprint_bytes and benchmark on a 320x180 input."""
    torch.manual_seed(7)
    model = LittleDet(DetConfig.nano(quant_mode="q8")).eval()
    ldet_path = tmp_path / "det_q8.ldet"
    export_ldet(model, ldet_path)

    detector = StandaloneDetector(ldet_path)
    mem = detector.memory_footprint_bytes()
    assert mem["file_bytes"] > 0
    assert mem["unpacked_weights_bytes"] >= mem["file_bytes"]
    assert mem["q8_disk_bytes"] > 0

    bench = detector.benchmark(width=320, height=180, iters=2, warmup=1)
    assert bench["mean_ms"] > 0.0
    assert bench["min_ms"] > 0.0
    assert bench["fps"] > 0.0
    print(f"[benchmark 320x180] mean_ms={bench['mean_ms']:.2f} min_ms={bench['min_ms']:.2f} fps={bench['fps']:.2f}")


def test_bounded_expansion_prevents_noisy_flood_fill() -> None:
    """Verify noisy all-foreground text_mask does not flood-fill unboundedly."""
    h, w = 96, 160
    pred = _make_synthetic_logits(
        h=h,
        w=w,
        lines=[((80.0, 48.0), 40.0, 8.0, 0.0)],
    )
    # Simulate noisy background (anime hair / UI chrome) turning on the entire text_mask.
    pred[0, :, :] = 6.0

    regions = extract_lines(pred, out_stride=2, kernel_thresh=0.5, mask_thresh=0.5, min_area=4)
    assert len(regions) == 1
    x0, y0, x1, y1 = regions[0].bbox_xyxy
    # Must NOT flood-fill to full image bounds (0, 0, w*2, h*2).
    assert (x1 - x0) < (w * 2) * 0.6
    assert (y1 - y0) < (h * 2) * 0.4


def test_extract_lines_filters_degenerate_aspect_ratio() -> None:
    """Verify extreme-aspect-ratio UI-border-like components are filtered out."""
    h, w = 64, 160
    pred = _make_synthetic_logits(
        h=h,
        w=w,
        lines=[((80.0, 40.0), 40.0, 8.0, 0.0)],
    )
    # Inject a 1-feature-pixel-tall, 120-feature-pixel-wide horizontal border line (aspect 120:1).
    pred[0, 5, 10:130] = 6.0
    pred[1, 5, 10:130] = 6.0
    pred[2, 5, 10:130] = 1.0
    pred[3, 5, 10:130] = 0.0

    regions = extract_lines(
        pred,
        out_stride=2,
        kernel_thresh=0.5,
        mask_thresh=0.5,
        min_area=4,
        max_aspect_ratio=40.0,
    )
    # Only the valid text line should survive; the 120:1 border should be rejected.
    assert len(regions) == 1
    assert regions[0].center_xy[1] > 40.0


def test_standalone_detector_scratch_reuse_deterministic(tmp_path: Path) -> None:
    """Verify repeated predict() calls reuse scratch buffers and stay bit-exact."""
    torch.manual_seed(11)
    model = LittleDet(DetConfig.nano(quant_mode="t2")).eval()
    ldet_path = tmp_path / "det_t2_reuse.ldet"
    export_ldet(model, ldet_path)

    detector = StandaloneDetector(ldet_path)
    rng = np.random.default_rng(99)
    img = rng.integers(0, 256, size=(117, 640, 3), dtype=np.uint8)

    out1 = detector.predict(img)
    out2 = detector.predict(img)
    assert np.array_equal(out1, out2)
    assert len(detector._scratch) > 0
    assert len(detector._upsample_cache) > 0
