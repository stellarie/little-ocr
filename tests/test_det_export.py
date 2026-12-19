"""Deterministic unit tests for .ldet binary export and zero-PyTorch loader."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from little_ocr.det import (
    DetConfig,
    LittleDet,
    export_ldet,
    load_ldet,
    pack_q8_matrix,
    unpack_q8_matrix,
)
from little_ocr.det.quant import q8_weight_ste
from little_ocr.v2.quant import ternary_weight_ste


@pytest.mark.parametrize("shape", [(16, 24), (32, 64), (48, 96), (24, 48)])
def test_pack_unpack_q8_matrix_roundtrip(shape: tuple[int, int]) -> None:
    rng = np.random.default_rng(123)
    w = rng.standard_normal(shape).astype(np.float32)
    wq, ws = pack_q8_matrix(w)
    assert wq.dtype == np.int8
    assert ws.dtype == np.float16
    deq = unpack_q8_matrix(wq, ws, shape[0], shape[1])
    assert deq.shape == shape
    assert deq.dtype == np.float32
    # Max quantization error for symmetric int8 is <= amax / 254 + fp16 rounding
    max_err = np.abs(w - deq).max()
    assert max_err < 0.05


@pytest.mark.parametrize("quant_mode", ["fp32", "q8", "t2"])
def test_ldet_export_load_parity(tmp_path: Path, quant_mode: str) -> None:
    torch.manual_seed(11)
    cfg = DetConfig.nano(quant_mode=quant_mode)
    model = LittleDet(cfg).eval()

    out_file = tmp_path / f"det_{quant_mode}.ldet"
    info = export_ldet(model, out_file)
    assert out_file.exists()
    assert info["file_bytes"] == out_file.stat().st_size

    header, tensors = load_ldet(out_file)
    assert header["format"] == "ldet"
    assert header["config"] == cfg.dict()

    quant_modes = {
        f"{name}.weight": mod.effective_quant_mode
        for name, mod in model.quant_convs()
    }

    for name, param in model.named_parameters():
        assert name in tensors
        loaded = tensors[name]
        assert tuple(loaded.shape) == tuple(param.shape)
        mode = quant_modes.get(name, "fp32")
        with torch.no_grad():
            if mode == "fp32":
                expected = param.cpu().numpy()
                np.testing.assert_allclose(loaded, expected, atol=0.0, rtol=0.0)
            elif mode == "q8":
                expected = q8_weight_ste(param).cpu().numpy()
                np.testing.assert_allclose(loaded, expected, atol=1e-5, rtol=1e-5)
            elif mode == "t2":
                w2d = param.reshape(param.shape[0], -1)
                expected = ternary_weight_ste(w2d).reshape(param.shape).cpu().numpy()
                np.testing.assert_allclose(loaded, expected, atol=1e-5, rtol=1e-5)


def test_ldet_size_budgets(tmp_path: Path) -> None:
    torch.manual_seed(0)
    m_q8 = LittleDet(DetConfig.nano(quant_mode="q8")).eval()
    m_t2 = LittleDet(DetConfig.nano_t2()).eval()

    info_q8 = export_ldet(m_q8, tmp_path / "nano_q8.ldet")
    info_t2 = export_ldet(m_t2, tmp_path / "nano_t2.ldet")

    assert info_q8["file_bytes"] <= 250 * 1024
    assert info_t2["file_bytes"] < info_q8["file_bytes"]
    assert info_q8["q8_bytes"] > 0
    assert info_q8["t2_bytes"] == 0
    assert info_t2["t2_bytes"] > 0


def test_export_module_has_no_top_level_torch_import() -> None:
    code = (
        "import sys; "
        "import little_ocr.det.export as exp; "
        "assert 'torch' not in sys.modules, 'torch was imported at top level'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
