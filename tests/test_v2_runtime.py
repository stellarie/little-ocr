"""Deterministic tests for zero-PyTorch StandaloneRecogniser (little_ocr.v2.runtime)."""
from __future__ import annotations

import ast
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

from little_ocr.v2 import RecogniserV2, V2Config
from little_ocr.v2.export import export_locr, export_q8pack
from little_ocr.v2.runtime import StandaloneRecogniser
from little_ocr.v2.taxonomy import PrototypeEntry, VocabPack


def _make_vocab_pack(name: str, n_protos: int, char_offset: int = 0, script_id: str = "modern_ja") -> VocabPack:
    entries = [
        PrototypeEntry(
            prototype_id=i,
            character_id=char_offset + i,
            char=chr(0x4E00 + char_offset + i),
            script_id=script_id,
            pack_name=name,
        )
        for i in range(n_protos)
    ]
    return VocabPack(name=name, entries=entries)


def test_runtime_has_zero_torch_import():
    """Verify runtime.py never imports torch (module globals, AST, and clean subprocess)."""
    import little_ocr.v2.runtime as rt

    assert "torch" not in rt.__dict__

    rt_path = Path(rt.__file__).resolve()
    tree = ast.parse(rt_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name != "torch" and not alias.name.startswith("torch.")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert mod != "torch" and not mod.startswith("torch.")

    # Clean subprocess check loading export.py + runtime.py without importing little_ocr.v2.__init__
    code = (
        "import importlib.util, sys, types; "
        "pkg = types.ModuleType('little_ocr'); pkg.__path__ = []; sys.modules['little_ocr'] = pkg; "
        "v2 = types.ModuleType('little_ocr.v2'); v2.__path__ = []; sys.modules['little_ocr.v2'] = v2; "
        f"exp_spec = importlib.util.spec_from_file_location('little_ocr.v2.export', {str(rt_path.with_name('export.py'))!r}); "
        "exp_mod = importlib.util.module_from_spec(exp_spec); sys.modules['little_ocr.v2.export'] = exp_mod; exp_spec.loader.exec_module(exp_mod); "
        f"rt_spec = importlib.util.spec_from_file_location('little_ocr.v2.runtime', {str(rt_path)!r}); "
        "rt_mod = importlib.util.module_from_spec(rt_spec); sys.modules['little_ocr.v2.runtime'] = rt_mod; rt_spec.loader.exec_module(rt_mod); "
        "assert 'torch' not in sys.modules, 'torch was imported!'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Subprocess failed: {proc.stderr}"


def test_standalone_parity_with_pytorch_nano_ternary(tmp_path: Path):
    """Export Nano ternary model to .locr + .q8pack and verify encode() & predict_topk() parity."""
    torch.manual_seed(1234)
    cfg = V2Config.nano(n_prototypes=50, ternary=True)
    model = RecogniserV2(cfg).eval()

    locr_path = tmp_path / "nano_t2.locr"
    q8_path = tmp_path / "modern_ja.q8pack"
    pack = _make_vocab_pack("modern_ja", 50)

    export_locr(model, locr_path)
    export_q8pack(model.head.weight, pack, q8_path, cos_scale=cfg.cos_scale)

    rec = StandaloneRecogniser(locr_path, q8_path, cache_size=16, use_little_gemm=True)

    rng = np.random.default_rng(7)
    cell_u8 = rng.integers(0, 256, size=(32, 32), dtype=np.uint8)

    # PyTorch reference
    x_f32 = (cell_u8.astype(np.float32) * (2.0 / 255.0) - 1.0)[None, None, :, :]
    with torch.no_grad():
        emb_pt = model.encode(torch.from_numpy(x_f32))[0].cpu().numpy()
        logits_pt = model(torch.from_numpy(x_f32))[0].cpu().numpy()
    pt_top1_idx = int(np.argmax(logits_pt))
    pt_top1_char = pack.entries[pt_top1_idx].char

    emb_rt = rec.encode(cell_u8)
    assert emb_rt.shape == (cfg.embed_dim,)
    assert emb_rt.dtype == np.float32
    max_diff = float(np.max(np.abs(emb_pt - emb_rt)))
    assert max_diff < 1e-4, f"encode() max abs diff {max_diff:.6g} >= 1e-4"

    topk = rec.predict_topk(cell_u8, top_k=5)
    assert len(topk) == 5
    assert topk[0]["char"] == pt_top1_char
    assert topk[0]["character_id"] == pack.entries[pt_top1_idx].character_id
    assert topk[0]["script_id"] == "modern_ja"


def test_standalone_parity_with_pytorch_nano_wide_ternary(tmp_path: Path):
    """Export nano_wide ternary model to .locr + .q8pack and verify parity with & without little_gemm."""
    torch.manual_seed(1234)
    cfg = V2Config.nano_wide(n_prototypes=50, ternary=True)
    model = RecogniserV2(cfg).eval()

    locr_path = tmp_path / "nano_wide_t2.locr"
    q8_path = tmp_path / "modern_ja.q8pack"
    pack = _make_vocab_pack("modern_ja", 50)

    export_locr(model, locr_path)
    export_q8pack(model.head.weight, pack, q8_path, cos_scale=cfg.cos_scale)

    rng = np.random.default_rng(7)
    cell_u8 = rng.integers(0, 256, size=(32, 32), dtype=np.uint8)

    # PyTorch reference
    x_f32 = (cell_u8.astype(np.float32) * (2.0 / 255.0) - 1.0)[None, None, :, :]
    with torch.no_grad():
        emb_pt = model.encode(torch.from_numpy(x_f32))[0].cpu().numpy()
        logits_pt = model(torch.from_numpy(x_f32))[0].cpu().numpy()
    pt_top1_idx = int(np.argmax(logits_pt))
    pt_top1_char = pack.entries[pt_top1_idx].char
    pt_top1_id = pack.entries[pt_top1_idx].character_id

    for use_little_gemm in (True, False):
        rec = StandaloneRecogniser(
            locr_path, q8_path, cache_size=16, use_little_gemm=use_little_gemm
        )
        emb_rt = rec.encode(cell_u8)
        assert emb_rt.shape == (cfg.embed_dim,)
        assert emb_rt.dtype == np.float32
        max_diff = float(np.max(np.abs(emb_pt - emb_rt)))
        assert max_diff < 1e-4, (
            f"use_little_gemm={use_little_gemm}: encode() max abs diff {max_diff:.6g} >= 1e-4"
        )

        topk = rec.predict_topk(cell_u8, top_k=5)
        assert len(topk) == 5
        assert topk[0]["char"] == pt_top1_char
        assert topk[0]["character_id"] == pt_top1_id
        assert topk[0]["script_id"] == "modern_ja"

        mem = rec.memory_footprint_bytes()
        assert mem["total_bytes"] < 1_500_000, (
            f"use_little_gemm={use_little_gemm}: resident memory {mem['total_bytes']} >= 1.5 MB"
        )


def test_lru_crop_cache_and_bounds(tmp_path: Path):
    """Verify LRU cache hits return identical results and respect cache_size bound."""
    torch.manual_seed(99)
    cfg = V2Config.nano(n_prototypes=50, ternary=True)
    model = RecogniserV2(cfg).eval()

    locr_path = tmp_path / "nano.locr"
    q8_path = tmp_path / "pack.q8pack"
    export_locr(model, locr_path)
    export_q8pack(model.head.weight, _make_vocab_pack("pack", 50), q8_path)

    rec = StandaloneRecogniser(locr_path, q8_path, cache_size=4, use_little_gemm=False)
    rng = np.random.default_rng(11)
    cells = [rng.integers(0, 256, size=(32, 32), dtype=np.uint8) for _ in range(6)]

    emb0 = rec.encode(cells[0])
    assert rec.cache_misses == 1
    assert rec.cache_hits == 0

    emb0_hit = rec.encode(cells[0])
    assert rec.cache_hits == 1
    assert np.array_equal(emb0, emb0_hit)

    top0 = rec.predict_topk(cells[0], top_k=3)
    top0_hit = rec.predict_topk(cells[0], top_k=3)
    assert top0 == top0_hit

    for c in cells:
        rec.encode(c)
        rec.predict_topk(c, top_k=3)

    assert len(rec._emb_cache) <= 4
    assert len(rec._topk_cache) <= 4


def test_memory_footprint_and_benchmark(tmp_path: Path):
    """Verify Nano + 50 prototypes resident memory < 1.0 MB and benchmark returns finite stats."""
    torch.manual_seed(2026)
    cfg = V2Config.nano(n_prototypes=50, ternary=True)
    model = RecogniserV2(cfg).eval()

    locr_path = tmp_path / "nano.locr"
    q8_path = tmp_path / "pack.q8pack"
    export_locr(model, locr_path)
    export_q8pack(model.head.weight, _make_vocab_pack("pack", 50), q8_path)

    rec = StandaloneRecogniser(locr_path, q8_path, cache_size=256, use_little_gemm=True)

    mem = rec.memory_footprint_bytes()
    assert mem["prototype_q8_bytes"] == 50 * 136
    assert mem["total_bytes"] < 1_000_000, f"Resident memory {mem['total_bytes']} >= 1.0 MB"

    bench = rec.benchmark(n_iters=20)
    assert bench["backend"] in ("little_gemm", "numpy")
    assert np.isfinite(bench["p50_ms"]) and bench["p50_ms"] > 0.0
    assert np.isfinite(bench["p95_ms"]) and bench["p95_ms"] >= bench["p50_ms"]
