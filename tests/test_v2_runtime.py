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


def _brute_force_topk(
    entries: list[tuple[int, str, str]], scores: np.ndarray, top_k: int
) -> list[dict[str, object]]:
    best_by_char: dict[int, tuple[float, str, str]] = {}
    for idx, (char_id, ch, script_id) in enumerate(entries):
        sc = float(scores[idx])
        prev = best_by_char.get(char_id)
        if prev is None or sc > prev[0]:
            best_by_char[char_id] = (sc, ch, script_id)
    ranked = sorted(best_by_char.items(), key=lambda item: (-item[1][0], item[0]))[:top_k]
    return [
        {
            "character_id": int(cid),
            "char": ch,
            "score": float(sc),
            "script_id": script_id,
        }
        for cid, (sc, ch, script_id) in ranked
    ]


def test_predict_topk_fast_path_parity_single_and_multi_pack(tmp_path: Path):
    """Fast argpartition predict_topk matches brute-force full sort on unique and multi-proto packs."""
    torch.manual_seed(31415)
    n_protos = 128
    cfg = V2Config.nano(n_prototypes=n_protos, ternary=True)
    model = RecogniserV2(cfg).eval()

    locr_path = tmp_path / "nano.locr"
    q8_pack1 = tmp_path / "pack1.q8pack"
    q8_pack2 = tmp_path / "pack2.q8pack"
    export_locr(model, locr_path)

    # Pack 1: 128 unique characters
    pack1 = _make_vocab_pack("pack1", n_protos, char_offset=0, script_id="modern_ja")
    export_q8pack(model.head.weight, pack1, q8_pack1, cos_scale=cfg.cos_scale)

    # Pack 2: overlaps 64 characters with Pack 1 + 64 new characters -> duplicate character_ids
    pack2 = _make_vocab_pack("pack2", n_protos, char_offset=64, script_id="zh_hans")
    torch.manual_seed(27182)
    w2 = torch.randn_like(model.head.weight)
    export_q8pack(w2, pack2, q8_pack2, cos_scale=cfg.cos_scale)

    rng = np.random.default_rng(2026)
    cells = [rng.integers(0, 256, size=(32, 32), dtype=np.uint8) for _ in range(3)]

    # 1. Single-pack (unique_chars == True)
    rec_single = StandaloneRecogniser(locr_path, q8_pack1, cache_size=0, use_little_gemm=True)
    assert rec_single._unique_chars is True
    for cell in cells:
        emb = rec_single.encode(cell, bypass_cache=True)
        scores = rec_single._score_prototypes(emb).copy()
        for k in (1, 5, 16, n_protos):
            got = rec_single.predict_topk(cell, top_k=k, bypass_cache=True)
            want = _brute_force_topk(rec_single._entries, scores, k)
            assert got == want

    # Exact tie-breaking check on unique_chars == True
    tied_scores = np.full((n_protos,), 0.5, dtype=np.float32)
    tied_scores[42] = 0.9
    tied_scores[10] = 0.7
    tied_scores[5] = 0.7
    tied_scores[99] = 0.7
    orig_score = rec_single._score_prototypes
    rec_single._score_prototypes = lambda _emb: tied_scores  # type: ignore[method-assign]
    try:
        got_tied = rec_single.predict_topk(cells[0], top_k=3, bypass_cache=True)
        want_tied = _brute_force_topk(rec_single._entries, tied_scores, 3)
        assert got_tied == want_tied
        assert [r["character_id"] for r in got_tied] == [42, 5, 10]
    finally:
        rec_single._score_prototypes = orig_score  # type: ignore[method-assign]

    # 2. Multi-pack (unique_chars == False)
    rec_multi = StandaloneRecogniser(
        locr_path, [q8_pack1, q8_pack2], cache_size=0, use_little_gemm=True
    )
    assert rec_multi._unique_chars is False
    for cell in cells:
        emb = rec_multi.encode(cell, bypass_cache=True)
        scores = rec_multi._score_prototypes(emb).copy()
        for k in (1, 5, 16, 64):
            got = rec_multi.predict_topk(cell, top_k=k, bypass_cache=True)
            want = _brute_force_topk(rec_multi._entries, scores, k)
            assert got == want


def test_standalone_parity_with_pytorch_nano_wide_q8(tmp_path: Path):
    """Export nano_wide q8 model to .locr + .q8pack and verify parity, RAM < 4 MB, and disk < 2 MB."""
    torch.manual_seed(3)
    cfg = V2Config.nano_wide(n_prototypes=50, ternary=True, quant_mode="q8")
    model = RecogniserV2(cfg).eval()

    locr_path = tmp_path / "nano_wide_q8.locr"
    q8_path = tmp_path / "modern_ja.q8pack"
    pack = _make_vocab_pack("modern_ja", 50)

    export_locr(model, locr_path)
    export_q8pack(model.head.weight, pack, q8_path, cos_scale=cfg.cos_scale)
    assert locr_path.stat().st_size < 2_000_000

    rng = np.random.default_rng(3)
    cell_u8 = rng.integers(0, 256, size=(32, 32), dtype=np.uint8)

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
        assert rec.quant_mode == "q8"
        assert len(rec._q8_weights) == 4 * cfg.n_layers
        assert len(rec._t2_weights) == 0

        emb_rt = rec.encode(cell_u8)
        assert emb_rt.shape == (cfg.embed_dim,)
        assert emb_rt.dtype == np.float32
        max_diff = float(np.max(np.abs(emb_pt - emb_rt)))
        assert max_diff < 1e-4, (
            f"use_little_gemm={use_little_gemm}: q8 encode() max abs diff {max_diff:.6g} >= 1e-4"
        )

        topk = rec.predict_topk(cell_u8, top_k=5)
        assert len(topk) == 5
        assert topk[0]["char"] == pt_top1_char
        assert topk[0]["character_id"] == pt_top1_id
        assert topk[0]["script_id"] == "modern_ja"

        mem = rec.memory_footprint_bytes()
        assert mem["backbone_t2_bytes"] == 0
        assert mem["backbone_q8_bytes"] > 0
        assert mem["total_bytes"] < 4_000_000, (
            f"use_little_gemm={use_little_gemm}: resident memory {mem['total_bytes']} >= 4 MB"
        )

