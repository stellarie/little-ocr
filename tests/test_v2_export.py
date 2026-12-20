"""Deterministic tests for .locr / .q8pack binary export and t2/q8 parity."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from little_ocr.v2.export import (
    export_locr,
    export_modular_q8packs,
    export_q8pack,
    load_locr,
    load_q8pack,
    main as export_cli_main,
    pack_t2_matrix,
    unpack_t2_matrix,
    verify_little_infer_parity,
)
from little_ocr.v2.model import RecogniserV2, V2Config
from little_ocr.v2.quant import ternary_weight_ste
from little_ocr.v2.runtime import StandaloneRecogniser
from little_ocr.v2.taxonomy import (
    MODULAR_PACK_NAMES,
    PUNCT_ALPHANUM_CHARS,
    PrototypeEntry,
    VocabPack,
    big5_level1_chars,
    build_modular_pack_charsets,
    gb2312_chars,
    infer_script_id,
)


def _make_vocab_pack(n_prototypes: int) -> VocabPack:
    entries = [
        PrototypeEntry(
            prototype_id=i,
            character_id=i,
            char=chr(0x4E00 + i),
            script_id="modern_ja",
            pack_name="test_pack",
        )
        for i in range(n_prototypes)
    ]
    return VocabPack(name="test_pack", entries=entries)


def test_pack_unpack_t2_exact_parity() -> None:
    torch.manual_seed(42)
    out_f, in_f = 256, 128
    w = torch.randn(out_f, in_f) * 0.05

    packed, scales = pack_t2_matrix(w.numpy())
    assert len(packed) == out_f * in_f // 4
    assert scales.dtype == np.float16
    assert scales.shape == (out_f, in_f // 128)

    unpacked = unpack_t2_matrix(packed, scales, out_f, in_f)
    ref = ternary_weight_ste(w).numpy()
    max_diff = float(np.max(np.abs(unpacked - ref)))
    assert max_diff < 1e-5, f"t2 unpack max diff {max_diff} >= 1e-5"


def test_export_load_locr_nano_under_300kb(tmp_path: Path) -> None:
    torch.manual_seed(7)
    cfg = V2Config.nano(n_prototypes=50, ternary=True)
    model = RecogniserV2(cfg)

    locr_path = tmp_path / "nano.locr"
    meta = export_locr(model, locr_path)
    assert locr_path.is_file()
    assert meta["file_bytes"] < 300_000, f"Expected <300 KB, got {meta['file_bytes']} B"

    header, tensors = load_locr(locr_path)
    assert header["format"] == "locr"
    assert header["version"] == 1
    assert header["config"]["hidden"] == 128
    assert header["config"]["ternary"] is True
    assert "patch_embed.weight" in tensors
    assert "blocks.0.attn.qkv.weight" in tensors
    assert np.allclose(
        tensors["patch_embed.weight"],
        model.patch_embed.weight.detach().numpy(),
        atol=0.0,
    )


def test_export_load_q8pack_136b_per_proto(tmp_path: Path) -> None:
    torch.manual_seed(13)
    n_proto, embed_dim = 50, 128
    head_w = torch.randn(n_proto, embed_dim) * 0.1
    pack = _make_vocab_pack(n_proto)

    q8_path = tmp_path / "test.q8pack"
    meta = export_q8pack(head_w, pack, q8_path, cos_scale=24.0)
    assert meta["bytes_per_prototype"] == 136
    assert meta["payload_bytes"] == n_proto * 136

    header, wq, ws = load_q8pack(q8_path)
    assert header["pack_name"] == "test_pack"
    assert header["embed_dim"] == embed_dim
    assert header["cos_scale"] == 24.0
    assert len(header["entries"]) == n_proto
    assert wq.dtype == np.int8 and wq.shape == (n_proto, embed_dim)
    assert ws.dtype == np.float16 and ws.shape == (n_proto, embed_dim // 32)

    # Cosine similarity > 0.999 against L2-normalized fp32 prototypes
    w_ref = F.normalize(head_w, dim=-1).numpy()
    w_deq = (wq.astype(np.float32).reshape(n_proto, 4, 32) * ws.astype(np.float32)[:, :, None]).reshape(
        n_proto, embed_dim
    )
    w_deq_norm = w_deq / np.linalg.norm(w_deq, axis=-1, keepdims=True)
    min_cos = float(np.min(np.sum(w_ref * w_deq_norm, axis=-1)))
    assert min_cos > 0.999, f"min cosine {min_cos} <= 0.999"


def test_verify_little_infer_parity(tmp_path: Path) -> None:
    torch.manual_seed(99)
    cfg = V2Config.nano(n_prototypes=50, ternary=True)
    model = RecogniserV2(cfg)
    pack = _make_vocab_pack(50)

    locr_path = tmp_path / "nano.locr"
    q8_path = tmp_path / "nano.q8pack"
    export_locr(model, locr_path)
    export_q8pack(model.head.weight, pack, q8_path, cos_scale=cfg.cos_scale)

    report = verify_little_infer_parity(model, locr_path, q8_path)
    assert report["passed"] is True, f"Parity failed: {report}"
    assert report["max_t2_weight_diff"] < 1e-5
    assert report["q8_prototype_min_cosine"] > 0.999
    assert report["max_embedding_diff"] < 1e-4
    assert report["max_logit_diff"] < 1e-3
    assert report["locr_bytes"] < 300_000


def test_export_locr_nano_wide_parity_with_little_infer(tmp_path: Path) -> None:
    torch.manual_seed(101)
    cfg = V2Config.nano_wide(n_prototypes=50, ternary=True)
    model = RecogniserV2(cfg)
    pack = _make_vocab_pack(50)

    locr_path = tmp_path / "nano_wide.locr"
    q8_path = tmp_path / "nano_wide.q8pack"
    export_locr(model, locr_path)
    export_q8pack(model.head.weight, pack, q8_path, cos_scale=cfg.cos_scale)

    report = verify_little_infer_parity(model, locr_path, q8_path)
    assert report["passed"] is True, f"Parity failed: {report}"
    assert report["max_t2_weight_diff"] < 1e-5
    assert report["q8_prototype_min_cosine"] > 0.999
    assert report["max_embedding_diff"] < 1e-4
    assert report["max_logit_diff"] < 1e-3
    assert report["locr_bytes"] < 750_000
    if report["gemm_dll_found"]:
        assert report["gemm_t2_max_diff"] is not None and report["gemm_t2_max_diff"] < 1e-4
        assert report["gemm_q8_max_diff"] is not None and report["gemm_q8_max_diff"] < 1e-2


def test_export_modular_q8packs_and_multipack_runtime(tmp_path: Path) -> None:
    assert len(gb2312_chars(level1_only=True)) == 3755
    assert len(big5_level1_chars()) == 5401

    assert infer_script_id("あ") == "modern_ja"
    assert infer_script_id("ー") == "modern_ja"
    assert infer_script_id("。") == "modern_ja"
    assert infer_script_id("専") == "modern_ja"  # KANJI_L1
    assert infer_script_id("专") == "modern_zh_sc"  # GB2312-only simplified
    assert infer_script_id("丟") == "modern_zh_tc"  # Big5-only traditional

    # Mix kana/punct, shared L1+GB2312 kanji, L1-only, L2-only, GB2312-only, Big5-only (+ duplicate)
    trained_chars = [
        "あ", "ア", "ー", "。", "、",
        "一", "丁", "七",          # shared KANJI_L1 + GB2312
        "両", "乗", "亜",          # KANJI_L1 not in GB2312/Big5
        "丗", "丱", "丼",          # KANJI_L2 not in GB2312/Big5
        "专", "业", "东",          # GB2312 only
        "丟", "佈", "佔",          # Big5 Level 1 only
        "あ",                      # duplicate should be deduplicated preserving order
    ]
    dedup_chars = tuple(dict.fromkeys(trained_chars))
    charsets = build_modular_pack_charsets(trained_chars)
    assert tuple(charsets.keys()) == MODULAR_PACK_NAMES
    assert charsets["pan_cjk_10k"] == dedup_chars
    assert charsets["jp_core"] == ("あ", "ア", "ー", "。", "、", "一", "丁", "七", "両", "乗", "亜")
    assert charsets["jp_extended"] == (
        "あ", "ア", "ー", "。", "、", "一", "丁", "七", "両", "乗", "亜", "丗", "丱", "丼"
    )
    assert charsets["zh_sc"] == ("。", "、", "一", "丁", "七", "专", "业", "东")
    assert charsets["zh_tc"] == ("。", "、", "一", "丁", "七", "丟", "佈", "佔")

    torch.manual_seed(2026)
    cfg = V2Config.nano(n_prototypes=len(dedup_chars), ternary=True)
    model = RecogniserV2(cfg).eval()
    locr_path = tmp_path / "nano.locr"
    export_locr(model, locr_path)

    packs_dir = tmp_path / "packs"
    summary = export_modular_q8packs(
        model.head.weight,
        dedup_chars,
        packs_dir,
        cos_scale=cfg.cos_scale,
    )
    assert set(summary.keys()) == set(MODULAR_PACK_NAMES)

    expected_fixed_scripts = {
        "jp_core": "modern_ja",
        "jp_extended": "modern_ja",
        "zh_sc": "modern_zh_sc",
        "zh_tc": "modern_zh_tc",
    }
    for pack_name in MODULAR_PACK_NAMES:
        pack_path = packs_dir / f"{pack_name}.q8pack"
        assert pack_path.is_file()
        meta = summary[pack_name]
        assert meta["n_prototypes"] == len(charsets[pack_name])
        assert meta["file_bytes"] == pack_path.stat().st_size

        hdr, wq, ws = load_q8pack(pack_path)
        assert hdr["pack_name"] == pack_name
        assert hdr["n_prototypes"] == len(charsets[pack_name])
        assert wq.shape == (len(charsets[pack_name]), cfg.embed_dim)
        assert ws.shape == (len(charsets[pack_name]), cfg.embed_dim // 32)
        assert [e["char"] for e in hdr["entries"]] == list(charsets[pack_name])
        assert [e["prototype_id"] for e in hdr["entries"]] == list(range(len(charsets[pack_name])))
        assert all(e["character_id"] == ord(e["char"]) for e in hdr["entries"])
        if pack_name in expected_fixed_scripts:
            assert all(e["script_id"] == expected_fixed_scripts[pack_name] for e in hdr["entries"])
        else:
            assert all(e["script_id"] == infer_script_id(e["char"]) for e in hdr["entries"])

    # Load jp_core + zh_sc simultaneously and compare against pan_cjk_10k
    rec_multi = StandaloneRecogniser(
        locr_path,
        [packs_dir / "jp_core.q8pack", packs_dir / "zh_sc.q8pack"],
        use_little_gemm=True,
    )
    rec_full = StandaloneRecogniser(
        locr_path,
        packs_dir / "pan_cjk_10k.q8pack",
        use_little_gemm=True,
    )

    union_chars = set(charsets["jp_core"]) | set(charsets["zh_sc"])
    assert rec_multi.n_prototypes == len(charsets["jp_core"]) + len(charsets["zh_sc"])
    unique_cids = {cid for cid, _, _ in rec_multi._entries}
    assert len(unique_cids) == len(union_chars)
    assert unique_cids == {ord(ch) for ch in union_chars}

    rng = np.random.default_rng(7)
    cell_u8 = rng.integers(0, 256, size=(32, 32), dtype=np.uint8)

    topk_multi = rec_multi.predict_topk(cell_u8, top_k=len(union_chars))
    topk_full = rec_full.predict_topk(cell_u8, top_k=len(dedup_chars))
    assert len(topk_multi) == len(union_chars)
    assert len({row["character_id"] for row in topk_multi}) == len(union_chars)

    full_scores = {row["char"]: row["score"] for row in topk_full}
    for row in topk_multi:
        assert np.isfinite(row["score"])
        assert row["character_id"] == ord(row["char"])
        assert abs(row["score"] - full_scores[row["char"]]) < 1e-5

    # Verify CLI entrypoint (--run-dir -> <run-dir>/packs)
    run_dir = tmp_path / "run_demo"
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), run_dir / "t2.pt")
    (run_dir / "pan_cjk.q8pack").write_bytes((packs_dir / "pan_cjk_10k.q8pack").read_bytes())
    export_cli_main(["--run-dir", str(run_dir), "--packs", "jp_core", "zh_sc"])
    assert (run_dir / "packs" / "jp_core.q8pack").is_file()
    assert (run_dir / "packs" / "zh_sc.q8pack").is_file()
    assert not (run_dir / "packs" / "zh_tc.q8pack").exists()


def test_punct_alphanum_in_all_modular_packs() -> None:
    assert len(PUNCT_ALPHANUM_CHARS) == len(set(PUNCT_ALPHANUM_CHARS))
    # All printable ASCII 0x21..0x7E except '`' (lookalike removed) + fullwidth alphanum (62) + CJK/JP punct
    for cp in (*range(0x21, 0x7F), *range(0xFF10, 0xFF1A), *range(0xFF21, 0xFF3B), *range(0xFF41, 0xFF5B)):
        if chr(cp) == "`":
            continue
        assert chr(cp) in PUNCT_ALPHANUM_CHARS
    for ch in PUNCT_ALPHANUM_CHARS:
        assert infer_script_id(ch) == "modern_ja"

    sample_punct = ("0", "A", "z", "!", "０", "Ａ", "ｚ", "。", "【", "々", "ヶ")
    trained_chars = [
        "あ",
        *sample_punct,
        "一",
        "专",
        "丟",
    ]
    charsets = build_modular_pack_charsets(trained_chars)
    for pack_name in ("jp_core", "jp_extended", "zh_sc", "zh_tc", "pan_cjk_10k"):
        pack_chars = charsets[pack_name]
        present = tuple(ch for ch in pack_chars if ch in sample_punct)
        assert present == sample_punct, f"{pack_name} missing or reordered punct/alphanum: {present}"


def test_export_load_locr_nano_wide_q8_and_parity(tmp_path: Path) -> None:
    torch.manual_seed(404)
    cfg = V2Config.nano_wide(n_prototypes=50, ternary=True, quant_mode="q8")
    model = RecogniserV2(cfg).eval()
    pack = _make_vocab_pack(50)

    est = model.estimate_bytes()
    assert est["t2_backbone_bytes"] == 0
    assert est["q8_backbone_bytes"] > 0

    locr_path = tmp_path / "nano_wide_q8.locr"
    q8_path = tmp_path / "nano_wide_q8.q8pack"
    meta = export_locr(model, locr_path)
    export_q8pack(model.head.weight, pack, q8_path, cos_scale=cfg.cos_scale)

    assert meta["t2_bytes"] == 0
    assert meta["q8_bytes"] == est["q8_backbone_bytes"]
    assert meta["file_bytes"] < 2_000_000, f"Expected <2 MB .locr, got {meta['file_bytes']} B"

    header, tensors = load_locr(locr_path)
    assert header["config"]["quant_mode"] == "q8"
    q8_entries = [e for e in header["tensors"] if e["format"] == "q8"]
    assert len(q8_entries) == 4 * cfg.n_layers
    assert all(e["format"] != "t2" for e in header["tensors"])
    assert tensors["blocks.0.attn.qkv.weight.packed"].dtype == np.int8
    assert tensors["blocks.0.attn.qkv.weight.scales"].dtype == np.float16

    report = verify_little_infer_parity(model, locr_path, q8_path)
    assert report["passed"] is True, f"q8 parity failed: {report}"
    assert report["max_t2_weight_diff"] < 1e-5
    assert report["max_embedding_diff"] < 1e-4
    assert report["max_logit_diff"] < 1e-3
