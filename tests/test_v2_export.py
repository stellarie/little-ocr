"""Deterministic tests for .locr / .q8pack binary export and t2/q8 parity."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from little_ocr.v2.export import (
    export_locr,
    export_q8pack,
    load_locr,
    load_q8pack,
    pack_t2_matrix,
    unpack_t2_matrix,
    verify_little_infer_parity,
)
from little_ocr.v2.model import RecogniserV2, V2Config
from little_ocr.v2.quant import ternary_weight_ste
from little_ocr.v2.taxonomy import PrototypeEntry, VocabPack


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
