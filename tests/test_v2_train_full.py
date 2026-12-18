"""End-to-end smoke tests for little_ocr.v2.train_full."""
from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq

from little_ocr.v2.runtime import StandaloneRecogniser
from little_ocr.v2.shootout import CJK_50_CHARS
from little_ocr.v2.train_full import main, run_train_full


def test_train_full_cli_smoke_and_standalone_load(tmp_path: Path) -> None:
    out_dir = tmp_path / "v2_full_smoke"
    main(
        [
            "--arch",
            "nano",
            "--classes",
            "8",
            "--fp32-steps",
            "10",
            "--qat-steps",
            "10",
            "--train-per-class",
            "4",
            "--val-per-class",
            "2",
            "--vertical-p",
            "0.25",
            "--out-dir",
            str(out_dir),
        ]
    )

    locr_path = out_dir / "little_ocr_v2_nano.locr"
    q8pack_path = out_dir / "pan_cjk.q8pack"
    summary_path = out_dir / "summary.json"

    assert locr_path.is_file() and locr_path.stat().st_size > 0
    assert q8pack_path.is_file() and q8pack_path.stat().st_size > 0
    assert summary_path.is_file()

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["arch"] == "nano"
    assert summary["n_classes"] == 8
    assert summary["train_samples"] == 32
    assert summary["val_samples"] == 16
    assert set(summary["val_arms"].keys()) >= {"fp32_acc", "t2_acc", "q8_acc", "t2_drop", "q8_drop"}
    assert summary["exports"]["locr_bytes"] == locr_path.stat().st_size
    assert summary["exports"]["q8pack_bytes"] == q8pack_path.stat().st_size
    assert summary["runtime_check"]["p50_ms"] > 0.0

    rec = StandaloneRecogniser(locr_path, q8pack_path)
    sample = np.zeros((32, 32), dtype=np.uint8)
    preds = rec.predict_topk(sample, top_k=3)
    assert len(preds) == 3
    expected_chars = set(CJK_50_CHARS[:8])
    for pred in preds:
        assert pred["char"] in expected_chars
        assert np.isfinite(pred["score"])


def test_train_full_with_kuzushiji_dir(tmp_path: Path) -> None:
    kuzu_dir = tmp_path / "kkanji2"
    rng = np.random.default_rng(123)
    for ch in CJK_50_CHARS[:2]:
        cp_dir = kuzu_dir / f"U+{ord(ch):04X}"
        cp_dir.mkdir(parents=True, exist_ok=True)
        for book in ("bookA", "bookB"):
            for idx in range(2):
                arr = rng.integers(0, 256, size=(32, 32), dtype=np.uint8)
                Image.fromarray(arr, mode="L").save(cp_dir / f"{book}_{idx}.png")

    out_dir = tmp_path / "v2_full_kuzu"
    summary = run_train_full(
        arch="nano",
        n_classes=8,
        fp32_steps=6,
        qat_steps=6,
        train_per_class=4,
        val_per_class=2,
        vertical_p=0.25,
        kuzushiji_dir=kuzu_dir,
        out_dir=out_dir,
        bench_iters=5,
    )

    assert summary["kuzushiji"]["enabled"] is True
    assert summary["kuzushiji"]["sampled_train"] > 0
    assert summary["kuzushiji"]["matched_val"] > 0
    assert summary["train_samples"] > 32
    assert "val_arms_kuzushiji" in summary
    assert set(summary["val_arms_kuzushiji"].keys()) >= {"fp32_acc", "t2_acc", "q8_acc"}


def test_train_full_with_glyph_atlas_parquet(tmp_path: Path) -> None:
    ga_dir = tmp_path / "glyph_atlas" / "data"
    ga_dir.mkdir(parents=True)

    rng = np.random.default_rng(321)
    img_rows = []
    char_rows = []
    book_rows = []
    for ch in CJK_50_CHARS[:3]:
        for book in ("bk_alpha", "bk_beta", "bk_gamma"):
            arr = rng.integers(0, 256, size=(32, 32), dtype=np.uint8)
            buf = io.BytesIO()
            Image.fromarray(arr, mode="L").save(buf, format="PNG")
            img_rows.append({"bytes": buf.getvalue(), "path": f"images/{book}.png"})
            char_rows.append(ch)
            book_rows.append(book)

    img_struct = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    table = pa.table(
        {
            "image": pa.array(img_rows, type=img_struct),
            "char": pa.array(char_rows, type=pa.string()),
            "book_id": pa.array(book_rows, type=pa.string()),
        }
    )
    pq.write_table(table, ga_dir / "train-00000-of-00001.parquet")

    out_dir = tmp_path / "v2_full_ga"
    summary = run_train_full(
        arch="nano",
        n_classes=8,
        fp32_steps=6,
        qat_steps=6,
        train_per_class=4,
        val_per_class=2,
        vertical_p=0.25,
        glyph_atlas_dir=tmp_path / "glyph_atlas",
        glyph_atlas_max_per_char=3,
        out_dir=out_dir,
        bench_iters=5,
    )

    assert summary["glyph_atlas"]["enabled"] is True
    assert summary["glyph_atlas"]["matched_train"] > 0
    assert summary["glyph_atlas"]["matched_val"] > 0
    assert summary["train_samples"] > 32
    assert "val_arms_glyph_atlas" in summary
    assert set(summary["val_arms_glyph_atlas"].keys()) >= {"fp32_acc", "t2_acc", "q8_acc"}
