"""End-to-end smoke tests for little_ocr.v2.train_full."""
from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq

from little_ocr.v2.datasets import KMNIST_CHARS
from little_ocr.v2.render import discover_cjk_fonts
from little_ocr.v2.runtime import StandaloneRecogniser
from little_ocr.v2.shootout import CJK_50_CHARS, filter_cjk_fonts, split_fonts
from little_ocr.v2.taxonomy import MODULAR_PACK_NAMES, big5_level1_chars, gb2312_chars
from little_ocr.v2.train_full import (
    REQUIRED_KANA_PUNCT_82,
    _get_font_cmap,
    _make_v2_config,
    _select_training_chars,
    build_parser,
    main,
    run_train_full,
)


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
    fp32_ckpt = out_dir / "fp32.pt"
    t2_ckpt = out_dir / "t2.pt"

    assert locr_path.is_file() and locr_path.stat().st_size > 0
    assert q8pack_path.is_file() and q8pack_path.stat().st_size > 0
    assert fp32_ckpt.is_file() and fp32_ckpt.stat().st_size > 0
    assert t2_ckpt.is_file() and t2_ckpt.stat().st_size > 0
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
    expected_chars = set(KMNIST_CHARS[:8])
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
        include_kana=False,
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
        include_kana=False,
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


def test_train_full_with_kmnist_parquet(tmp_path: Path) -> None:
    km_dir = tmp_path / "kmnist" / "data"
    km_dir.mkdir(parents=True)

    rng = np.random.default_rng(777)
    img_struct = pa.struct([("bytes", pa.binary()), ("path", pa.string())])

    def _write_split(filename: str, per_label: int) -> None:
        img_rows = []
        label_rows = []
        for label in range(3):
            for idx in range(per_label):
                arr = rng.integers(0, 256, size=(28, 28), dtype=np.uint8)
                buf = io.BytesIO()
                Image.fromarray(arr, mode="L").save(buf, format="PNG")
                img_rows.append({"bytes": buf.getvalue(), "path": f"{filename}_{label}_{idx}.png"})
                label_rows.append(label)
        table = pa.table(
            {
                "image": pa.array(img_rows, type=img_struct),
                "label": pa.array(label_rows, type=pa.int64()),
            }
        )
        pq.write_table(table, km_dir / filename)

    _write_split("train-00000-of-00001.parquet", per_label=5)
    _write_split("test-00000-of-00001.parquet", per_label=2)

    out_dir = tmp_path / "v2_full_kmnist"
    summary = run_train_full(
        arch="nano",
        n_classes=12,
        fp32_steps=6,
        qat_steps=6,
        train_per_class=4,
        val_per_class=2,
        vertical_p=0.25,
        include_kana=True,
        kmnist_dir=tmp_path / "kmnist",
        kmnist_max_per_char=3,
        out_dir=out_dir,
        bench_iters=5,
    )

    assert summary["include_kana"] is True
    assert summary["kmnist"]["enabled"] is True
    assert summary["kmnist"]["matched_train"] == 9
    assert summary["kmnist"]["matched_val"] == 6
    assert summary["train_samples"] == 12 * 4 + 9
    assert "val_arms_kmnist" in summary
    assert set(summary["val_arms_kmnist"].keys()) >= {"fp32_acc", "t2_acc", "q8_acc"}

    summary_disk = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert "val_arms_kmnist" in summary_disk


def test_select_training_chars_pan_cjk_10k_and_init_from(tmp_path: Path) -> None:
    cjk_fonts = filter_cjk_fonts(discover_cjk_fonts())
    train_fonts, val_fonts = split_fonts(cjk_fonts)

    chars_10k = _select_training_chars(10000, train_fonts, val_fonts, include_kana=True)
    assert len(chars_10k) == 10000
    assert len(set(chars_10k)) == 10000

    train_cmaps = [_get_font_cmap(f) for f in train_fonts]
    val_cmaps = [_get_font_cmap(f) for f in val_fonts]
    min_train = min(2, len(train_fonts))
    for ch in chars_10k[:200] + chars_10k[-200:]:
        cp = ord(ch)
        assert sum(1 for cmap in train_cmaps if cp in cmap) >= min_train
        assert sum(1 for cmap in val_cmaps if cp in cmap) >= 1

    # Warm-start from 8-class fp32.pt into 12-class run
    out_small = tmp_path / "small"
    run_train_full(
        arch="nano",
        n_classes=8,
        fp32_steps=4,
        qat_steps=4,
        train_per_class=2,
        val_per_class=1,
        out_dir=out_small,
        bench_iters=3,
    )
    out_large = tmp_path / "large"
    summary_large = run_train_full(
        arch="nano",
        n_classes=12,
        fp32_steps=4,
        qat_steps=4,
        train_per_class=2,
        val_per_class=1,
        out_dir=out_large,
        init_from=out_small / "fp32.pt",
        bench_iters=3,
    )
    assert summary_large["n_classes"] == 12
    assert (out_large / "fp32.pt").is_file()
    assert (out_large / "t2.pt").is_file()


def test_required_82_kana_punct_in_3200_vocab() -> None:
    assert len(REQUIRED_KANA_PUNCT_82) == 82
    assert len(set(REQUIRED_KANA_PUNCT_82)) == 82

    cjk_fonts = filter_cjk_fonts(discover_cjk_fonts())
    train_fonts, val_fonts = split_fonts(cjk_fonts)
    chars_3200 = _select_training_chars(3200, train_fonts, val_fonts, include_kana=True)

    assert len(chars_3200) == 3200
    vocab_set = set(chars_3200)
    missing = [ch for ch in REQUIRED_KANA_PUNCT_82 if ch not in vocab_set]
    assert missing == [], f"Missing required kana/punct chars: {''.join(missing)}"


def test_train_full_cli_jepa_flags_and_summary(tmp_path: Path) -> None:
    parser = build_parser()
    defaults = parser.parse_args([])
    assert defaults.jepa_lambda == 0.0
    assert defaults.jepa_mask_ratio == 0.25
    assert defaults.jepa_cross_view is True

    parsed = parser.parse_args(
        ["--jepa-lambda", "0.5", "--jepa-mask-ratio", "0.3", "--no-jepa-cross-view"]
    )
    assert parsed.jepa_lambda == 0.5
    assert parsed.jepa_mask_ratio == 0.3
    assert parsed.jepa_cross_view is False

    out_dir = tmp_path / "v2_full_jepa"
    main(
        [
            "--arch",
            "nano",
            "--classes",
            "8",
            "--fp32-steps",
            "6",
            "--qat-steps",
            "6",
            "--train-per-class",
            "4",
            "--val-per-class",
            "2",
            "--jepa-lambda",
            "0.5",
            "--jepa-mask-ratio",
            "0.25",
            "--no-jepa-cross-view",
            "--out-dir",
            str(out_dir),
        ]
    )

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["train_cfg"]["jepa_lambda"] == 0.5
    assert summary["train_cfg"]["jepa_mask_ratio"] == 0.25
    assert summary["train_cfg"]["jepa_cross_view"] is False
    assert (out_dir / "little_ocr_v2_nano.locr").is_file()
    assert (out_dir / "pan_cjk.q8pack").is_file()


def test_select_training_chars_9500_includes_gb2312_and_big5_and_nano_wide_cfg(
    tmp_path: Path,
) -> None:
    cfg_nw = _make_v2_config("nano_wide", 10000, ternary=False)
    assert cfg_nw.hidden == 192
    assert cfg_nw.n_heads == 6
    assert cfg_nw.ffn == 384
    assert cfg_nw.embed_dim == 128
    assert cfg_nw.n_prototypes == 10000

    cjk_fonts = filter_cjk_fonts(discover_cjk_fonts())
    train_fonts, val_fonts = split_fonts(cjk_fonts)
    chars_9500 = _select_training_chars(9500, train_fonts, val_fonts, include_kana=True)
    assert len(chars_9500) == 9500
    vocab_set = set(chars_9500)

    train_cmaps = [_get_font_cmap(f) for f in train_fonts]
    val_cmaps = [_get_font_cmap(f) for f in val_fonts]
    min_train = min(2, len(train_fonts))

    def _supported(ch: str) -> bool:
        cp = ord(ch)
        return (
            sum(1 for cmap in train_cmaps if cp in cmap) >= min_train
            and sum(1 for cmap in val_cmaps if cp in cmap) >= 1
        )

    gb_supported = [ch for ch in gb2312_chars(level1_only=True) if _supported(ch)]
    big5_supported = [ch for ch in big5_level1_chars() if _supported(ch)]
    assert len(gb_supported) > 3500
    assert len(big5_supported) > 5000
    assert all(ch in vocab_set for ch in gb_supported)
    assert all(ch in vocab_set for ch in big5_supported)

    parser = build_parser()
    parsed = parser.parse_args(["--arch", "nano_wide", "--qat-distill", "--modular-packs"])
    assert parsed.arch == "nano_wide"
    assert parsed.qat_distill is True
    assert parsed.modular_packs is True

    out_dir = tmp_path / "v2_nano_wide_distill"
    summary = run_train_full(
        arch="nano_wide",
        n_classes=12,
        fp32_steps=4,
        qat_steps=4,
        train_per_class=2,
        val_per_class=1,
        qat_distill=True,
        kl_temp=3.0,
        ema_decay=0.999,
        modular_packs=True,
        out_dir=out_dir,
        bench_iters=2,
    )
    assert summary["arch"] == "nano_wide"
    assert summary["train_cfg"]["qat_distill"] is True
    assert "t2_teacher_cos" in summary["train_metrics"]
    assert (out_dir / "little_ocr_v2_nano_wide.locr").is_file()
    packs_meta = summary["exports"]["modular_packs"]
    assert "jp_core" in packs_meta and "pan_cjk_10k" in packs_meta
    for name in packs_meta:
        assert name in MODULAR_PACK_NAMES
        assert (out_dir / "packs" / f"{name}.q8pack").is_file()
