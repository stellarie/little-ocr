"""Tests for little_ocr.v2.curriculum."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from little_ocr.v2.curriculum import (
    HARD_CONFUSION_PAIRS,
    build_parser,
    expand_head_with_minted,
    mint_new_prototypes,
    run_curriculum_10k,
)
from little_ocr.v2.export import export_q8pack
from little_ocr.v2.model import RecogniserV2, V2Config
from little_ocr.v2.render import discover_cjk_fonts
from little_ocr.v2.runtime import StandaloneRecogniser
from little_ocr.v2.shootout import CJK_50_CHARS, filter_cjk_fonts, split_fonts
from little_ocr.v2.taxonomy import MODULAR_PACK_NAMES, PrototypeEntry, VocabPack, infer_script_id
from little_ocr.v2.train_full import _get_font_cmap, run_train_full


def test_mint_and_expand_head_preserves_base_and_scales_minted() -> None:
    torch.manual_seed(0)
    base_chars = CJK_50_CHARS[:4]
    new_chars = CJK_50_CHARS[4:7]
    target_chars = base_chars + new_chars

    base_model = RecogniserV2(V2Config.nano(n_prototypes=len(base_chars), ternary=False))
    with torch.no_grad():
        # Give base rows a distinct known norm (~2.5)
        base_model.head.weight.mul_(2.5 / base_model.head.weight.norm(dim=-1, keepdim=True))

    all_fonts = discover_cjk_fonts()
    train_fonts, _ = split_fonts(filter_cjk_fonts(all_fonts))
    font_cmaps = {f: _get_font_cmap(f) for f in train_fonts}

    minted = mint_new_prototypes(
        base_model,
        new_chars=new_chars,
        train_fonts=train_fonts,
        font_cmaps=font_cmaps,
        samples_per_char=2,
        batch_size=4,
        vertical_p=0.15,
        seed=42,
    )
    assert minted.shape == (len(new_chars), base_model.cfg.embed_dim)
    assert minted.dtype == torch.float32
    assert torch.allclose(minted.norm(dim=-1), torch.ones(len(new_chars)), atol=1e-4)

    expanded = expand_head_with_minted(base_model, base_chars, target_chars, minted)
    assert expanded.cfg.n_prototypes == len(target_chars)
    assert expanded.cfg.ternary is False

    # Backbone weights preserved exactly
    for k, v in base_model.state_dict().items():
        if k != "head.weight":
            assert torch.equal(expanded.state_dict()[k], v)

    # Base prototype rows preserved exactly at indices 0..3
    assert torch.allclose(expanded.head.weight[: len(base_chars)], base_model.head.weight)

    # New prototype rows scaled to mean L2 norm of preserved rows (~2.5)
    mean_base_norm = base_model.head.weight.norm(dim=-1).mean()
    new_norms = expanded.head.weight[len(base_chars) :].norm(dim=-1)
    assert torch.allclose(new_norms, mean_base_norm.expand_as(new_norms), atol=1e-4)


def test_curriculum_10k_smoke_8_to_12(tmp_path: Path) -> None:
    base_dir = tmp_path / "base"
    run_train_full(
        arch="nano",
        n_classes=8,
        fp32_steps=5,
        qat_steps=5,
        train_per_class=2,
        val_per_class=1,
        vertical_p=0.15,
        out_dir=base_dir,
        batch_size=8,
        bench_iters=2,
        log_every=0,
        seed=42,
    )

    out_dir = tmp_path / "curriculum_12"
    summary = run_curriculum_10k(
        base_dir=base_dir,
        target_classes=12,
        mint_per_char=2,
        train_per_class=2,
        val_per_class=1,
        head_steps=3,
        joint_steps=3,
        qat_steps=3,
        batch_size=8,
        num_threads=4,
        jepa_lambda=0.10,
        jepa_every=2,
        jepa_mask_ratio=0.0,
        out_dir=out_dir,
        log_every=0,
        seed=42,
        bench_iters=2,
    )

    assert summary["n_base_classes"] == 8
    assert summary["n_new_classes"] == 4
    assert summary["n_classes"] == 12

    zs = summary["zeroshot_val"]
    for key in ("acc", "loss", "old_acc", "old_loss", "new_acc", "new_loss"):
        assert key in zs and math.isfinite(zs[key])

    for arms_key in ("val_arms_all", "val_arms_old", "val_arms_new"):
        arms = summary[arms_key]
        for metric in ("fp32_acc", "t2_acc", "q8_acc", "fp32_loss", "t2_loss", "q8_loss"):
            assert metric in arms and math.isfinite(arms[metric])

    tm = summary["train_metrics"]
    assert tm["qat_distill"] is True
    assert math.isfinite(tm["qat_teacher_student_cos"])
    assert tm["qat_ema_updates"] == 3

    locr_path = out_dir / "little_ocr_v2_nano.locr"
    q8pack_path = out_dir / "pan_cjk.q8pack"
    assert locr_path.is_file() and locr_path.stat().st_size > 0
    assert q8pack_path.is_file() and q8pack_path.stat().st_size > 0
    assert (out_dir / "fp32.pt").is_file()
    assert (out_dir / "t2.pt").is_file()
    assert (out_dir / "summary.json").is_file()

    rec = StandaloneRecogniser(locr_path, q8pack_path)
    assert rec.n_prototypes == 12
    preds = rec.predict_topk(np.zeros((32, 32), dtype=np.uint8), top_k=3)
    assert len(preds) == 3
    for pred in preds:
        assert math.isfinite(pred["score"])


def test_curriculum_nano_wide_hard_pairs_and_modular_packs(tmp_path: Path) -> None:
    parser = build_parser()
    defaults = parser.parse_args(["--base-dir", str(tmp_path)])
    assert defaults.train_per_class == 30
    assert defaults.vertical_p == 0.25
    assert defaults.jepa_cross_view is True
    assert defaults.qat_distill is True
    assert defaults.kl_temp == 3.0
    assert defaults.ema_decay == 0.999
    assert defaults.freeze_t2_frac == 0.15
    assert defaults.hard_extra_per_char == 60
    assert defaults.hard_oversample_factor == 4
    assert defaults.hard_pair_weight == 0.5
    assert defaults.hard_pair_margin == 2.0
    assert defaults.modular_packs is True
    assert HARD_CONFUSION_PAIRS == (
        ("」", "亅"),
        ("ぺ", "べ"),
        ("ー", "一"),
        ("っ", "つ"),
        ("ゃ", "や"),
        ("ょ", "よ"),
        ("シ", "ツ"),
        ("ソ", "ン"),
    )

    base_chars = ("」", "亅", "ぺ", "べ", "ー", "一", "中", "国")
    base_dir = tmp_path / "base_nano_wide"
    base_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(7)
    base_model = RecogniserV2(V2Config.nano_wide(n_prototypes=len(base_chars), ternary=False))
    torch.save(base_model.state_dict(), base_dir / "fp32.pt")
    base_pack = VocabPack(
        name="pan_cjk",
        entries=[
            PrototypeEntry(
                prototype_id=i,
                character_id=ord(ch),
                char=ch,
                script_id=infer_script_id(ch),
                pack_name="pan_cjk",
            )
            for i, ch in enumerate(base_chars)
        ],
    )
    export_q8pack(base_model.head.weight, base_pack, base_dir / "pan_cjk.q8pack")

    out_dir = tmp_path / "curriculum_nano_wide"
    summary = run_curriculum_10k(
        base_dir=base_dir,
        target_classes=12,
        mint_per_char=2,
        train_per_class=2,
        val_per_class=2,
        head_steps=3,
        joint_steps=3,
        qat_steps=3,
        batch_size=8,
        num_threads=4,
        hard_extra_per_char=3,
        hard_oversample_factor=4,
        hard_pair_weight=0.5,
        hard_pair_margin=2.0,
        modular_packs=True,
        out_dir=out_dir,
        log_every=0,
        seed=42,
        bench_iters=2,
    )

    assert summary["arch"] == "nano_wide"
    assert summary["n_base_classes"] == 8
    assert summary["n_classes"] == 12
    n_hard = len(summary["hard_focus"]["hard_chars_present"])
    assert n_hard >= 6
    assert summary["hard_focus"]["extra_samples"] == n_hard * 3
    assert summary["train_samples"] == 12 * 2 + n_hard * 3
    # Each hard class has (2 + 3) = 5 samples -> repeated (4 - 1) = 3x extra
    assert summary["hard_focus"]["pool_size"] == summary["train_samples"] + n_hard * 5 * 3
    expected_pairs = [("」", "亅"), ("ぺ", "べ"), ("ー", "一")]
    assert len(summary["hard_focus"]["active_pairs"]) == len(expected_pairs)

    hard_val = summary["hard_pairs_val"]
    for a, b in expected_pairs:
        key = f"{a}/{b}"
        assert key in hard_val
        entry = hard_val[key]
        assert entry["n_samples"] == 4
        for metric in ("fp32_acc", "t2_acc", "fp32_confusion_rate", "t2_confusion_rate"):
            assert math.isfinite(entry[metric])

    locr_path = out_dir / "little_ocr_v2_nano_wide.locr"
    assert locr_path.is_file() and locr_path.stat().st_size > 0
    packs_meta = summary["exports"]["modular_packs"]
    assert set(packs_meta.keys()) == set(MODULAR_PACK_NAMES)
    for pack_name in MODULAR_PACK_NAMES:
        pack_file = out_dir / "packs" / f"{pack_name}.q8pack"
        assert pack_file.is_file() and pack_file.stat().st_size > 0


def test_curriculum_kuzushiji_parquet_loading_and_val_split(tmp_path: Path) -> None:
    import io
    from PIL import Image
    import pyarrow as pa
    import pyarrow.parquet as pq

    parser = build_parser()
    parsed = parser.parse_args(
        [
            "--base-dir",
            str(tmp_path),
            "--kuzushiji-parquet-dir",
            str(tmp_path / "kuzu_pq"),
            "--kuzushiji-parquet-max-per-char",
            "4",
        ]
    )
    assert parsed.kuzushiji_parquet_dir == tmp_path / "kuzu_pq"
    assert parsed.kuzushiji_parquet_max_per_char == 4

    base_chars = ("」", "亅", "ぺ", "べ", "ー", "一", "中", "国")
    base_dir = tmp_path / "base"
    base_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(11)
    base_model = RecogniserV2(V2Config.nano(n_prototypes=len(base_chars), ternary=False))
    torch.save(base_model.state_dict(), base_dir / "fp32.pt")
    base_pack = VocabPack(
        name="pan_cjk",
        entries=[
            PrototypeEntry(
                prototype_id=i,
                character_id=ord(ch),
                char=ch,
                script_id=infer_script_id(ch),
                pack_name="pan_cjk",
            )
            for i, ch in enumerate(base_chars)
        ],
    )
    export_q8pack(base_model.head.weight, base_pack, base_dir / "pan_cjk.q8pack")

    kuzu_dir = tmp_path / "kuzu_pq"
    kuzu_dir.mkdir(parents=True, exist_ok=True)
    img_bytes_list: list[dict[str, bytes]] = []
    chars_list: list[str] = []
    books_list: list[str] = []
    for book_idx in range(4):
        for ch in ("中", "国", "一"):
            buf = io.BytesIO()
            Image.new("L", (32, 32), color=50 + book_idx * 20).save(buf, format="PNG")
            img_bytes_list.append({"bytes": buf.getvalue()})
            chars_list.append(ch)
            books_list.append(f"book_{book_idx:02d}")
    table = pa.table(
        {
            "image": img_bytes_list,
            "char": chars_list,
            "book_id": books_list,
        }
    )
    pq.write_table(table, kuzu_dir / "train-00000-of-00001.parquet")

    out_dir = tmp_path / "curriculum_kuzu"
    summary = run_curriculum_10k(
        base_dir=base_dir,
        target_classes=8,
        mint_per_char=1,
        train_per_class=2,
        val_per_class=1,
        head_steps=2,
        joint_steps=2,
        qat_steps=2,
        batch_size=8,
        num_threads=4,
        hard_extra_per_char=0,
        modular_packs=False,
        kuzushiji_parquet_dir=kuzu_dir,
        kuzushiji_parquet_max_per_char=4,
        out_dir=out_dir,
        log_every=0,
        seed=42,
        bench_iters=2,
    )

    kp = summary["kuzushiji_parquet"]
    assert kp["enabled"] is True
    assert kp["matched_train"] > 0
    assert kp["matched_val"] > 0
    assert kp["matched_train"] + kp["matched_val"] == 12
    assert summary["train_samples"] == 8 * 2 + kp["matched_train"]
    assert "val_arms_kuzushiji_parquet" in summary
    for metric in ("fp32_acc", "t2_acc", "q8_acc", "fp32_loss", "t2_loss", "q8_loss"):
        assert math.isfinite(summary["val_arms_kuzushiji_parquet"][metric])


def test_curriculum_include_punct_alphanum(tmp_path: Path) -> None:
    parser = build_parser()
    defaults = parser.parse_args(["--base-dir", str(tmp_path)])
    assert defaults.include_punct_alphanum is False
    enabled = parser.parse_args(["--base-dir", str(tmp_path), "--include-punct-alphanum"])
    assert enabled.include_punct_alphanum is True

    base_chars = ("あ", "い", "一", "中")
    base_dir = tmp_path / "base_punct"
    base_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(17)
    base_model = RecogniserV2(V2Config.nano(n_prototypes=len(base_chars), ternary=False))
    torch.save(base_model.state_dict(), base_dir / "fp32.pt")
    base_pack = VocabPack(
        name="pan_cjk",
        entries=[
            PrototypeEntry(
                prototype_id=i,
                character_id=ord(ch),
                char=ch,
                script_id=infer_script_id(ch),
                pack_name="pan_cjk",
            )
            for i, ch in enumerate(base_chars)
        ],
    )
    export_q8pack(base_model.head.weight, base_pack, base_dir / "pan_cjk.q8pack")

    out_dir = tmp_path / "curriculum_punct"
    summary = run_curriculum_10k(
        base_dir=base_dir,
        target_classes=12,
        mint_per_char=1,
        train_per_class=1,
        val_per_class=1,
        head_steps=2,
        joint_steps=2,
        qat_steps=2,
        batch_size=8,
        num_threads=4,
        hard_extra_per_char=0,
        modular_packs=False,
        include_punct_alphanum=True,
        out_dir=out_dir,
        log_every=0,
        seed=42,
        bench_iters=2,
    )

    # Expanded beyond target_classes=12 to include all font-supported punct/alphanum chars
    assert summary["n_base_classes"] == 4
    assert summary["n_classes"] > 100
    assert summary["hard_focus"]["pool_size"] > summary["train_samples"]

    pv = summary["punct_alphanum_val"]
    assert pv["count"] == summary["n_new_classes"]
    for metric in ("fp32_acc", "t2_acc", "q8_acc"):
        assert metric in pv and math.isfinite(pv[metric])


def test_curriculum_vn_punct_margin_cooldown_and_cli_flags(tmp_path: Path) -> None:
    from little_ocr.v2.curriculum import VN_PUNCT_EXTRA

    assert len(VN_PUNCT_EXTRA) == len(set(VN_PUNCT_EXTRA))
    for ch in ("，", "—", "―", "“", "”", "々", "〜", "～", "【", "】", "0", "A", "z"):
        assert ch in VN_PUNCT_EXTRA

    parser = build_parser()
    defaults = parser.parse_args(["--base-dir", str(tmp_path)])
    assert defaults.quant_mode == "t2"
    assert defaults.vn_punct_alphanum is False
    assert defaults.margin_cooldown_frac == 0.0

    custom = parser.parse_args(
        [
            "--base-dir",
            str(tmp_path),
            "--quant-mode",
            "q8",
            "--vn-punct-alphanum",
            "--margin-cooldown-frac",
            "0.15",
            "--kl-temp",
            "1.2",
            "--label-smoothing",
            "0.0",
            "--hard-pair-weight",
            "0.0",
        ]
    )
    assert custom.quant_mode == "q8"
    assert custom.vn_punct_alphanum is True
    assert custom.margin_cooldown_frac == 0.15
    assert custom.kl_temp == 1.2
    assert custom.label_smoothing == 0.0
    assert custom.hard_pair_weight == 0.0

    base_chars = ("あ", "い", "一", "中")
    base_dir = tmp_path / "base_vn"
    base_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(23)
    base_model = RecogniserV2(V2Config.nano(n_prototypes=len(base_chars), ternary=False))
    torch.save(base_model.state_dict(), base_dir / "fp32.pt")
    base_pack = VocabPack(
        name="pan_cjk",
        entries=[
            PrototypeEntry(
                prototype_id=i,
                character_id=ord(ch),
                char=ch,
                script_id=infer_script_id(ch),
                pack_name="pan_cjk",
            )
            for i, ch in enumerate(base_chars)
        ],
    )
    export_q8pack(base_model.head.weight, base_pack, base_dir / "pan_cjk.q8pack")

    out_dir = tmp_path / "curriculum_vn"
    summary = run_curriculum_10k(
        base_dir=base_dir,
        target_classes=12,
        mint_per_char=1,
        train_per_class=1,
        val_per_class=1,
        head_steps=2,
        joint_steps=4,
        qat_steps=2,
        batch_size=8,
        num_threads=4,
        kl_temp=1.2,
        label_smoothing=0.0,
        hard_extra_per_char=0,
        hard_pair_weight=0.0,
        modular_packs=False,
        vn_punct_alphanum=True,
        margin_cooldown_frac=0.25,
        out_dir=out_dir,
        log_every=0,
        seed=42,
        bench_iters=2,
    )

    assert summary["quant_mode"] == "t2"
    assert summary["n_base_classes"] == 4
    assert summary["n_classes"] > 60
    assert summary["punct_alphanum_val"]["count"] == summary["n_new_classes"]
