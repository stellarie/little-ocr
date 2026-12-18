"""Tests for little_ocr.v2.curriculum."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from little_ocr.v2.curriculum import (
    expand_head_with_minted,
    mint_new_prototypes,
    run_curriculum_10k,
)
from little_ocr.v2.model import RecogniserV2, V2Config
from little_ocr.v2.render import discover_cjk_fonts
from little_ocr.v2.runtime import StandaloneRecogniser
from little_ocr.v2.shootout import CJK_50_CHARS, filter_cjk_fonts, split_fonts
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
