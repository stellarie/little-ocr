"""50-class CJK Nano fp32 vs t2 + q8 shootout for little-ocr v2."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from .eval import check_promotion, evaluate_arms
from .model import RecogniserV2, V2Config
from .render import AugmentConfig, discover_cjk_fonts, render_glyph
from .train import TrainConfig, train_steps

# 50 common CJK kanji/hanzi supported across JP/CN/KR system fonts.
CJK_50_CHARS: tuple[str, ...] = tuple(
    "一二三四五六七八九十"
    "日月火水木金土山川田"
    "人口手目耳心大小中上"
    "下左右前後上下内外東"
    "西南北春夏秋冬風雨電"
)
# Ensure 50 unique characters (replace duplicate 上下 with 花草).
CJK_50_CHARS = tuple(
    "一二三四五六七八九十"
    "日月火水木金土山川田"
    "人口手目耳心大小中上"
    "下左右前後花草内外東"
    "西南北春夏秋冬風雨電"
)

_CJK_FONT_HINTS: tuple[str, ...] = (
    "yugoth",
    "yumin",
    "meiryo",
    "msgothic",
    "msmincho",
    "msyh",
    "msjh",
    "simsun",
    "simhei",
    "simkai",
    "simfang",
    "deng",
    "malgun",
    "batang",
    "gulim",
    "mingliu",
    "kaiu",
    "noto",
    "sourcehan",
    "biz-ud",
    "uddigi",
    "hg",
    "ipa",
    "takao",
    "vlgothic",
    "wqy",
)


def _supports_cjk(font_path: str, probe_chars: tuple[str, ...] = ("漢", "水", "電")) -> bool:
    """Return True if the font renders distinct, non-empty glyphs for CJK probe chars."""
    try:
        font = ImageFont.truetype(font_path, size=32)
    except OSError:
        return False

    rendered: list[bytes] = []
    for ch in probe_chars:
        img = Image.new("L", (48, 48), color=0)
        draw = ImageDraw.Draw(img)
        try:
            draw.text((24, 24), ch, fill=255, font=font, anchor="mm")
        except Exception:
            return False
        if img.getbbox() is None:
            return False
        rendered.append(img.tobytes())

    return len(set(rendered)) == len(probe_chars)


def filter_cjk_fonts(all_fonts: list[str], max_fonts: int = 16) -> list[str]:
    """Filter discovered system fonts to those that genuinely render CJK glyphs."""
    hinted = [
        p for p in all_fonts if any(h in Path(p).name.lower() for h in _CJK_FONT_HINTS)
    ]
    valid: list[str] = []
    for path in hinted:
        if _supports_cjk(path):
            valid.append(path)
            if len(valid) >= max_fonts:
                return valid

    if len(valid) >= 4:
        return valid

    seen = set(hinted)
    for path in all_fonts:
        if path in seen:
            continue
        if _supports_cjk(path):
            valid.append(path)
            if len(valid) >= max_fonts:
                break
    return valid


def split_fonts(fonts: list[str], val_frac: float = 0.25) -> tuple[list[str], list[str]]:
    """Split fonts into disjoint train and held-out validation sets."""
    if len(fonts) < 2:
        raise RuntimeError(f"Need at least 2 CJK fonts for a train/val font split, found {len(fonts)}")
    n_val = max(1, int(round(len(fonts) * val_frac)))
    n_val = min(n_val, len(fonts) - 1)
    # Deterministic interleaved split so font families spread across train/val.
    val_indices = set(range(len(fonts) - 1, -1, -max(1, len(fonts) // n_val)))
    while len(val_indices) > n_val:
        val_indices.pop()
    val_fonts = [f for i, f in enumerate(fonts) if i in val_indices]
    train_fonts = [f for i, f in enumerate(fonts) if i not in val_indices]
    return train_fonts, val_fonts


def build_dataset(
    chars: tuple[str, ...],
    fonts: list[str],
    samples_per_class: int,
    seed: int,
    aug_cfg: AugmentConfig | None = None,
    img_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Render a (N, 1, img_size, img_size) float32 dataset in [-1, 1] with labels."""
    rng = np.random.default_rng(seed)
    aug_cfg = aug_cfg or AugmentConfig()
    n_classes = len(chars)
    total = n_classes * samples_per_class
    xs = np.empty((total, 1, img_size, img_size), dtype=np.float32)
    ys = np.empty((total,), dtype=np.int64)

    idx = 0
    for cls_id, ch in enumerate(chars):
        for k in range(samples_per_class):
            font_path = fonts[(cls_id + k) % len(fonts)]
            arr = render_glyph(ch, font_path, size=img_size, cfg=aug_cfg, rng=rng)
            xs[idx, 0] = (arr.astype(np.float32) / 255.0) * 2.0 - 1.0
            ys[idx] = cls_id
            idx += 1

    return torch.from_numpy(xs), torch.from_numpy(ys)


def run_shootout(
    total_steps: int = 400,
    batch_size: int = 64,
    lr: float = 2e-3,
    warm_steps: int | None = None,
    warm_lr: float = 1e-3,
    train_per_class: int = 40,
    val_per_class: int = 10,
    seed: int = 42,
    out_path: Path | None = None,
) -> dict:
    """Run the 50-class CJK Nano fp32 vs t2 (cold & warm-start) + q8 shootout and save JSON summary."""
    t0_total = time.perf_counter()
    assert len(CJK_50_CHARS) == 50 and len(set(CJK_50_CHARS)) == 50

    all_fonts = discover_cjk_fonts()
    cjk_fonts = filter_cjk_fonts(all_fonts)
    train_fonts, val_fonts = split_fonts(cjk_fonts)

    aug_cfg = AugmentConfig()
    t0_data = time.perf_counter()
    x_train, y_train = build_dataset(
        CJK_50_CHARS, train_fonts, train_per_class, seed=seed, aug_cfg=aug_cfg
    )
    x_val, y_val = build_dataset(
        CJK_50_CHARS, val_fonts, val_per_class, seed=seed + 1000, aug_cfg=aug_cfg
    )
    data_sec = time.perf_counter() - t0_data

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_train = x_train.to(device)
    y_train = y_train.to(device)
    x_val = x_val.to(device)
    y_val = y_val.to(device)

    train_cfg = TrainConfig(
        lr=lr,
        batch_size=batch_size,
        total_steps=total_steps,
        seed=seed,
    )
    effective_warm_steps = total_steps if warm_steps is None else warm_steps
    warm_cfg = TrainConfig(
        lr=warm_lr,
        batch_size=batch_size,
        total_steps=effective_warm_steps,
        margin_start=0.15,
        margin_end=0.15,
        seed=seed,
    )

    # Arm A: fp32 Nano
    torch.manual_seed(seed)
    model_fp32 = RecogniserV2(V2Config.nano(n_prototypes=50, ternary=False)).to(device)
    t0_fp32 = time.perf_counter()
    res_fp32 = train_steps(model_fp32, x_train, y_train, cfg=train_cfg)
    fp32_sec = time.perf_counter() - t0_fp32
    fp32_sps = (total_steps * batch_size) / max(fp32_sec, 1e-6)

    # Arm B/C (cold-start): t2 Nano from scratch
    torch.manual_seed(seed)
    model_t2 = RecogniserV2(V2Config.nano(n_prototypes=50, ternary=True)).to(device)
    t0_t2 = time.perf_counter()
    res_t2 = train_steps(model_t2, x_train, y_train, cfg=train_cfg)
    t2_sec = time.perf_counter() - t0_t2
    t2_sps = (total_steps * batch_size) / max(t2_sec, 1e-6)

    # Arm B/C (warm-start): t2 Nano initialized from fp32 weights
    torch.manual_seed(seed)
    model_t2_warm = RecogniserV2(V2Config.nano(n_prototypes=50, ternary=True)).to(device)
    model_t2_warm.load_state_dict(model_fp32.state_dict())
    t0_t2_warm = time.perf_counter()
    res_t2_warm = train_steps(model_t2_warm, x_train, y_train, cfg=warm_cfg)
    t2_warm_sec = time.perf_counter() - t0_t2_warm
    t2_warm_sps = (effective_warm_steps * batch_size) / max(t2_warm_sec, 1e-6)

    # Evaluate Arm A (fp32), Arm B (t2), Arm C (t2 + q8) on held-out fonts
    arms = evaluate_arms(model_fp32, model_t2, x_val, y_val)
    passed, reasons = check_promotion("50class", arms)

    arms_warm = evaluate_arms(model_fp32, model_t2_warm, x_val, y_val)
    passed_warm, reasons_warm = check_promotion("50class", arms_warm)
    total_sec = time.perf_counter() - t0_total

    summary = {
        "experiment": "50class_nano_fp32_vs_t2_q8",
        "device": str(device),
        "n_classes": len(CJK_50_CHARS),
        "train_samples": int(x_train.shape[0]),
        "val_samples": int(x_val.shape[0]),
        "train_fonts": [Path(f).name for f in train_fonts],
        "val_fonts": [Path(f).name for f in val_fonts],
        "train_cfg": {
            "lr": lr,
            "batch_size": batch_size,
            "total_steps": total_steps,
            "warm_lr": warm_lr,
            "warm_steps": effective_warm_steps,
            "warm_margin_start": 0.15,
            "warm_margin_end": 0.15,
            "seed": seed,
        },
        "timing": {
            "data_gen_sec": round(data_sec, 3),
            "fp32_train_sec": round(fp32_sec, 3),
            "fp32_samples_per_sec": round(fp32_sps, 1),
            "t2_train_sec": round(t2_sec, 3),
            "t2_samples_per_sec": round(t2_sps, 1),
            "t2_warm_train_sec": round(t2_warm_sec, 3),
            "t2_warm_samples_per_sec": round(t2_warm_sps, 1),
            "total_sec": round(total_sec, 3),
        },
        "train_metrics": {
            "fp32_final_loss": round(res_fp32["final_loss"], 4),
            "fp32_train_acc": round(res_fp32["final_acc"], 4),
            "fp32_emb_std": round(res_fp32["telemetry"]["emb_std"], 5),
            "t2_final_loss": round(res_t2["final_loss"], 4),
            "t2_train_acc": round(res_t2["final_acc"], 4),
            "t2_emb_std": round(res_t2["telemetry"]["emb_std"], 5),
            "t2_zero_rate": round(res_t2["telemetry"]["t2_zero_rate"], 4),
            "t2_warm_final_loss": round(res_t2_warm["final_loss"], 4),
            "t2_warm_train_acc": round(res_t2_warm["final_acc"], 4),
            "t2_warm_emb_std": round(res_t2_warm["telemetry"]["emb_std"], 5),
            "t2_warm_zero_rate": round(res_t2_warm["telemetry"]["t2_zero_rate"], 4),
        },
        "val_arms": {k: round(v, 4) for k, v in arms.items()},
        "promotion_gate": {
            "stage": "50class",
            "passed": passed,
            "reasons": reasons,
        },
        "val_arms_warm": {k: round(v, 4) for k, v in arms_warm.items()},
        "promotion_gate_warm": {
            "stage": "50class",
            "passed": passed_warm,
            "reasons": reasons_warm,
        },
    }

    if out_path is None:
        out_path = Path(__file__).resolve().parents[2] / "runs" / "v2_shootout_50.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="50-class CJK Nano fp32 vs t2+q8 shootout")
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--train-per-class", type=int, default=40)
    parser.add_argument("--val-per-class", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    summary = run_shootout(
        total_steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        train_per_class=args.train_per_class,
        val_per_class=args.val_per_class,
        seed=args.seed,
        out_path=args.out,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
