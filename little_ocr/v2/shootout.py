"""CJK Nano fp32 vs t2 + q8 shootout for little-ocr v2 (50-class and 800-class)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn.functional as F

from ..classes import KANJI_L1
from .eval import check_promotion, evaluate_arms
from .model import RecogniserV2, V2Config
from .render import AugmentConfig, discover_cjk_fonts, render_glyph
from .train import TrainConfig, compute_telemetry, cosface_margin, cosine_lr, train_steps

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
    "bizud",
    "uddigi",
    "hg",
    "ipa",
    "takao",
    "vlgothic",
    "wqy",
    "shippori",
    "kaisei",
    "hina",
    "zenmaru",
    "zenkurenaido",
    "lxgw",
    "klee",
    "yomogi",
    "yuji",
)

_EXCLUDED_CURSIVE_FONTS: tuple[str, ...] = (
    "zhimangxing",
    "longcang",
    "liujianmaocao",
    "mashanzheng",
)


def _is_excluded_cursive_font(font_path: str) -> bool:
    """Return True for wild grass-script cursive fonts excluded from modern print/VN splits."""
    name = Path(font_path).name.lower()
    return any(tok in name for tok in _EXCLUDED_CURSIVE_FONTS)


def _supports_cjk(
    font_path: str, probe_chars: tuple[str, ...] | None = None
) -> bool:
    """Return True if the font renders distinct, non-empty glyphs for CJK probe chars.

    When ``probe_chars`` is None, accepts fonts that support either JP/TC
    (``漢``, ``水``, ``電``) or SC-only (``中``, ``国``, ``水``) probe sets.
    """
    try:
        font = ImageFont.truetype(font_path, size=32)
    except OSError:
        return False

    probe_sets: tuple[tuple[str, ...], ...] = (
        (probe_chars,)
        if probe_chars is not None
        else (("漢", "水", "電"), ("中", "国", "水"))
    )
    for chars in probe_sets:
        rendered: list[bytes] = []
        ok = True
        for ch in chars:
            img = Image.new("L", (48, 48), color=0)
            draw = ImageDraw.Draw(img)
            try:
                draw.text((24, 24), ch, fill=255, font=font, anchor="mm")
            except Exception:
                ok = False
                break
            if img.getbbox() is None:
                ok = False
                break
            rendered.append(img.tobytes())
        if ok and len(set(rendered)) == len(chars):
            return True

    return False


def _is_repo_data_font(font_path: str) -> bool:
    repo_fonts = (Path(__file__).resolve().parents[2] / "data" / "fonts").resolve()
    try:
        return Path(font_path).resolve().is_relative_to(repo_fonts)
    except OSError:
        return False


def filter_cjk_fonts(all_fonts: list[str], max_fonts: int = 64) -> list[str]:
    """Filter discovered system and repo fonts to those that genuinely render CJK glyphs."""
    eligible = [p for p in all_fonts if not _is_excluded_cursive_font(p)]
    hinted = [
        p
        for p in eligible
        if _is_repo_data_font(p)
        or any(h in Path(p).name.lower() for h in _CJK_FONT_HINTS)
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
    for path in eligible:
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


def select_cjk_chars(n_classes: int, fonts: list[str]) -> tuple[str, ...]:
    """Select ``n_classes`` distinct CJK characters supported across the given fonts."""
    if n_classes <= 50:
        return CJK_50_CHARS[:n_classes]

    loaded_fonts: list[ImageFont.FreeTypeFont] = []
    for path in fonts:
        try:
            loaded_fonts.append(ImageFont.truetype(path, size=24))
        except OSError:
            continue

    selected: list[str] = []
    seen: set[str] = set()
    candidates = list(CJK_50_CHARS) + list(KANJI_L1)
    for ch in candidates:
        if ch in seen:
            continue
        if loaded_fonts:
            supported = True
            for font in loaded_fonts:
                try:
                    if font.getmask(ch).getbbox() is None:
                        supported = False
                        break
                except Exception:
                    supported = False
                    break
            if not supported:
                continue
        seen.add(ch)
        selected.append(ch)
        if len(selected) >= n_classes:
            break

    if len(selected) < n_classes:
        for cp in range(0x4E00, 0x9FFF + 1):
            ch = chr(cp)
            if ch in seen:
                continue
            if loaded_fonts:
                supported = True
                for font in loaded_fonts:
                    try:
                        if font.getmask(ch).getbbox() is None:
                            supported = False
                            break
                    except Exception:
                        supported = False
                        break
                if not supported:
                    continue
            seen.add(ch)
            selected.append(ch)
            if len(selected) >= n_classes:
                break

    if len(selected) < n_classes:
        raise RuntimeError(
            f"Could only find {len(selected)} CJK chars supported across {len(loaded_fonts)} fonts (requested {n_classes})"
        )
    return tuple(selected)


def _train_fp32_with_midpoint_snapshot(
    model: RecogniserV2,
    samples_x: torch.Tensor,
    samples_y: torch.Tensor,
    cfg: TrainConfig,
    mid_step: int,
) -> tuple[dict, dict[str, torch.Tensor]]:
    """Train fp32 for ``cfg.total_steps`` and snapshot weights after ``mid_step`` steps."""
    torch.manual_seed(cfg.seed)
    gen = torch.Generator(device="cpu").manual_seed(cfg.seed)

    device = samples_x.device
    n_samples = samples_x.shape[0]
    batch_size = min(cfg.batch_size, n_samples)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        betas=cfg.betas,
    )

    model.train()
    initial_loss = 0.0
    last_step_loss = 0.0
    last_telemetry: dict[str, float] = {
        "emb_std": 0.0,
        "grad_norm": 0.0,
        "t2_zero_rate": 0.0,
    }
    mid_snapshot: dict[str, torch.Tensor] | None = None

    for step in range(cfg.total_steps):
        if batch_size == n_samples:
            bx, by = samples_x, samples_y
        else:
            idx = torch.randint(0, n_samples, (batch_size,), generator=gen).to(device)
            bx, by = samples_x[idx], samples_y[idx]

        lr = cosine_lr(
            step,
            cfg.total_steps,
            cfg.lr,
            warmup_frac=cfg.warmup_frac,
            min_lr_frac=cfg.min_lr_frac,
        )
        for group in optimizer.param_groups:
            group["lr"] = lr

        margin = cosface_margin(
            step,
            cfg.total_steps,
            margin_start=cfg.margin_start,
            margin_end=cfg.margin_end,
            ramp_frac=cfg.margin_ramp_frac,
        )

        optimizer.zero_grad(set_to_none=True)
        logits, emb = model(bx, targets=by, margin=margin)
        loss = F.cross_entropy(logits, by)
        loss.backward()

        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip).item()
        )
        optimizer.step()

        loss_val = float(loss.detach().item())
        if step == 0:
            initial_loss = loss_val
        last_step_loss = loss_val

        if step == mid_step - 1:
            mid_snapshot = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }

        if step == cfg.total_steps - 1:
            last_telemetry = compute_telemetry(model, emb, grad_norm)

    if mid_snapshot is None:
        mid_snapshot = {
            k: v.detach().cpu().clone() for k, v in model.state_dict().items()
        }

    model.eval()
    with torch.no_grad():
        eval_bs = 512
        correct = 0
        for start in range(0, n_samples, eval_bs):
            ex = samples_x[start : start + eval_bs]
            ey = samples_y[start : start + eval_bs]
            eval_logits, _ = model(ex)
            correct += int((eval_logits.argmax(dim=-1) == ey).sum().item())
        final_acc = float(correct) / float(max(1, n_samples))

    return (
        {
            "initial_loss": initial_loss,
            "final_loss": last_step_loss,
            "final_acc": final_acc,
            "telemetry": last_telemetry,
        },
        mid_snapshot,
    )


def run_shootout(
    n_classes: int = 50,
    total_steps: int = 400,
    batch_size: int = 64,
    lr: float = 2e-3,
    warm_steps: int | None = None,
    warm_lr: float = 1e-3,
    train_per_class: int = 40,
    val_per_class: int = 10,
    seed: int = 42,
    equal_budget: bool | None = None,
    out_path: Path | None = None,
    jepa_lambda: float = 0.0,
    jepa_mask_ratio: float = 0.25,
    jepa_cross_view: bool = True,
) -> dict:
    """Run the CJK Nano fp32 vs t2 + q8 shootout and save JSON summary."""
    t0_total = time.perf_counter()
    use_equal_budget = (n_classes > 50) if equal_budget is None else equal_budget
    stage = "800class" if n_classes == 800 else "50class"

    all_fonts = discover_cjk_fonts()
    cjk_fonts = filter_cjk_fonts(all_fonts)
    train_fonts, val_fonts = split_fonts(cjk_fonts)
    chars = select_cjk_chars(n_classes, cjk_fonts)
    assert len(chars) == n_classes and len(set(chars)) == n_classes

    aug_cfg = AugmentConfig()
    t0_data = time.perf_counter()
    x_train, y_train = build_dataset(
        chars, train_fonts, train_per_class, seed=seed, aug_cfg=aug_cfg
    )
    x_val, y_val = build_dataset(
        chars, val_fonts, val_per_class, seed=seed + 1000, aug_cfg=aug_cfg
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
        jepa_lambda=jepa_lambda,
        jepa_mask_ratio=jepa_mask_ratio,
        jepa_cross_view=jepa_cross_view,
    )

    if use_equal_budget:
        mid_step = total_steps // 2
        effective_warm_steps = total_steps - mid_step
    else:
        mid_step = total_steps
        effective_warm_steps = total_steps if warm_steps is None else warm_steps

    warm_cfg = TrainConfig(
        lr=warm_lr,
        batch_size=batch_size,
        total_steps=effective_warm_steps,
        margin_start=0.15,
        margin_end=0.15,
        seed=seed,
        jepa_lambda=jepa_lambda,
        jepa_mask_ratio=jepa_mask_ratio,
        jepa_cross_view=jepa_cross_view,
    )

    # Arm A: fp32 Nano
    torch.manual_seed(seed)
    model_fp32 = RecogniserV2(V2Config.nano(n_prototypes=n_classes, ternary=False)).to(device)
    t0_fp32 = time.perf_counter()
    if use_equal_budget:
        res_fp32, warm_init_state = _train_fp32_with_midpoint_snapshot(
            model_fp32, x_train, y_train, cfg=train_cfg, mid_step=mid_step
        )
    else:
        res_fp32 = train_steps(model_fp32, x_train, y_train, cfg=train_cfg)
        warm_init_state = model_fp32.state_dict()
    fp32_sec = time.perf_counter() - t0_fp32
    fp32_sps = (total_steps * batch_size) / max(fp32_sec, 1e-6)

    # Arm B/C (cold-start): only run in non-equal-budget mode (50-class default)
    res_t2: dict | None = None
    arms: dict[str, float] | None = None
    passed: bool | None = None
    reasons: list[str] | None = None
    t2_sec = 0.0
    t2_sps = 0.0
    if not use_equal_budget:
        torch.manual_seed(seed)
        model_t2 = RecogniserV2(V2Config.nano(n_prototypes=n_classes, ternary=True)).to(device)
        t0_t2 = time.perf_counter()
        res_t2 = train_steps(model_t2, x_train, y_train, cfg=train_cfg)
        t2_sec = time.perf_counter() - t0_t2
        t2_sps = (total_steps * batch_size) / max(t2_sec, 1e-6)
        arms = evaluate_arms(model_fp32, model_t2, x_val, y_val)
        passed, reasons = check_promotion(stage, arms)

    # Arm B/C (warm-start): t2 Nano initialized from fp32 weights (midpoint for equal-budget)
    torch.manual_seed(seed)
    model_t2_warm = RecogniserV2(V2Config.nano(n_prototypes=n_classes, ternary=True)).to(device)
    model_t2_warm.load_state_dict(warm_init_state)
    t0_t2_warm = time.perf_counter()
    res_t2_warm = train_steps(model_t2_warm, x_train, y_train, cfg=warm_cfg)
    t2_warm_sec = time.perf_counter() - t0_t2_warm
    t2_warm_sps = (effective_warm_steps * batch_size) / max(t2_warm_sec, 1e-6)

    arms_warm = evaluate_arms(model_fp32, model_t2_warm, x_val, y_val)
    passed_warm, reasons_warm = check_promotion(stage, arms_warm)
    total_sec = time.perf_counter() - t0_total

    train_metrics: dict[str, float] = {
        "fp32_final_loss": round(res_fp32["final_loss"], 4),
        "fp32_train_acc": round(res_fp32["final_acc"], 4),
        "fp32_emb_std": round(res_fp32["telemetry"]["emb_std"], 5),
        "t2_warm_final_loss": round(res_t2_warm["final_loss"], 4),
        "t2_warm_train_acc": round(res_t2_warm["final_acc"], 4),
        "t2_warm_emb_std": round(res_t2_warm["telemetry"]["emb_std"], 5),
        "t2_warm_zero_rate": round(res_t2_warm["telemetry"]["t2_zero_rate"], 4),
    }
    if res_t2 is not None:
        train_metrics.update(
            {
                "t2_final_loss": round(res_t2["final_loss"], 4),
                "t2_train_acc": round(res_t2["final_acc"], 4),
                "t2_emb_std": round(res_t2["telemetry"]["emb_std"], 5),
                "t2_zero_rate": round(res_t2["telemetry"]["t2_zero_rate"], 4),
            }
        )

    summary: dict = {
        "experiment": f"{n_classes}class_nano_fp32_vs_t2_q8",
        "device": str(device),
        "n_classes": n_classes,
        "equal_budget": use_equal_budget,
        "train_samples": int(x_train.shape[0]),
        "val_samples": int(x_val.shape[0]),
        "train_fonts": [Path(f).name for f in train_fonts],
        "val_fonts": [Path(f).name for f in val_fonts],
        "train_cfg": {
            "lr": lr,
            "batch_size": batch_size,
            "total_steps": total_steps,
            "fp32_steps_before_warm": mid_step,
            "warm_lr": warm_lr,
            "warm_steps": effective_warm_steps,
            "warm_total_steps": mid_step + effective_warm_steps,
            "warm_margin_start": 0.15,
            "warm_margin_end": 0.15,
            "seed": seed,
            "jepa_lambda": jepa_lambda,
            "jepa_mask_ratio": jepa_mask_ratio,
            "jepa_cross_view": jepa_cross_view,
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
        "train_metrics": train_metrics,
        "val_arms_warm": {k: round(v, 4) for k, v in arms_warm.items()},
        "promotion_gate_warm": {
            "stage": stage,
            "passed": passed_warm,
            "reasons": reasons_warm,
        },
    }
    if arms is not None and passed is not None and reasons is not None:
        summary["val_arms"] = {k: round(v, 4) for k, v in arms.items()}
        summary["promotion_gate"] = {
            "stage": stage,
            "passed": passed,
            "reasons": reasons,
        }

    if out_path is None:
        out_path = Path(__file__).resolve().parents[2] / "runs" / f"v2_shootout_{n_classes}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="CJK Nano fp32 vs t2+q8 shootout")
    parser.add_argument("--classes", type=int, default=50)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--warm-lr", type=float, default=1e-3)
    parser.add_argument("--train-per-class", type=int, default=40)
    parser.add_argument("--val-per-class", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--equal-budget", action="store_true", default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--jepa-lambda", type=float, default=0.0)
    parser.add_argument("--jepa-mask-ratio", type=float, default=0.25)
    parser.add_argument(
        "--jepa-cross-view",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    args = parser.parse_args()

    summary = run_shootout(
        n_classes=args.classes,
        total_steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        warm_lr=args.warm_lr,
        train_per_class=args.train_per_class,
        val_per_class=args.val_per_class,
        seed=args.seed,
        equal_budget=args.equal_budget,
        out_path=args.out,
        jepa_lambda=args.jepa_lambda,
        jepa_mask_ratio=args.jepa_mask_ratio,
        jepa_cross_view=args.jepa_cross_view,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
