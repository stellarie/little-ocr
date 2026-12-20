"""Curriculum expansion trainer (e.g. 3.2k -> 10k) for little-ocr v2."""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import replace
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .datasets import load_glyph_atlas_parquet, load_kmnist_parquet
from .eval import evaluate_arms
from .export import export_locr, export_modular_q8packs, export_q8pack, load_q8pack
from .hillclimb import DistillConfig, train_distilled_qat
from .model import RecogniserV2
from .render import AugmentConfig, discover_cjk_fonts, render_glyph
from .runtime import StandaloneRecogniser
from .shootout import filter_cjk_fonts, split_fonts
from .taxonomy import (
    PUNCT_ALPHANUM_CHARS,
    PrototypeEntry,
    VocabPack,
    build_modular_pack_charsets,
)
from .train import TrainConfig, build_oversample_pool, train_steps
from .train_full import (
    _get_font_cmap,
    _make_v2_config,
    _select_training_chars,
    _split_indices_by_source_doc,
    _u8_to_model_tensors,
    build_multifont_dataset,
)

HARD_CONFUSION_PAIRS: tuple[tuple[str, str], ...] = (
    ("」", "亅"),
    ("ぺ", "べ"),
    ("ー", "一"),
    ("っ", "つ"),
    ("ゃ", "や"),
    ("ょ", "よ"),
    ("シ", "ツ"),
    ("ソ", "ン"),
)

# Clean VN punctuation + ASCII alphanumerics (zero twin lookalikes).
VN_PUNCT_EXTRA: tuple[str, ...] = tuple(
    "，—―“”々〜～【】〈〉《》：；＋－＝／％＆"
    "0123456789"
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "abcdefghijklmnopqrstuvwxyz"
)


@torch.no_grad()
def mint_new_prototypes(
    model_fp32: RecogniserV2,
    new_chars: tuple[str, ...] | list[str],
    train_fonts: list[str],
    font_cmaps: dict[str, set[int]],
    samples_per_char: int = 16,
    batch_size: int = 256,
    vertical_p: float = 0.15,
    seed: int = 42,
) -> torch.Tensor:
    """Render clean/mild views for ``new_chars`` and return L2-normalized mean embeddings."""
    n_new = len(new_chars)
    embed_dim = int(model_fp32.cfg.embed_dim)
    if n_new == 0:
        return torch.empty((0, embed_dim), dtype=torch.float32)

    img_size = int(model_fp32.cfg.img_size)
    rng = np.random.default_rng(seed)
    mint_aug = AugmentConfig(
        invert_p=0.5,
        stroke_ops=("none",),
        max_rotation_deg=3.0,
        blur_p=0.1,
        noise_std=2.0,
        outline_p=0.0,
    )

    total = n_new * samples_per_char
    xs = np.empty((total, 1, img_size, img_size), dtype=np.float32)
    idx = 0
    for i, ch in enumerate(new_chars):
        cp = ord(ch)
        supported = [f for f in train_fonts if cp in font_cmaps.get(f, ())]
        if not supported:
            supported = train_fonts
        for k in range(samples_per_char):
            font_path = supported[(i + k) % len(supported)]
            vertical = vertical_p > 0.0 and float(rng.random()) < vertical_p
            arr = render_glyph(
                ch,
                font_path,
                size=img_size,
                cfg=mint_aug,
                rng=rng,
                vertical=vertical,
            )
            xs[idx, 0] = (arr.astype(np.float32) / 255.0) * 2.0 - 1.0
            idx += 1

    device = next(model_fp32.parameters()).device
    was_training = model_fp32.training
    model_fp32.eval()

    x_tensor = torch.from_numpy(xs)
    embs_chunks: list[torch.Tensor] = []
    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        bx = x_tensor[start:end].to(device)
        emb = model_fp32.encode(bx).detach().float().cpu()
        embs_chunks.append(emb)

    if was_training:
        model_fp32.train()

    all_embs = torch.cat(embs_chunks, dim=0).view(n_new, samples_per_char, embed_dim)
    mean_embs = all_embs.mean(dim=1)
    return F.normalize(mean_embs, dim=-1).to(torch.float32)


def expand_head_with_minted(
    base_model: RecogniserV2,
    base_chars: tuple[str, ...] | list[str],
    target_chars: tuple[str, ...] | list[str],
    minted_weights: torch.Tensor,
) -> RecogniserV2:
    """Create an expanded fp32 RecogniserV2 preserving base prototypes and filling new rows."""
    device = next(base_model.parameters()).device
    new_cfg = replace(base_model.cfg, n_prototypes=len(target_chars), ternary=False)
    expanded = RecogniserV2(new_cfg).to(device)

    base_sd = base_model.state_dict()
    backbone_sd = {k: v for k, v in base_sd.items() if k != "head.weight"}
    expanded.load_state_dict(backbone_sd, strict=False)

    base_char_to_idx = {ch: i for i, ch in enumerate(base_chars)}
    new_indices = [i for i, ch in enumerate(target_chars) if ch not in base_char_to_idx]
    if len(new_indices) != int(minted_weights.shape[0]):
        raise ValueError(
            f"minted_weights rows ({minted_weights.shape[0]}) != new chars ({len(new_indices)})"
        )

    with torch.no_grad():
        base_head = base_model.head.weight.detach().to(device=device, dtype=expanded.head.weight.dtype)
        new_head = expanded.head.weight.data

        preserved_norms: list[torch.Tensor] = []
        for tgt_idx, ch in enumerate(target_chars):
            if ch in base_char_to_idx:
                row = base_head[base_char_to_idx[ch]]
                new_head[tgt_idx].copy_(row)
                preserved_norms.append(row.norm(p=2))

        if preserved_norms:
            mean_norm = float(torch.stack(preserved_norms).mean().item())
        else:
            mean_norm = 1.0

        if new_indices:
            minted_normed = F.normalize(
                minted_weights.to(device=device, dtype=new_head.dtype), dim=-1
            )
            scaled_minted = minted_normed * mean_norm
            for minted_row_idx, tgt_idx in enumerate(new_indices):
                new_head[tgt_idx].copy_(scaled_minted[minted_row_idx])

    return expanded


@torch.no_grad()
def _eval_fp32_acc_loss(
    model: RecogniserV2,
    x: torch.Tensor,
    y: torch.Tensor,
    batch_size: int = 256,
) -> dict[str, float]:
    """Evaluate fp32 top-1 accuracy and cross-entropy loss."""
    n_samples = int(x.shape[0])
    if n_samples == 0:
        return {"acc": 0.0, "loss": 0.0}
    model.eval()
    correct = 0
    total_loss = 0.0
    for start in range(0, n_samples, batch_size):
        end = min(start + batch_size, n_samples)
        bx = x[start:end]
        by = y[start:end]
        logits, _ = model(bx)
        correct += int((logits.argmax(dim=-1) == by).sum().item())
        total_loss += float(F.cross_entropy(logits, by, reduction="sum").item())
    return {
        "acc": correct / n_samples,
        "loss": total_loss / n_samples,
    }


@torch.no_grad()
def _eval_hard_pair_metrics(
    model_fp32: RecogniserV2,
    model_t2: RecogniserV2,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    target_chars: Sequence[str],
    pairs: Sequence[tuple[str, str]],
    batch_size: int = 256,
) -> dict[str, dict[str, Any]]:
    """Evaluate per-pair val accuracy and mutual confusion rates for fp32 and t2."""
    char_to_idx = {ch: i for i, ch in enumerate(target_chars)}
    active_pairs = [
        (a, b, char_to_idx[a], char_to_idx[b])
        for a, b in pairs
        if a in char_to_idx and b in char_to_idx
    ]
    if not active_pairs or int(x_val.shape[0]) == 0:
        return {}

    target_ids = sorted({idx for _, _, idx_a, idx_b in active_pairs for idx in (idx_a, idx_b)})
    mask = torch.zeros_like(y_val, dtype=torch.bool)
    for tid in target_ids:
        mask |= y_val == tid
    if not bool(mask.any().item()):
        return {}

    x_sub = x_val[mask]
    y_sub = y_val[mask]
    model_fp32.eval()
    model_t2.eval()

    preds_fp32_chunks: list[torch.Tensor] = []
    preds_t2_chunks: list[torch.Tensor] = []
    n_sub = int(x_sub.shape[0])
    for start in range(0, n_sub, batch_size):
        bx = x_sub[start : start + batch_size]
        logits_fp32, _ = model_fp32(bx)
        logits_t2, _ = model_t2(bx)
        preds_fp32_chunks.append(logits_fp32.argmax(dim=-1))
        preds_t2_chunks.append(logits_t2.argmax(dim=-1))

    preds_fp32 = torch.cat(preds_fp32_chunks, dim=0)
    preds_t2 = torch.cat(preds_t2_chunks, dim=0)

    out: dict[str, dict[str, Any]] = {}
    for ch_a, ch_b, idx_a, idx_b in active_pairs:
        mask_a = y_sub == idx_a
        mask_b = y_sub == idx_b
        mask_ab = mask_a | mask_b
        n_a = int(mask_a.sum().item())
        n_b = int(mask_b.sum().item())
        n_ab = n_a + n_b
        if n_ab == 0:
            continue

        def _arm_stats(preds: torch.Tensor) -> tuple[float, float, float, float]:
            acc = float((preds[mask_ab] == y_sub[mask_ab]).float().mean().item())
            a_as_b = int((preds[mask_a] == idx_b).sum().item()) if n_a > 0 else 0
            b_as_a = int((preds[mask_b] == idx_a).sum().item()) if n_b > 0 else 0
            conf = float(a_as_b + b_as_a) / float(n_ab)
            a_to_b = float(a_as_b) / float(n_a) if n_a > 0 else 0.0
            b_to_a = float(b_as_a) / float(n_b) if n_b > 0 else 0.0
            return acc, conf, a_to_b, b_to_a

        fp32_acc, fp32_conf, fp32_a2b, fp32_b2a = _arm_stats(preds_fp32)
        t2_acc, t2_conf, t2_a2b, t2_b2a = _arm_stats(preds_t2)
        out[f"{ch_a}/{ch_b}"] = {
            "n_samples": n_ab,
            "n_a": n_a,
            "n_b": n_b,
            "fp32_acc": round(fp32_acc, 4),
            "t2_acc": round(t2_acc, 4),
            "fp32_confusion_rate": round(fp32_conf, 4),
            "t2_confusion_rate": round(t2_conf, 4),
            "fp32_a_to_b": round(fp32_a2b, 4),
            "fp32_b_to_a": round(fp32_b2a, 4),
            "t2_a_to_b": round(t2_a2b, 4),
            "t2_b_to_a": round(t2_b2a, 4),
        }
    return out


def _infer_arch_from_state_dict(sd: dict[str, torch.Tensor]) -> str:
    hidden = int(sd["cls"].shape[-1])
    if hidden == 256:
        return "base"
    if hidden == 192:
        return "nano_wide"
    return "nano"


def run_curriculum_10k(
    base_dir: str | Path,
    target_classes: int = 10000,
    mint_per_char: int = 16,
    train_per_class: int = 30,
    val_per_class: int = 3,
    head_steps: int = 2000,
    joint_steps: int = 15000,
    qat_steps: int = 10000,
    batch_size: int = 128,
    num_threads: int = 12,
    jepa_lambda: float = 0.10,
    jepa_every: int = 4,
    jepa_mask_ratio: float = 0.0,
    jepa_cross_view: bool = True,
    qat_distill: bool = True,
    kl_temp: float = 3.0,
    kl_weight: float = 0.5,
    cos_weight: float = 0.5,
    ema_decay: float = 0.999,
    label_smoothing: float = 0.05,
    freeze_t2_frac: float = 0.15,
    hard_extra_per_char: int = 60,
    hard_oversample_factor: int = 4,
    hard_pair_weight: float = 0.5,
    hard_pair_margin: float = 2.0,
    modular_packs: bool = True,
    extra_chars: Sequence[str] | None = None,
    include_punct_alphanum: bool = False,
    vn_punct_alphanum: bool = False,
    quant_mode: str = "t2",
    margin_cooldown_frac: float = 0.0,
    glyph_atlas_dir: str | Path | None = None,
    glyph_atlas_max_per_char: int = 15,
    kuzushiji_parquet_dir: str | Path | None = None,
    kuzushiji_parquet_max_per_char: int = 15,
    kmnist_dir: str | Path | None = None,
    kmnist_max_per_char: int = 200,
    out_dir: str | Path = "runs/v2_nano_10k_curriculum",
    log_every: int = 250,
    seed: int = 42,
    vertical_p: float = 0.25,
    bench_iters: int = 20,
) -> dict[str, Any]:
    """Expand a trained base RecogniserV2 to ``target_classes`` via 3-stage curriculum."""
    if quant_mode not in ("t2", "q8"):
        raise ValueError(f"quant_mode must be 't2' or 'q8', got {quant_mode!r}")
    t0_total = time.perf_counter()
    if num_threads is not None and num_threads > 0:
        torch.set_num_threads(num_threads)

    base_path = Path(base_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    base_fp32_path = base_path / "fp32.pt"
    base_pack_path = base_path / "pan_cjk.q8pack"
    if not base_fp32_path.is_file():
        raise FileNotFoundError(f"Missing base checkpoint: {base_fp32_path}")
    if not base_pack_path.is_file():
        raise FileNotFoundError(f"Missing base vocab pack: {base_pack_path}")

    pack_header, _, _ = load_q8pack(base_pack_path)
    base_chars: tuple[str, ...] = tuple(e["char"] for e in pack_header["entries"])
    n_base = len(base_chars)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_sd = torch.load(base_fp32_path, map_location=device, weights_only=True)
    arch_key = _infer_arch_from_state_dict(base_sd)
    base_model = RecogniserV2(_make_v2_config(arch_key, n_base, ternary=False)).to(device)
    base_model.load_state_dict(base_sd)
    base_model.eval()

    all_fonts = discover_cjk_fonts()
    cjk_fonts = filter_cjk_fonts(all_fonts)
    train_fonts, val_fonts = split_fonts(cjk_fonts)
    font_cmaps = {f: _get_font_cmap(f) for f in train_fonts}

    # Select target_classes Pan-CJK chars preserving base_chars at exact indices 0..n_base-1
    new_chars_list: list[str] = []
    base_set = set(base_chars)
    seen_chars = set(base_chars)

    requested_extra: list[str] = []
    if include_punct_alphanum:
        requested_extra.extend(PUNCT_ALPHANUM_CHARS)
    if vn_punct_alphanum:
        requested_extra.extend(VN_PUNCT_EXTRA)
    if extra_chars is not None:
        requested_extra.extend(str(ch) for ch in extra_chars)

    extra_new_chars: list[str] = []
    if requested_extra:
        val_font_cmaps = {f: _get_font_cmap(f) for f in val_fonts}
        for ch in dict.fromkeys(requested_extra):
            if len(ch) != 1 or ch in seen_chars:
                continue
            cp = ord(ch)
            n_train = sum(1 for cmap in font_cmaps.values() if cp in cmap)
            n_val = sum(1 for cmap in val_font_cmaps.values() if cp in cmap)
            if n_train >= 2 and n_val >= 1:
                extra_new_chars.append(ch)
                new_chars_list.append(ch)
                seen_chars.add(ch)

    if n_base + len(new_chars_list) < target_classes:
        candidates = _select_training_chars(
            target_classes + n_base + len(new_chars_list),
            train_fonts,
            val_fonts,
            include_kana=True,
        )
        for ch in candidates:
            if ch in seen_chars:
                continue
            new_chars_list.append(ch)
            seen_chars.add(ch)
            if n_base + len(new_chars_list) >= target_classes:
                break
    new_chars: tuple[str, ...] = tuple(new_chars_list)
    target_chars: tuple[str, ...] = base_chars + new_chars
    n_target = len(target_chars)
    char_to_idx = {ch: i for i, ch in enumerate(target_chars)}

    print(
        f"[curriculum] Expanding {arch_key} {n_base} -> {n_target} classes "
        f"(+{len(new_chars)} new), device={device}",
        flush=True,
    )

    # 1. Mint prototypes for new_chars & expand head
    t0_mint = time.perf_counter()
    minted = mint_new_prototypes(
        model_fp32=base_model,
        new_chars=new_chars,
        train_fonts=train_fonts,
        font_cmaps=font_cmaps,
        samples_per_char=mint_per_char,
        batch_size=max(batch_size, 256),
        vertical_p=0.15,
        seed=seed,
    )
    model_fp32 = expand_head_with_minted(base_model, base_chars, target_chars, minted)
    mint_sec = time.perf_counter() - t0_mint

    # 2. Build train & val datasets
    t0_data = time.perf_counter()
    aug_cfg = AugmentConfig()
    x_train, y_train = build_multifont_dataset(
        chars=target_chars,
        fonts=train_fonts,
        samples_per_class=train_per_class,
        seed=seed,
        aug_cfg=aug_cfg,
        vertical_p=vertical_p,
    )
    x_val, y_val = build_multifont_dataset(
        chars=target_chars,
        fonts=val_fonts,
        samples_per_class=val_per_class,
        seed=seed + 1000,
        aug_cfg=aug_cfg,
        vertical_p=vertical_p,
    )

    glyph_atlas_info: dict[str, Any] = {
        "enabled": False,
        "dir": str(glyph_atlas_dir) if glyph_atlas_dir is not None else None,
        "max_per_char": glyph_atlas_max_per_char,
        "matched_train": 0,
        "matched_val": 0,
    }
    if glyph_atlas_dir is not None and Path(glyph_atlas_dir).exists():
        ga_imgs, ga_chars, ga_docs, _ = load_glyph_atlas_parquet(
            glyph_atlas_dir,
            target_chars=set(char_to_idx.keys()),
            max_per_char=glyph_atlas_max_per_char,
            size=32,
        )
        if len(ga_chars) > 0:
            tr_idx, va_idx = _split_indices_by_source_doc(ga_docs, val_ratio=0.15, seed=seed)
            glyph_atlas_info["enabled"] = True
            glyph_atlas_info["matched_train"] = len(tr_idx)
            glyph_atlas_info["matched_val"] = len(va_idx)
            if tr_idx:
                xga_tr, yga_tr = _u8_to_model_tensors(
                    ga_imgs[tr_idx], [ga_chars[i] for i in tr_idx], char_to_idx
                )
                x_train = torch.cat([x_train, xga_tr], dim=0)
                y_train = torch.cat([y_train, yga_tr], dim=0)

    kuzushiji_parquet_info: dict[str, Any] = {
        "enabled": False,
        "dir": str(kuzushiji_parquet_dir) if kuzushiji_parquet_dir is not None else None,
        "max_per_char": kuzushiji_parquet_max_per_char,
        "matched_train": 0,
        "matched_val": 0,
    }
    x_kp_val: torch.Tensor | None = None
    y_kp_val: torch.Tensor | None = None
    if kuzushiji_parquet_dir is not None and Path(kuzushiji_parquet_dir).exists():
        kp_imgs, kp_chars, kp_docs, _ = load_glyph_atlas_parquet(
            kuzushiji_parquet_dir,
            target_chars=set(char_to_idx.keys()),
            max_per_char=kuzushiji_parquet_max_per_char,
            size=32,
        )
        if len(kp_chars) > 0:
            tr_idx, va_idx = _split_indices_by_source_doc(kp_docs, val_ratio=0.15, seed=seed)
            kuzushiji_parquet_info["enabled"] = True
            kuzushiji_parquet_info["matched_train"] = len(tr_idx)
            kuzushiji_parquet_info["matched_val"] = len(va_idx)
            if tr_idx:
                xkp_tr, ykp_tr = _u8_to_model_tensors(
                    kp_imgs[tr_idx], [kp_chars[i] for i in tr_idx], char_to_idx
                )
                x_train = torch.cat([x_train, xkp_tr], dim=0)
                y_train = torch.cat([y_train, ykp_tr], dim=0)
            if va_idx:
                x_kp_val, y_kp_val = _u8_to_model_tensors(
                    kp_imgs[va_idx], [kp_chars[i] for i in va_idx], char_to_idx
                )

    kmnist_info: dict[str, Any] = {
        "enabled": False,
        "dir": str(kmnist_dir) if kmnist_dir is not None else None,
        "max_per_char": kmnist_max_per_char,
        "matched_train": 0,
    }
    if kmnist_dir is not None and Path(kmnist_dir).exists():
        km_imgs, km_chars, _ = load_kmnist_parquet(kmnist_dir, split="train", size=32)
        keep_idx: list[int] = []
        per_char_counts: dict[str, int] = {}
        for i, ch in enumerate(km_chars):
            if ch not in char_to_idx:
                continue
            if kmnist_max_per_char > 0 and per_char_counts.get(ch, 0) >= kmnist_max_per_char:
                continue
            keep_idx.append(i)
            per_char_counts[ch] = per_char_counts.get(ch, 0) + 1
        if keep_idx:
            kmnist_info["enabled"] = True
            kmnist_info["matched_train"] = len(keep_idx)
            xkm_tr, ykm_tr = _u8_to_model_tensors(
                km_imgs[keep_idx], [km_chars[i] for i in keep_idx], char_to_idx
            )
            x_train = torch.cat([x_train, xkm_tr], dim=0)
            y_train = torch.cat([y_train, ykm_tr], dim=0)

    hard_chars_present = tuple(
        dict.fromkeys(
            ch for pair in HARD_CONFUSION_PAIRS for ch in pair if ch in char_to_idx
        )
    )
    hard_class_ids = [char_to_idx[ch] for ch in hard_chars_present]
    hard_pair_ids = [
        (char_to_idx[a], char_to_idx[b])
        for a, b in HARD_CONFUSION_PAIRS
        if a in char_to_idx and b in char_to_idx
    ]
    hard_extra_samples = 0
    if hard_extra_per_char > 0 and hard_chars_present:
        hard_aug_cfg = AugmentConfig(
            stroke_ops=("none", "dilate"),
            max_rotation_deg=4.0,
            blur_p=0.1,
            noise_std=3.0,
            outline_p=0.0,
        )
        xh, yh_local = build_multifont_dataset(
            chars=hard_chars_present,
            fonts=train_fonts,
            samples_per_class=hard_extra_per_char,
            seed=seed + 500,
            aug_cfg=hard_aug_cfg,
            vertical_p=0.35,
        )
        remap = torch.tensor(hard_class_ids, dtype=torch.long)
        yh = remap[yh_local]
        x_train = torch.cat([x_train, xh], dim=0)
        y_train = torch.cat([y_train, yh], dim=0)
        hard_extra_samples = int(xh.shape[0])

    sample_pool = build_oversample_pool(
        y_train,
        hard_class_ids,
        oversample_factor=hard_oversample_factor,
    )
    punct_alphanum_set = frozenset(PUNCT_ALPHANUM_CHARS) | frozenset(VN_PUNCT_EXTRA)
    punct_alphanum_new_ids = [
        char_to_idx[ch] for ch in extra_new_chars if ch in punct_alphanum_set
    ]
    if punct_alphanum_new_ids:
        hard_id_set = set(hard_class_ids)
        extra_oversample_ids = [cid for cid in punct_alphanum_new_ids if cid not in hard_id_set]
        if extra_oversample_ids:
            punct_mask_tr = torch.zeros_like(y_train, dtype=torch.bool)
            for cid in extra_oversample_ids:
                punct_mask_tr |= y_train == cid
            extra_idx = torch.nonzero(punct_mask_tr, as_tuple=False).view(-1)
            if int(extra_idx.numel()) > 0:
                base_pool = (
                    sample_pool
                    if sample_pool is not None
                    else torch.arange(int(y_train.shape[0]), dtype=torch.long)
                )
                sample_pool = torch.cat([base_pool, extra_idx], dim=0)

    data_sec = time.perf_counter() - t0_data
    x_train = x_train.to(device)
    y_train = y_train.to(device)
    x_val = x_val.to(device)
    y_val = y_val.to(device)
    if x_kp_val is not None and y_kp_val is not None:
        x_kp_val = x_kp_val.to(device)
        y_kp_val = y_kp_val.to(device)

    old_mask = y_val < n_base
    new_mask = y_val >= n_base

    # 3. Zero-shot 10k evaluation BEFORE training
    zs_all = _eval_fp32_acc_loss(model_fp32, x_val, y_val)
    zs_old = _eval_fp32_acc_loss(model_fp32, x_val[old_mask], y_val[old_mask])
    zs_new = _eval_fp32_acc_loss(model_fp32, x_val[new_mask], y_val[new_mask])
    zeroshot_val = {
        "acc": round(zs_all["acc"], 4),
        "loss": round(zs_all["loss"], 4),
        "old_acc": round(zs_old["acc"], 4),
        "old_loss": round(zs_old["loss"], 4),
        "new_acc": round(zs_new["acc"], 4),
        "new_loss": round(zs_new["loss"], 4),
    }
    print(
        f"[curriculum] Zero-shot val: all={zs_all['acc']*100:.2f}% (loss {zs_all['loss']:.4f}) | "
        f"old={zs_old['acc']*100:.2f}% | new={zs_new['acc']*100:.2f}%",
        flush=True,
    )

    # 4. Stage 1: Head warmup (backbone frozen)
    eval_max = 20000 if int(x_train.shape[0]) > 20000 else None
    t0_head = time.perf_counter()
    head_cfg = TrainConfig(
        freeze_backbone=True,
        lr=5e-4,
        margin_start=0.0,
        margin_end=0.0,
        jepa_lambda=0.0,
        batch_size=batch_size,
        total_steps=head_steps,
        num_threads=num_threads,
        seed=seed,
        log_every=log_every,
        log_prefix="head",
    )
    res_head = train_steps(
        model_fp32,
        x_train,
        y_train,
        cfg=head_cfg,
        eval_train_max_samples=eval_max,
    )
    head_sec = time.perf_counter() - t0_head

    # 5. Stage 2: Joint fine-tuning (differential LR + delayed margin + optional cooldown & JEPA)
    t0_joint = time.perf_counter()
    cooldown_frac = min(max(float(margin_cooldown_frac), 0.0), 0.5)
    cooldown_steps = int(round(joint_steps * cooldown_frac)) if joint_steps > 1 else 0
    main_joint_steps = max(1, joint_steps - cooldown_steps)
    joint_cfg = TrainConfig(
        freeze_backbone=False,
        lr=3e-4,
        backbone_lr=2e-4,
        margin_start=0.0,
        margin_end=0.10,
        margin_delay_frac=0.15,
        jepa_lambda=jepa_lambda,
        jepa_every=jepa_every,
        jepa_mask_ratio=jepa_mask_ratio,
        jepa_cross_view=jepa_cross_view,
        batch_size=batch_size,
        total_steps=main_joint_steps,
        num_threads=num_threads,
        seed=seed + 1,
        log_every=log_every,
        log_prefix="joint",
    )
    res_joint = train_steps(
        model_fp32,
        x_train,
        y_train,
        cfg=joint_cfg,
        sample_pool=sample_pool,
        hard_pairs=hard_pair_ids,
        hard_pair_weight=hard_pair_weight,
        hard_pair_margin=hard_pair_margin,
        eval_train_max_samples=eval_max,
    )
    if cooldown_steps > 0:
        cooldown_cfg = TrainConfig(
            freeze_backbone=False,
            lr=1e-4,
            backbone_lr=7.5e-5,
            warmup_frac=0.0,
            margin_start=0.0,
            margin_end=0.0,
            margin_ramp_frac=0.0,
            margin_delay_frac=0.0,
            jepa_lambda=jepa_lambda,
            jepa_every=jepa_every,
            jepa_mask_ratio=jepa_mask_ratio,
            jepa_cross_view=jepa_cross_view,
            batch_size=batch_size,
            total_steps=cooldown_steps,
            num_threads=num_threads,
            seed=seed + 101,
            log_every=log_every,
            log_prefix="joint-cool",
        )
        res_joint = train_steps(
            model_fp32,
            x_train,
            y_train,
            cfg=cooldown_cfg,
            sample_pool=sample_pool,
            hard_pairs=hard_pair_ids,
            hard_pair_weight=hard_pair_weight,
            hard_pair_margin=hard_pair_margin,
            eval_train_max_samples=eval_max,
        )
    joint_sec = time.perf_counter() - t0_joint

    fp32_ckpt = out_path / "fp32.pt"
    torch.save(model_fp32.state_dict(), fp32_ckpt)

    # 6. Stage 3: Warm-start quantized QAT (t2 or q8; distilled + EMA by default)
    t0_qat = time.perf_counter()
    torch.manual_seed(seed + 2)
    qat_model_cfg = _make_v2_config(arch_key, n_target, ternary=True)
    if quant_mode != "t2" or hasattr(qat_model_cfg, "quant_mode"):
        qat_model_cfg = replace(qat_model_cfg, quant_mode=quant_mode)
    model_t2 = RecogniserV2(qat_model_cfg).to(device)
    qat_cfg = TrainConfig(
        lr=5e-4,
        backbone_lr=5e-4,
        margin_start=0.0,
        margin_end=0.0,
        margin_ramp_frac=0.0,
        jepa_lambda=0.0,
        batch_size=batch_size,
        total_steps=qat_steps,
        num_threads=num_threads,
        seed=seed + 2,
        log_every=log_every,
        log_prefix="qat",
    )
    if qat_distill:
        distill_cfg = DistillConfig(
            label_smoothing=label_smoothing,
            kl_weight=kl_weight,
            kl_temp=kl_temp,
            cos_weight=cos_weight,
            ema_decay=ema_decay,
            freeze_t2_frac=freeze_t2_frac,
        )
        res_qat = train_distilled_qat(
            model_fp32,
            model_t2,
            x_train,
            y_train,
            train_cfg=qat_cfg,
            distill_cfg=distill_cfg,
            sample_pool=sample_pool,
            hard_pairs=hard_pair_ids,
            hard_pair_weight=hard_pair_weight,
            hard_pair_margin=hard_pair_margin,
            eval_train_max_samples=eval_max,
        )
    else:
        model_t2.load_state_dict(model_fp32.state_dict())
        res_qat = train_steps(
            model_t2,
            x_train,
            y_train,
            cfg=qat_cfg,
            sample_pool=sample_pool,
            hard_pairs=hard_pair_ids,
            hard_pair_weight=hard_pair_weight,
            hard_pair_margin=hard_pair_margin,
            eval_train_max_samples=eval_max,
        )
    qat_sec = time.perf_counter() - t0_qat

    t2_ckpt = out_path / f"{quant_mode}.pt"
    torch.save(model_t2.state_dict(), t2_ckpt)

    # 7. Evaluate old / new / all held-out unseen-font accuracy & loss
    val_arms_all = evaluate_arms(model_fp32, model_t2, x_val, y_val)
    val_arms_old = evaluate_arms(model_fp32, model_t2, x_val[old_mask], y_val[old_mask])
    val_arms_new = (
        evaluate_arms(model_fp32, model_t2, x_val[new_mask], y_val[new_mask])
        if bool(new_mask.any())
        else {k: 0.0 for k in val_arms_all}
    )
    val_arms_kuzushiji_parquet: dict[str, float] | None = None
    if x_kp_val is not None and y_kp_val is not None:
        val_arms_kuzushiji_parquet = evaluate_arms(model_fp32, model_t2, x_kp_val, y_kp_val)
    hard_pairs_val = _eval_hard_pair_metrics(
        model_fp32,
        model_t2,
        x_val,
        y_val,
        target_chars,
        HARD_CONFUSION_PAIRS,
    )
    punct_alphanum_val_ids = [
        char_to_idx[ch] for ch in target_chars if ch in punct_alphanum_set
    ]
    if punct_alphanum_val_ids and int(y_val.shape[0]) > 0:
        punct_val_mask = torch.zeros_like(y_val, dtype=torch.bool)
        for cid in punct_alphanum_val_ids:
            punct_val_mask |= y_val == cid
        punct_val_count = int(punct_val_mask.sum().item())
        if punct_val_count > 0:
            punct_arms = evaluate_arms(
                model_fp32, model_t2, x_val[punct_val_mask], y_val[punct_val_mask]
            )
            punct_alphanum_val: dict[str, Any] = {
                "fp32_acc": round(punct_arms["fp32_acc"], 4),
                "t2_acc": round(punct_arms["t2_acc"], 4),
                "q8_acc": round(punct_arms["q8_acc"], 4),
                "count": punct_val_count,
            }
        else:
            punct_alphanum_val = {
                "fp32_acc": 0.0,
                "t2_acc": 0.0,
                "q8_acc": 0.0,
                "count": 0,
            }
    else:
        punct_alphanum_val = {
            "fp32_acc": 0.0,
            "t2_acc": 0.0,
            "q8_acc": 0.0,
            "count": 0,
        }

    # 8. Export .locr + .q8pack (+ modular packs)
    t0_export = time.perf_counter()
    locr_path = out_path / f"little_ocr_v2_{arch_key}.locr"
    q8pack_path = out_path / "pan_cjk.q8pack"
    vocab_pack = VocabPack(
        name="pan_cjk",
        entries=[
            PrototypeEntry(
                prototype_id=i,
                character_id=ord(ch),
                char=ch,
                script_id="modern_ja",
                pack_name="pan_cjk",
            )
            for i, ch in enumerate(target_chars)
        ],
    )
    export_locr(model_t2, locr_path)
    export_q8pack(
        model_t2.head.weight,
        vocab_pack,
        q8pack_path,
        cos_scale=float(model_t2.head.scale),
    )
    modular_packs_meta: dict[str, dict[str, Any]] | None = None
    if modular_packs:
        charsets = build_modular_pack_charsets(target_chars)
        non_empty = [name for name, pack_chars in charsets.items() if pack_chars]
        if non_empty:
            modular_packs_meta = export_modular_q8packs(
                model_t2.head.weight,
                target_chars,
                out_path / "packs",
                cos_scale=float(model_t2.head.scale),
                pack_names=non_empty,
            )
    export_sec = time.perf_counter() - t0_export

    # 9. Standalone runtime verification
    recogniser = StandaloneRecogniser(locr_path, q8pack_path)
    runtime_bench = recogniser.benchmark(n_iters=bench_iters, top_k=min(5, n_target))
    runtime_mem = recogniser.memory_footprint_bytes()

    total_sec = time.perf_counter() - t0_total
    locr_bytes = locr_path.stat().st_size
    q8pack_bytes = q8pack_path.stat().st_size

    summary: dict[str, Any] = {
        "arch": arch_key,
        "quant_mode": quant_mode,
        "device": str(device),
        "base_dir": str(base_path),
        "n_base_classes": n_base,
        "n_new_classes": len(new_chars),
        "n_classes": n_target,
        "train_samples": int(x_train.shape[0]),
        "val_samples": int(x_val.shape[0]),
        "train_fonts": [Path(f).name for f in train_fonts],
        "val_fonts": [Path(f).name for f in val_fonts],
        "glyph_atlas": glyph_atlas_info,
        "kuzushiji_parquet": kuzushiji_parquet_info,
        "kmnist": kmnist_info,
        "zeroshot_val": zeroshot_val,
        "train_metrics": {
            "head_final_loss": round(res_head["final_loss"], 4),
            "head_train_acc": round(res_head["final_acc"], 4),
            "joint_final_loss": round(res_joint["final_loss"], 4),
            "joint_train_acc": round(res_joint["final_acc"], 4),
            "qat_distill": qat_distill,
            "qat_final_loss": round(res_qat["final_loss"], 4),
            "qat_train_acc": round(res_qat["final_acc"], 4),
            "t2_zero_rate": round(res_qat["telemetry"]["t2_zero_rate"], 4),
            **(
                {
                    "qat_teacher_student_cos": round(
                        float(res_qat["teacher_student_cos"]), 4
                    ),
                    "qat_ema_updates": int(res_qat["ema_updates"]),
                }
                if qat_distill
                else {}
            ),
        },
        "val_arms_all": {k: round(v, 4) for k, v in val_arms_all.items()},
        "val_arms_old": {k: round(v, 4) for k, v in val_arms_old.items()},
        "val_arms_new": {k: round(v, 4) for k, v in val_arms_new.items()},
        **(
            {
                "val_arms_kuzushiji_parquet": {
                    k: round(v, 4) for k, v in val_arms_kuzushiji_parquet.items()
                }
            }
            if val_arms_kuzushiji_parquet is not None
            else {}
        ),
        "hard_pairs_val": hard_pairs_val,
        "punct_alphanum_val": punct_alphanum_val,
        "hard_focus": {
            "hard_chars_present": list(hard_chars_present),
            "active_pairs": [[target_chars[a], target_chars[b]] for a, b in hard_pair_ids],
            "extra_per_char": hard_extra_per_char,
            "extra_samples": hard_extra_samples,
            "oversample_factor": hard_oversample_factor,
            "pool_size": (
                int(sample_pool.shape[0])
                if sample_pool is not None
                else int(x_train.shape[0])
            ),
            "hard_pair_weight": hard_pair_weight,
            "hard_pair_margin": hard_pair_margin,
        },
        "timing": {
            "mint_sec": round(mint_sec, 3),
            "data_gen_sec": round(data_sec, 3),
            "head_sec": round(head_sec, 3),
            "joint_sec": round(joint_sec, 3),
            "qat_sec": round(qat_sec, 3),
            "export_sec": round(export_sec, 3),
            "total_sec": round(total_sec, 3),
        },
        "exports": {
            "fp32_ckpt": str(fp32_ckpt),
            "t2_ckpt": str(t2_ckpt),
            "locr_path": str(locr_path),
            "locr_bytes": int(locr_bytes),
            "q8pack_path": str(q8pack_path),
            "q8pack_bytes": int(q8pack_bytes),
            "total_bytes": int(locr_bytes + q8pack_bytes),
            **({"modular_packs": modular_packs_meta} if modular_packs_meta is not None else {}),
        },
        "runtime_check": {
            "backend": runtime_bench["backend"],
            "n_iters": runtime_bench["n_iters"],
            "p50_ms": round(runtime_bench["p50_ms"], 3),
            "p95_ms": round(runtime_bench["p95_ms"], 3),
            "mean_ms": round(runtime_bench["mean_ms"], 3),
            "memory_footprint_bytes": runtime_mem,
        },
    }

    summary_path = out_path / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Curriculum expansion trainer (3.2k -> 10k) for little-ocr v2."
    )
    parser.add_argument("--base-dir", type=Path, required=True)
    parser.add_argument("--target-classes", type=int, default=10000)
    parser.add_argument("--mint-per-char", type=int, default=16)
    parser.add_argument("--train-per-class", type=int, default=30)
    parser.add_argument("--val-per-class", type=int, default=3)
    parser.add_argument("--head-steps", type=int, default=2000)
    parser.add_argument("--joint-steps", type=int, default=15000)
    parser.add_argument("--qat-steps", type=int, default=10000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-threads", type=int, default=12)
    parser.add_argument("--vertical-p", type=float, default=0.25)
    parser.add_argument("--jepa-lambda", type=float, default=0.10)
    parser.add_argument("--jepa-every", type=int, default=4)
    parser.add_argument("--jepa-mask-ratio", type=float, default=0.0)
    parser.add_argument(
        "--jepa-cross-view",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--qat-distill",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--kl-temp", type=float, default=3.0)
    parser.add_argument("--kl-weight", type=float, default=0.5)
    parser.add_argument("--cos-weight", type=float, default=0.5)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--freeze-t2-frac", type=float, default=0.15)
    parser.add_argument("--hard-extra-per-char", type=int, default=60)
    parser.add_argument("--hard-oversample-factor", type=int, default=4)
    parser.add_argument("--hard-pair-weight", type=float, default=0.5)
    parser.add_argument("--hard-pair-margin", type=float, default=2.0)
    parser.add_argument(
        "--modular-packs",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--include-punct-alphanum",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--vn-punct-alphanum",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--quant-mode",
        choices=("t2", "q8"),
        default="t2",
    )
    parser.add_argument("--margin-cooldown-frac", type=float, default=0.0)
    parser.add_argument("--glyph-atlas-dir", type=Path, default=None)
    parser.add_argument("--glyph-atlas-max-per-char", type=int, default=15)
    parser.add_argument("--kuzushiji-parquet-dir", type=Path, default=None)
    parser.add_argument("--kuzushiji-parquet-max-per-char", type=int, default=15)
    parser.add_argument("--kmnist-dir", type=Path, default=None)
    parser.add_argument("--kmnist-max-per-char", type=int, default=200)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/v2_nano_10k_curriculum"))
    parser.add_argument("--log-every", type=int, default=250)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    summary = run_curriculum_10k(
        base_dir=args.base_dir,
        target_classes=args.target_classes,
        mint_per_char=args.mint_per_char,
        train_per_class=args.train_per_class,
        val_per_class=args.val_per_class,
        head_steps=args.head_steps,
        joint_steps=args.joint_steps,
        qat_steps=args.qat_steps,
        batch_size=args.batch_size,
        num_threads=args.num_threads,
        jepa_lambda=args.jepa_lambda,
        jepa_every=args.jepa_every,
        jepa_mask_ratio=args.jepa_mask_ratio,
        jepa_cross_view=args.jepa_cross_view,
        qat_distill=args.qat_distill,
        kl_temp=args.kl_temp,
        kl_weight=args.kl_weight,
        cos_weight=args.cos_weight,
        ema_decay=args.ema_decay,
        label_smoothing=args.label_smoothing,
        freeze_t2_frac=args.freeze_t2_frac,
        hard_extra_per_char=args.hard_extra_per_char,
        hard_oversample_factor=args.hard_oversample_factor,
        hard_pair_weight=args.hard_pair_weight,
        hard_pair_margin=args.hard_pair_margin,
        modular_packs=args.modular_packs,
        include_punct_alphanum=args.include_punct_alphanum,
        vn_punct_alphanum=args.vn_punct_alphanum,
        quant_mode=args.quant_mode,
        margin_cooldown_frac=args.margin_cooldown_frac,
        glyph_atlas_dir=args.glyph_atlas_dir,
        glyph_atlas_max_per_char=args.glyph_atlas_max_per_char,
        kuzushiji_parquet_dir=args.kuzushiji_parquet_dir,
        kuzushiji_parquet_max_per_char=args.kuzushiji_parquet_max_per_char,
        kmnist_dir=args.kmnist_dir,
        kmnist_max_per_char=args.kmnist_max_per_char,
        out_dir=args.out_dir,
        log_every=args.log_every,
        seed=args.seed,
        vertical_p=args.vertical_p,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
