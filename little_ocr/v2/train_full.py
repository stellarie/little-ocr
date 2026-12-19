"""Full Pan-CJK multi-font + orientation + historical training & export pipeline for little-ocr v2."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import struct
import time
from typing import Any

import numpy as np
from PIL import Image
import torch

from ..classes import HIRAGANA, KANJI_L1, KANJI_L2, KATAKANA
from .datasets import (
    KMNIST_CHARS,
    load_glyph_atlas_parquet,
    load_kmnist_parquet,
    load_kuzushiji_kanji_dir,
)
from .eval import evaluate_arms
from .export import export_locr, export_modular_q8packs, export_q8pack
from .hillclimb import DistillConfig, train_distilled_qat
from .historical import BalancedScriptSampler, HistoricalSample, split_by_source_doc
from .model import RecogniserV2, V2Config
from .render import AugmentConfig, discover_cjk_fonts, render_glyph
from .runtime import StandaloneRecogniser
from .shootout import CJK_50_CHARS, filter_cjk_fonts, split_fonts
from .taxonomy import (
    PrototypeEntry,
    VocabPack,
    big5_level1_chars,
    build_modular_pack_charsets,
    gb2312_chars,
)
from .train import TrainConfig, train_steps

_FONT_CMAP_CACHE: dict[str, set[int]] = {}


def _parse_cmap_pure_python(font_path: str) -> set[int]:
    """Read Unicode codepoints from a .ttf/.otf/.ttc cmap table (format 4 & 12)."""
    data = Path(font_path).read_bytes()
    if len(data) < 16:
        return set()

    sfnt_off = struct.unpack_from(">I", data, 12)[0] if data[:4] == b"ttcf" else 0
    if sfnt_off + 12 > len(data):
        return set()

    num_tables = struct.unpack_from(">H", data, sfnt_off + 4)[0]
    cmap_off = -1
    for i in range(num_tables):
        rec = sfnt_off + 12 + i * 16
        if rec + 16 > len(data):
            break
        if data[rec : rec + 4] == b"cmap":
            cmap_off = struct.unpack_from(">I", data, rec + 8)[0]
            break
    if cmap_off < 0 or cmap_off + 4 > len(data):
        return set()

    num_subtables = struct.unpack_from(">H", data, cmap_off + 2)[0]
    best_fmt12: int | None = None
    best_fmt4: int | None = None
    for i in range(num_subtables):
        rec = cmap_off + 4 + i * 8
        if rec + 8 > len(data):
            break
        platform_id, encoding_id, sub_rel = struct.unpack_from(">HHI", data, rec)
        sub_off = cmap_off + sub_rel
        if sub_off + 2 > len(data):
            continue
        fmt = struct.unpack_from(">H", data, sub_off)[0]
        if fmt == 12 and (platform_id == 0 or (platform_id == 3 and encoding_id == 10)):
            best_fmt12 = sub_off
        elif fmt == 4 and (platform_id == 0 or (platform_id == 3 and encoding_id == 1)):
            best_fmt4 = sub_off

    codepoints: set[int] = set()
    if best_fmt12 is not None and best_fmt12 + 16 <= len(data):
        n_groups = struct.unpack_from(">I", data, best_fmt12 + 12)[0]
        pos = best_fmt12 + 16
        for _ in range(n_groups):
            if pos + 12 > len(data):
                break
            start_cp, end_cp, _ = struct.unpack_from(">III", data, pos)
            codepoints.update(range(start_cp, end_cp + 1))
            pos += 12
        return codepoints

    if best_fmt4 is not None and best_fmt4 + 14 <= len(data):
        seg_count_x2 = struct.unpack_from(">H", data, best_fmt4 + 6)[0]
        seg_count = seg_count_x2 // 2
        end_off = best_fmt4 + 14
        start_off = end_off + seg_count_x2 + 2
        delta_off = start_off + seg_count_x2
        range_off = delta_off + seg_count_x2
        for i in range(seg_count):
            end_cp = struct.unpack_from(">H", data, end_off + 2 * i)[0]
            start_cp = struct.unpack_from(">H", data, start_off + 2 * i)[0]
            if start_cp == 0xFFFF and end_cp == 0xFFFF:
                continue
            id_delta = struct.unpack_from(">h", data, delta_off + 2 * i)[0]
            id_range_pos = range_off + 2 * i
            id_range_offset = struct.unpack_from(">H", data, id_range_pos)[0]
            if id_range_offset == 0:
                for cp in range(start_cp, end_cp + 1):
                    if (cp + id_delta) & 0xFFFF != 0:
                        codepoints.add(cp)
            else:
                for cp in range(start_cp, end_cp + 1):
                    glyph_pos = id_range_pos + id_range_offset + 2 * (cp - start_cp)
                    if glyph_pos + 2 <= len(data):
                        gid = struct.unpack_from(">H", data, glyph_pos)[0]
                        if gid != 0 and (gid + id_delta) & 0xFFFF != 0:
                            codepoints.add(cp)
    return codepoints


def _get_font_cmap(font_path: str) -> set[int]:
    """Return cached Unicode codepoints supported by a .ttf/.otf/.ttc font."""
    cached = _FONT_CMAP_CACHE.get(font_path)
    if cached is not None:
        return cached
    try:
        from fontTools.ttLib import TTFont  # type: ignore[import-not-found]

        kwargs: dict[str, Any] = {"lazy": True}
        if font_path.lower().endswith(".ttc"):
            kwargs["fontNumber"] = 0
        with TTFont(font_path, **kwargs) as tt:
            cmap = tt.getBestCmap()
            codepoints = set(cmap.keys()) if cmap else set()
    except ImportError:
        try:
            codepoints = _parse_cmap_pure_python(font_path)
        except Exception:
            codepoints = set()
    except Exception:
        codepoints = set()
    _FONT_CMAP_CACHE[font_path] = codepoints
    return codepoints


def build_multifont_dataset(
    chars: tuple[str, ...],
    fonts: list[str],
    samples_per_class: int,
    seed: int,
    aug_cfg: AugmentConfig | None = None,
    vertical_p: float = 0.25,
    img_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Render a (N, 1, img_size, img_size) float32 dataset in [-1, 1] with UAX #50 orientation."""
    rng = np.random.default_rng(seed)
    aug_cfg = aug_cfg or AugmentConfig()
    n_classes = len(chars)
    total = n_classes * samples_per_class
    xs = np.empty((total, 1, img_size, img_size), dtype=np.float32)
    ys = np.empty((total,), dtype=np.int64)

    font_cmaps = {f: _get_font_cmap(f) for f in fonts}
    idx = 0
    for cls_id, ch in enumerate(chars):
        cp = ord(ch)
        supported = [f for f in fonts if cp in font_cmaps[f]]
        if not supported:
            supported = fonts
        for k in range(samples_per_class):
            font_path = supported[(cls_id + k) % len(supported)]
            vertical = vertical_p > 0.0 and float(rng.random()) < vertical_p
            arr = render_glyph(
                ch,
                font_path,
                size=img_size,
                cfg=aug_cfg,
                rng=rng,
                vertical=vertical,
            )
            xs[idx, 0] = (arr.astype(np.float32) / 255.0) * 2.0 - 1.0
            ys[idx] = cls_id
            idx += 1

    return torch.from_numpy(xs), torch.from_numpy(ys)


def _load_historical_tensors(
    samples: list[HistoricalSample],
    char_to_idx: dict[str, int],
    img_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load historical glyph crops as (N, 1, img_size, img_size) float32 in [-1, 1]."""
    xs = np.empty((len(samples), 1, img_size, img_size), dtype=np.float32)
    ys = np.empty((len(samples),), dtype=np.int64)

    for i, sample in enumerate(samples):
        with Image.open(sample.path) as img:
            gray = img.convert("L").resize((img_size, img_size), Image.Resampling.BILINEAR)
            arr = np.asarray(gray, dtype=np.float32)
        xs[i, 0] = (arr / 255.0) * 2.0 - 1.0
        ys[i] = char_to_idx[sample.char]

    return torch.from_numpy(xs), torch.from_numpy(ys)


def _u8_to_model_tensors(
    images_u8: np.ndarray,
    chars: list[str],
    char_to_idx: dict[str, int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert `(N, H, W)` uint8 grayscale crops to `(N, 1, H, W)` float32 in `[-1, 1]`."""
    xs = (images_u8.astype(np.float32) / 255.0) * 2.0 - 1.0
    xs = xs[:, None, :, :]
    ys = np.array([char_to_idx[ch] for ch in chars], dtype=np.int64)
    return torch.from_numpy(xs), torch.from_numpy(ys)


def _split_indices_by_source_doc(
    source_docs: list[str],
    val_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[list[int], list[int]]:
    """Split sample indices by `source_doc` so no book appears in both train and val."""
    doc_to_indices: dict[str, list[int]] = {}
    for idx, doc in enumerate(source_docs):
        doc_to_indices.setdefault(doc, []).append(idx)

    unique_docs = sorted(doc_to_indices.keys())
    if len(unique_docs) < 2 or val_ratio <= 0.0:
        return list(range(len(source_docs))), []

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(unique_docs))
    n_val_docs = max(1, min(len(unique_docs) - 1, int(round(len(unique_docs) * val_ratio))))
    val_docs = {unique_docs[i] for i in order[:n_val_docs]}

    train_idx: list[int] = []
    val_idx: list[int] = []
    for doc in unique_docs:
        if doc in val_docs:
            val_idx.extend(doc_to_indices[doc])
        else:
            train_idx.extend(doc_to_indices[doc])
    return train_idx, val_idx


_COMMON_HIRAGANA: tuple[str, ...] = tuple(
    "あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめもやゆよらりるれろわをん"
)
_COMMON_KATAKANA: tuple[str, ...] = tuple(
    "アイウエオカキクケコサシスセソタチツテトナニヌネノハヒフヘホマミムメモヤユヨラリルレロワヲン"
)
REQUIRED_KANA_PUNCT_82: tuple[str, ...] = tuple(
    "がぎぐげござじずぜぞだぢづでどばびぶべぼぱぴぷぺぽ"
    "ぁぃぅぇぉっゃゅょ"
    "ガギグゲゴザジズゼゾダヂヅデドバビブベボパピプペポヴ"
    "ァィゥェォッャュョー"
    "。、「」『』！？・…（）"
)


def _select_training_chars(
    n_classes: int,
    train_fonts: list[str],
    val_fonts: list[str] | None = None,
    include_kana: bool = True,
) -> tuple[str, ...]:
    """Select up to `n_classes` Pan-CJK characters supported by train & val fonts."""
    if val_fonts is None:
        val_fonts = train_fonts

    train_cmaps = [_get_font_cmap(f) for f in train_fonts]
    val_cmaps = [_get_font_cmap(f) for f in val_fonts]
    min_train = min(2, len(train_fonts))
    min_val = min(1, len(val_fonts))

    def _is_supported(ch: str) -> bool:
        cp = ord(ch)
        n_tr = sum(1 for cmap in train_cmaps if cp in cmap)
        if n_tr < min_train:
            return False
        n_va = sum(1 for cmap in val_cmaps if cp in cmap)
        return n_va >= min_val

    chars: list[str] = []
    seen: set[str] = set()

    def _add_candidates(candidates: Any) -> bool:
        for ch in candidates:
            if ch in seen:
                continue
            seen.add(ch)
            if _is_supported(ch):
                chars.append(ch)
                if len(chars) >= n_classes:
                    return True
        return False

    if include_kana:
        if _add_candidates(
            (
                *KMNIST_CHARS,
                *_COMMON_HIRAGANA,
                *_COMMON_KATAKANA,
                *REQUIRED_KANA_PUNCT_82,
                *HIRAGANA,
                *KATAKANA,
            )
        ):
            return tuple(chars)

    if _add_candidates(CJK_50_CHARS):
        return tuple(chars)
    if _add_candidates(KANJI_L1):
        return tuple(chars)
    if _add_candidates(KANJI_L2):
        return tuple(chars)
    if _add_candidates(gb2312_chars(level1_only=True)):
        return tuple(chars)
    if _add_candidates(big5_level1_chars()):
        return tuple(chars)
    _add_candidates(chr(cp) for cp in range(0x4E00, 0xA000))
    return tuple(chars)


def _make_v2_config(arch: str, n_classes: int, ternary: bool) -> V2Config:
    arch_key = arch.strip().lower()
    if arch_key == "nano":
        return V2Config.nano(n_prototypes=n_classes, ternary=ternary)
    if arch_key == "nano_wide":
        return V2Config.nano_wide(n_prototypes=n_classes, ternary=ternary)
    if arch_key == "base":
        return V2Config.base(n_prototypes=n_classes, ternary=ternary)
    raise ValueError(f"Unsupported arch {arch!r}; expected 'nano', 'nano_wide', or 'base'")


def run_train_full(
    arch: str = "nano",
    n_classes: int = 800,
    fp32_steps: int = 3000,
    qat_steps: int = 1500,
    train_per_class: int = 40,
    val_per_class: int = 5,
    vertical_p: float = 0.25,
    include_kana: bool = True,
    kuzushiji_dir: str | Path | None = None,
    glyph_atlas_dir: str | Path | None = None,
    glyph_atlas_max_per_char: int = 30,
    kuzushiji_parquet_dir: str | Path | None = None,
    kuzushiji_parquet_max_per_char: int = 15,
    kmnist_dir: str | Path | None = None,
    kmnist_max_per_char: int = 200,
    out_dir: str | Path = "runs/v2_full",
    init_from: str | Path | None = None,
    batch_size: int = 64,
    lr: float = 2e-3,
    qat_lr: float = 1e-3,
    kuzushiji_mix_ratio: float = 0.2,
    seed: int = 42,
    bench_iters: int = 20,
    log_every: int = 250,
    jepa_lambda: float = 0.0,
    jepa_mask_ratio: float = 0.25,
    jepa_cross_view: bool = True,
    qat_distill: bool = False,
    kl_temp: float = 3.0,
    ema_decay: float = 0.999,
    modular_packs: bool = False,
) -> dict[str, Any]:
    """Run full Pan-CJK fp32 -> warm-start t2 QAT training, evaluation, and export."""
    t0_total = time.perf_counter()
    arch_key = arch.strip().lower()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    all_fonts = discover_cjk_fonts()
    cjk_fonts = filter_cjk_fonts(all_fonts)
    train_fonts, val_fonts = split_fonts(cjk_fonts)
    chars = _select_training_chars(n_classes, train_fonts, val_fonts, include_kana=include_kana)
    n_classes = len(chars)
    char_to_idx = {ch: i for i, ch in enumerate(chars)}
    missing_required = [ch for ch in REQUIRED_KANA_PUNCT_82 if ch not in char_to_idx]
    required_kana_punct_coverage: dict[str, Any] = {
        "present": len(REQUIRED_KANA_PUNCT_82) - len(missing_required),
        "total": len(REQUIRED_KANA_PUNCT_82),
        "missing": missing_required,
    }
    if include_kana and n_classes >= 200 and missing_required:
        print(
            f"[train_full] WARNING: {len(missing_required)}/{len(REQUIRED_KANA_PUNCT_82)} "
            f"required kana/punct chars missing from vocab: {''.join(missing_required)}",
            flush=True,
        )

    aug_cfg = AugmentConfig()
    t0_data = time.perf_counter()
    x_train, y_train = build_multifont_dataset(
        chars=chars,
        fonts=train_fonts,
        samples_per_class=train_per_class,
        seed=seed,
        aug_cfg=aug_cfg,
        vertical_p=vertical_p,
    )
    x_val, y_val = build_multifont_dataset(
        chars=chars,
        fonts=val_fonts,
        samples_per_class=val_per_class,
        seed=seed + 1000,
        aug_cfg=aug_cfg,
        vertical_p=vertical_p,
    )

    kuzu_info: dict[str, Any] = {
        "enabled": False,
        "dir": str(kuzushiji_dir) if kuzushiji_dir is not None else None,
        "matched_train_pool": 0,
        "sampled_train": 0,
        "matched_val": 0,
    }
    x_kuzu_val: torch.Tensor | None = None
    y_kuzu_val: torch.Tensor | None = None

    if kuzushiji_dir is not None and Path(kuzushiji_dir).exists():
        kuzu_samples, _ = load_kuzushiji_kanji_dir(kuzushiji_dir)
        matched = [s for s in kuzu_samples if s.char in char_to_idx]
        if matched:
            kuzu_train, kuzu_val = split_by_source_doc(matched, val_ratio=0.15, seed=seed)
            kuzu_info["enabled"] = True
            kuzu_info["matched_train_pool"] = len(kuzu_train)
            kuzu_info["matched_val"] = len(kuzu_val)

            if kuzu_train and kuzushiji_mix_ratio > 0.0:
                sampler = BalancedScriptSampler(kuzu_train, seed=seed)
                n_mix = max(1, int(round(x_train.shape[0] * kuzushiji_mix_ratio)))
                sampled = sampler.sample_batch(n_mix)
                xk_tr, yk_tr = _load_historical_tensors(sampled, char_to_idx)
                x_train = torch.cat([x_train, xk_tr], dim=0)
                y_train = torch.cat([y_train, yk_tr], dim=0)
                kuzu_info["sampled_train"] = len(sampled)

            if kuzu_val:
                x_kuzu_val, y_kuzu_val = _load_historical_tensors(kuzu_val, char_to_idx)

    glyph_atlas_info: dict[str, Any] = {
        "enabled": False,
        "dir": str(glyph_atlas_dir) if glyph_atlas_dir is not None else None,
        "max_per_char": glyph_atlas_max_per_char,
        "matched_train": 0,
        "matched_val": 0,
    }
    x_ga_val: torch.Tensor | None = None
    y_ga_val: torch.Tensor | None = None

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
                    ga_imgs[tr_idx],
                    [ga_chars[i] for i in tr_idx],
                    char_to_idx,
                )
                x_train = torch.cat([x_train, xga_tr], dim=0)
                y_train = torch.cat([y_train, yga_tr], dim=0)
            if va_idx:
                x_ga_val, y_ga_val = _u8_to_model_tensors(
                    ga_imgs[va_idx],
                    [ga_chars[i] for i in va_idx],
                    char_to_idx,
                )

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
                    kp_imgs[tr_idx],
                    [kp_chars[i] for i in tr_idx],
                    char_to_idx,
                )
                x_train = torch.cat([x_train, xkp_tr], dim=0)
                y_train = torch.cat([y_train, ykp_tr], dim=0)
            if va_idx:
                x_kp_val, y_kp_val = _u8_to_model_tensors(
                    kp_imgs[va_idx],
                    [kp_chars[i] for i in va_idx],
                    char_to_idx,
                )

    kmnist_info: dict[str, Any] = {
        "enabled": False,
        "dir": str(kmnist_dir) if kmnist_dir is not None else None,
        "max_per_char": kmnist_max_per_char,
        "matched_train": 0,
        "matched_val": 0,
    }
    x_kmnist_val: torch.Tensor | None = None
    y_kmnist_val: torch.Tensor | None = None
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
                km_imgs[keep_idx],
                [km_chars[i] for i in keep_idx],
                char_to_idx,
            )
            x_train = torch.cat([x_train, xkm_tr], dim=0)
            y_train = torch.cat([y_train, ykm_tr], dim=0)

        try:
            km_val_imgs, km_val_chars, _ = load_kmnist_parquet(kmnist_dir, split="test", size=32)
        except FileNotFoundError:
            km_val_imgs, km_val_chars = np.empty((0, 32, 32), dtype=np.uint8), []
        val_keep_idx = [i for i, ch in enumerate(km_val_chars) if ch in char_to_idx]
        if val_keep_idx:
            kmnist_info["enabled"] = True
            kmnist_info["matched_val"] = len(val_keep_idx)
            x_kmnist_val, y_kmnist_val = _u8_to_model_tensors(
                km_val_imgs[val_keep_idx],
                [km_val_chars[i] for i in val_keep_idx],
                char_to_idx,
            )

    data_sec = time.perf_counter() - t0_data

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_train = x_train.to(device)
    y_train = y_train.to(device)
    x_val = x_val.to(device)
    y_val = y_val.to(device)
    if x_kuzu_val is not None and y_kuzu_val is not None:
        x_kuzu_val = x_kuzu_val.to(device)
        y_kuzu_val = y_kuzu_val.to(device)
    if x_ga_val is not None and y_ga_val is not None:
        x_ga_val = x_ga_val.to(device)
        y_ga_val = y_ga_val.to(device)
    if x_kp_val is not None and y_kp_val is not None:
        x_kp_val = x_kp_val.to(device)
        y_kp_val = y_kp_val.to(device)
    if x_kmnist_val is not None and y_kmnist_val is not None:
        x_kmnist_val = x_kmnist_val.to(device)
        y_kmnist_val = y_kmnist_val.to(device)

    fp32_cfg = TrainConfig(
        lr=lr,
        batch_size=batch_size,
        total_steps=fp32_steps,
        margin_delay_frac=0.15,
        seed=seed,
        log_every=log_every,
        log_prefix="fp32",
        jepa_lambda=jepa_lambda,
        jepa_mask_ratio=jepa_mask_ratio,
        jepa_cross_view=jepa_cross_view,
    )
    qat_cfg = TrainConfig(
        lr=qat_lr,
        batch_size=batch_size,
        total_steps=qat_steps,
        margin_start=0.0 if qat_distill else 0.15,
        margin_end=0.0 if qat_distill else 0.15,
        margin_ramp_frac=0.0 if qat_distill else 0.4,
        seed=seed,
        log_every=log_every,
        log_prefix="qat",
        jepa_lambda=jepa_lambda,
        jepa_mask_ratio=jepa_mask_ratio,
        jepa_cross_view=jepa_cross_view,
    )
    eval_max = 20000 if int(x_train.shape[0]) > 20000 else None

    # 1. Train fp32 model
    print(
        f"[train_full] Starting fp32 phase ({fp32_steps} steps, "
        f"{x_train.shape[0]} train samples, {n_classes} classes, device={device})...",
        flush=True,
    )
    torch.manual_seed(seed)
    model_fp32 = RecogniserV2(_make_v2_config(arch_key, n_classes, ternary=False)).to(device)
    if init_from is not None:
        ckpt_sd = torch.load(init_from, map_location=device, weights_only=True)
        model_sd = model_fp32.state_dict()
        compatible = {
            k: v for k, v in ckpt_sd.items()
            if k in model_sd and model_sd[k].shape == v.shape
        }
        model_fp32.load_state_dict(compatible, strict=False)
        print(
            f"[train_full] Warm-started fp32 from {init_from} "
            f"({len(compatible)}/{len(model_sd)} tensors loaded)",
            flush=True,
        )
    t0_fp32 = time.perf_counter()
    res_fp32 = train_steps(
        model_fp32,
        x_train,
        y_train,
        cfg=fp32_cfg,
        eval_train_max_samples=eval_max,
    )
    fp32_sec = time.perf_counter() - t0_fp32
    fp32_ckpt = out_path / "fp32.pt"
    torch.save(model_fp32.state_dict(), fp32_ckpt)
    fp32_sps = (fp32_steps * min(batch_size, int(x_train.shape[0]))) / max(fp32_sec, 1e-6)
    print(
        f"[train_full] Finished fp32 phase in {fp32_sec:.1f}s "
        f"({fp32_sps:.1f} samples/s, loss={res_fp32['final_loss']:.4f}, acc={res_fp32['final_acc']:.4f})",
        flush=True,
    )

    # 2. Warm-start t2 QAT from fp32 weights (plain or distilled + EMA)
    print(
        f"[train_full] Starting qat phase ({qat_steps} steps, lr={qat_lr}, distill={qat_distill})...",
        flush=True,
    )
    torch.manual_seed(seed)
    model_t2 = RecogniserV2(_make_v2_config(arch_key, n_classes, ternary=True)).to(device)
    t0_qat = time.perf_counter()
    if qat_distill:
        distill_cfg = DistillConfig(kl_temp=kl_temp, ema_decay=ema_decay)
        res_t2 = train_distilled_qat(
            model_fp32,
            model_t2,
            x_train,
            y_train,
            train_cfg=qat_cfg,
            distill_cfg=distill_cfg,
            eval_train_max_samples=eval_max,
        )
    else:
        model_t2.load_state_dict(model_fp32.state_dict())
        res_t2 = train_steps(
            model_t2,
            x_train,
            y_train,
            cfg=qat_cfg,
            eval_train_max_samples=eval_max,
        )
    qat_sec = time.perf_counter() - t0_qat
    t2_ckpt = out_path / "t2.pt"
    torch.save(model_t2.state_dict(), t2_ckpt)
    qat_sps = (qat_steps * min(batch_size, int(x_train.shape[0]))) / max(qat_sec, 1e-6)
    print(
        f"[train_full] Finished qat phase in {qat_sec:.1f}s "
        f"({qat_sps:.1f} samples/s, loss={res_t2['final_loss']:.4f}, "
        f"acc={res_t2['final_acc']:.4f}, zero_rate={res_t2['telemetry']['t2_zero_rate']:.4f})",
        flush=True,
    )

    # 3. Evaluate Arm A (fp32), Arm B (t2), Arm C (t2 + q8) on held-out fonts (+ historical books)
    val_arms = evaluate_arms(model_fp32, model_t2, x_val, y_val)
    val_arms_kuzushiji: dict[str, float] | None = None
    if x_kuzu_val is not None and y_kuzu_val is not None:
        val_arms_kuzushiji = evaluate_arms(model_fp32, model_t2, x_kuzu_val, y_kuzu_val)
    val_arms_glyph_atlas: dict[str, float] | None = None
    if x_ga_val is not None and y_ga_val is not None:
        val_arms_glyph_atlas = evaluate_arms(model_fp32, model_t2, x_ga_val, y_ga_val)
    val_arms_kuzushiji_parquet: dict[str, float] | None = None
    if x_kp_val is not None and y_kp_val is not None:
        val_arms_kuzushiji_parquet = evaluate_arms(model_fp32, model_t2, x_kp_val, y_kp_val)
    val_arms_kmnist: dict[str, float] | None = None
    if x_kmnist_val is not None and y_kmnist_val is not None:
        val_arms_kmnist = evaluate_arms(model_fp32, model_t2, x_kmnist_val, y_kmnist_val)

    # 4. Export packed t2 backbone (.locr) and q8 prototypes (.q8pack)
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
            for i, ch in enumerate(chars)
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
        charsets = build_modular_pack_charsets(chars)
        non_empty = [name for name, pack_chars in charsets.items() if pack_chars]
        if non_empty:
            modular_packs_meta = export_modular_q8packs(
                model_t2.head.weight,
                chars,
                out_path / "packs",
                cos_scale=float(model_t2.head.scale),
                pack_names=non_empty,
            )
    export_sec = time.perf_counter() - t0_export

    # 5. Verify standalone runtime & measure warm latency
    recogniser = StandaloneRecogniser(locr_path, q8pack_path)
    runtime_bench = recogniser.benchmark(n_iters=bench_iters, top_k=min(5, n_classes))
    runtime_mem = recogniser.memory_footprint_bytes()

    total_sec = time.perf_counter() - t0_total
    locr_bytes = locr_path.stat().st_size
    q8pack_bytes = q8pack_path.stat().st_size

    summary: dict[str, Any] = {
        "arch": arch_key,
        "device": str(device),
        "n_classes": n_classes,
        "include_kana": include_kana,
        "required_kana_punct_coverage": required_kana_punct_coverage,
        "vertical_p": vertical_p,
        "train_samples": int(x_train.shape[0]),
        "val_samples": int(x_val.shape[0]),
        "train_fonts": [Path(f).name for f in train_fonts],
        "val_fonts": [Path(f).name for f in val_fonts],
        "kuzushiji": kuzu_info,
        "glyph_atlas": glyph_atlas_info,
        "kuzushiji_parquet": kuzushiji_parquet_info,
        "kmnist": kmnist_info,
        "train_cfg": {
            "fp32_steps": fp32_steps,
            "qat_steps": qat_steps,
            "batch_size": batch_size,
            "lr": lr,
            "qat_lr": qat_lr,
            "seed": seed,
            "jepa_lambda": jepa_lambda,
            "jepa_mask_ratio": jepa_mask_ratio,
            "jepa_cross_view": jepa_cross_view,
            "qat_distill": qat_distill,
            "kl_temp": kl_temp,
            "ema_decay": ema_decay,
            "modular_packs": modular_packs,
        },
        "timing": {
            "data_gen_sec": round(data_sec, 3),
            "fp32_train_sec": round(fp32_sec, 3),
            "fp32_samples_per_sec": round(fp32_sps, 1),
            "qat_train_sec": round(qat_sec, 3),
            "qat_samples_per_sec": round(qat_sps, 1),
            "export_sec": round(export_sec, 3),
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
        },
        "val_arms": {k: round(v, 4) for k, v in val_arms.items()},
        "exports": {
            "fp32_ckpt": str(fp32_ckpt),
            "t2_ckpt": str(t2_ckpt),
            "locr_path": str(locr_path),
            "locr_bytes": int(locr_bytes),
            "q8pack_path": str(q8pack_path),
            "q8pack_bytes": int(q8pack_bytes),
            "total_bytes": int(locr_bytes + q8pack_bytes),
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
    if qat_distill:
        summary["train_metrics"]["t2_teacher_cos"] = round(
            float(res_t2["teacher_student_cos"]), 4
        )
        summary["train_metrics"]["qat_ema_updates"] = int(res_t2["ema_updates"])
    if modular_packs_meta is not None:
        summary["exports"]["modular_packs"] = modular_packs_meta
    if val_arms_kuzushiji is not None:
        summary["val_arms_kuzushiji"] = {
            k: round(v, 4) for k, v in val_arms_kuzushiji.items()
        }
    if val_arms_glyph_atlas is not None:
        summary["val_arms_glyph_atlas"] = {
            k: round(v, 4) for k, v in val_arms_glyph_atlas.items()
        }
    if val_arms_kuzushiji_parquet is not None:
        summary["val_arms_kuzushiji_parquet"] = {
            k: round(v, 4) for k, v in val_arms_kuzushiji_parquet.items()
        }
    if val_arms_kmnist is not None:
        summary["val_arms_kmnist"] = {
            k: round(v, 4) for k, v in val_arms_kmnist.items()
        }

    summary_path = out_path / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Full Pan-CJK multi-font + orientation + historical training & export pipeline"
    )
    parser.add_argument("--arch", choices=("nano", "nano_wide", "base"), default="nano")
    parser.add_argument("--classes", type=int, default=800)
    parser.add_argument("--fp32-steps", type=int, default=3000)
    parser.add_argument("--qat-steps", type=int, default=1500)
    parser.add_argument("--train-per-class", type=int, default=40)
    parser.add_argument("--val-per-class", type=int, default=5)
    parser.add_argument("--vertical-p", type=float, default=0.25)
    parser.add_argument(
        "--include-kana",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--kuzushiji-dir", type=Path, default=None)
    parser.add_argument("--glyph-atlas-dir", type=Path, default=None)
    parser.add_argument("--glyph-atlas-max-per-char", type=int, default=30)
    parser.add_argument("--kuzushiji-parquet-dir", type=Path, default=None)
    parser.add_argument("--kuzushiji-parquet-max-per-char", type=int, default=15)
    parser.add_argument("--kmnist-dir", type=Path, default=None)
    parser.add_argument("--kmnist-max-per-char", type=int, default=200)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/v2_full"))
    parser.add_argument("--init-from", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--qat-lr", type=float, default=1e-3)
    parser.add_argument("--kuzushiji-mix-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=250)
    parser.add_argument("--jepa-lambda", type=float, default=0.0)
    parser.add_argument("--jepa-mask-ratio", type=float, default=0.25)
    parser.add_argument(
        "--jepa-cross-view",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--qat-distill",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--kl-temp", type=float, default=3.0)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument(
        "--modular-packs",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    summary = run_train_full(
        arch=args.arch,
        n_classes=args.classes,
        fp32_steps=args.fp32_steps,
        qat_steps=args.qat_steps,
        train_per_class=args.train_per_class,
        val_per_class=args.val_per_class,
        vertical_p=args.vertical_p,
        include_kana=args.include_kana,
        kuzushiji_dir=args.kuzushiji_dir,
        glyph_atlas_dir=args.glyph_atlas_dir,
        glyph_atlas_max_per_char=args.glyph_atlas_max_per_char,
        kuzushiji_parquet_dir=args.kuzushiji_parquet_dir,
        kuzushiji_parquet_max_per_char=args.kuzushiji_parquet_max_per_char,
        kmnist_dir=args.kmnist_dir,
        kmnist_max_per_char=args.kmnist_max_per_char,
        out_dir=args.out_dir,
        init_from=args.init_from,
        batch_size=args.batch_size,
        lr=args.lr,
        qat_lr=args.qat_lr,
        kuzushiji_mix_ratio=args.kuzushiji_mix_ratio,
        seed=args.seed,
        log_every=args.log_every,
        jepa_lambda=args.jepa_lambda,
        jepa_mask_ratio=args.jepa_mask_ratio,
        jepa_cross_view=args.jepa_cross_view,
        qat_distill=args.qat_distill,
        kl_temp=args.kl_temp,
        ema_decay=args.ema_decay,
        modular_packs=args.modular_packs,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
