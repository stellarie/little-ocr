"""Zero-shot prototype minting, held-out font evaluation, and latency/RAM scaling benchmark."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
from PIL import ImageFont
import torch

from .export import export_q8pack, load_q8pack
from .render import AugmentConfig, discover_cjk_fonts, render_glyph
from .runtime import StandaloneRecogniser
from .shootout import filter_cjk_fonts, split_fonts
from .taxonomy import PrototypeEntry, VocabPack


def select_unseen_cjk_chars(
    n_chars: int,
    existing_chars: set[str],
    fonts: list[str],
) -> list[str]:
    """Find ``n_chars`` CJK characters in U+4E00..U+9FFF not in ``existing_chars`` and non-empty in all fonts."""
    loaded_fonts: list[ImageFont.FreeTypeFont] = []
    for path in fonts:
        try:
            loaded_fonts.append(ImageFont.truetype(path, size=24))
        except OSError:
            continue
    if len(loaded_fonts) != len(fonts):
        raise RuntimeError(f"Failed to load all {len(fonts)} fonts (loaded {len(loaded_fonts)})")

    selected: list[str] = []
    for cp in range(0x4E00, 0x9FFF + 1):
        ch = chr(cp)
        if ch in existing_chars:
            continue
        supported = True
        for font in loaded_fonts:
            try:
                if font.getmask(ch).getbbox() is None:
                    supported = False
                    break
            except Exception:
                supported = False
                break
        if supported:
            selected.append(ch)
            if len(selected) >= n_chars:
                break

    if len(selected) < n_chars:
        raise RuntimeError(
            f"Only found {len(selected)} unseen CJK characters supported across all {len(fonts)} fonts "
            f"(requested {n_chars})"
        )
    return selected


def mint_prototypes(
    recogniser: StandaloneRecogniser,
    chars: list[str],
    train_fonts: list[str],
    samples_per_char: int = 10,
    seed: int = 42,
) -> np.ndarray:
    """Mint L2-normalized prototypes by averaging backbone embeddings over train fonts."""
    rng = np.random.default_rng(seed)
    mint_aug = AugmentConfig(
        invert_p=0.5,
        stroke_ops=("none",),
        max_rotation_deg=3.0,
        blur_p=0.1,
        noise_std=2.0,
        outline_p=0.0,
    )
    img_size = recogniser.img_size
    embed_dim = recogniser.embed_dim
    protos = np.empty((len(chars), embed_dim), dtype=np.float32)

    for i, ch in enumerate(chars):
        acc = np.zeros((embed_dim,), dtype=np.float64)
        for k in range(samples_per_char):
            font_path = train_fonts[k % len(train_fonts)]
            cell = render_glyph(ch, font_path, size=img_size, cfg=mint_aug, rng=rng)
            emb = recogniser.encode(cell, bypass_cache=True)
            acc += emb.astype(np.float64)
        mean_emb = acc / float(samples_per_char)
        norm = float(np.linalg.norm(mean_emb))
        protos[i] = (mean_emb / max(norm, 1e-12)).astype(np.float32)

    return protos


def build_heldout_eval_set(
    chars: list[str],
    val_fonts: list[str],
    samples_per_char: int = 2,
    img_size: int = 32,
    seed: int = 123,
) -> tuple[list[np.ndarray], list[str]]:
    """Render held-out evaluation glyphs from unseen validation fonts."""
    rng = np.random.default_rng(seed)
    eval_aug = AugmentConfig()
    cells: list[np.ndarray] = []
    labels: list[str] = []

    for i, ch in enumerate(chars):
        for k in range(samples_per_char):
            font_path = val_fonts[(i + k) % len(val_fonts)]
            cell = render_glyph(ch, font_path, size=img_size, cfg=eval_aug, rng=rng)
            cells.append(cell)
            labels.append(ch)
    return cells, labels


def evaluate_recogniser(
    recogniser: StandaloneRecogniser,
    cells: list[np.ndarray],
    labels: list[str],
) -> dict[str, Any]:
    """Evaluate top-1 and top-5 accuracy on rendered glyphs."""
    total = len(cells)
    top1_hits = 0
    top5_hits = 0
    t0 = time.perf_counter()

    for cell, target_ch in zip(cells, labels):
        preds = recogniser.predict_topk(cell, top_k=5, bypass_cache=True)
        pred_chars = [p["char"] for p in preds]
        if pred_chars and pred_chars[0] == target_ch:
            top1_hits += 1
        if target_ch in pred_chars:
            top5_hits += 1

    elapsed_s = time.perf_counter() - t0
    return {
        "n_prototypes": recogniser.n_prototypes,
        "n_samples": total,
        "top1_hits": top1_hits,
        "top5_hits": top5_hits,
        "top1_acc": top1_hits / max(1, total),
        "top5_acc": top5_hits / max(1, total),
        "eval_seconds": elapsed_s,
    }


def create_synthetic_pack(
    n_prototypes: int,
    embed_dim: int,
    out_path: Path,
    cos_scale: float = 24.0,
    seed: int = 999,
) -> dict[str, Any]:
    """Create a synthetic N-prototype .q8pack for latency and RAM benchmarking."""
    rng = np.random.default_rng(seed)
    w = rng.standard_normal((n_prototypes, embed_dim), dtype=np.float32)
    norms = np.linalg.norm(w, axis=-1, keepdims=True)
    w = w / np.maximum(norms, 1e-12)
    entries = [
        PrototypeEntry(
            prototype_id=i,
            character_id=i,
            char=chr(0x4E00 + (i % 20000)),
            script_id="bench_10k",
            pack_name="bench_10k",
        )
        for i in range(n_prototypes)
    ]
    pack = VocabPack(name="bench_10k", entries=entries)
    return export_q8pack(torch.from_numpy(w), pack, out_path, cos_scale=cos_scale)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Mint 1,000 zero-shot CJK prototypes, evaluate on unseen fonts, and benchmark latency/RAM."
    )
    parser.add_argument(
        "--locr",
        type=Path,
        default=Path("runs/v2_nano_3200/little_ocr_v2_nano.locr"),
        help="Path to trained .locr backbone.",
    )
    parser.add_argument(
        "--base-pack",
        type=Path,
        default=Path("runs/v2_nano_3200/pan_cjk.q8pack"),
        help="Path to existing 3,200-class .q8pack.",
    )
    parser.add_argument(
        "--out-pack",
        type=Path,
        default=Path("runs/v2_nano_3200/zeroshot_1000.q8pack"),
        help="Output path for minted 1,000-class zero-shot .q8pack.",
    )
    parser.add_argument(
        "--bench-10k-pack",
        type=Path,
        default=Path("runs/v2_nano_3200/_bench_10k.q8pack"),
        help="Output path for synthetic 10,000-prototype .q8pack.",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("runs/v2_nano_3200/zeroshot_eval.json"),
        help="Output path for summary JSON.",
    )
    parser.add_argument("--n-unseen", type=int, default=1000)
    parser.add_argument("--mint-samples", type=int, default=10)
    parser.add_argument("--eval-samples", type=int, default=2)
    parser.add_argument("--bench-iters", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    all_fonts = discover_cjk_fonts()
    cjk_fonts = filter_cjk_fonts(all_fonts, max_fonts=16)
    train_fonts, val_fonts = split_fonts(cjk_fonts, val_frac=0.25)
    print(
        f"Discovered {len(cjk_fonts)} CJK fonts "
        f"({len(train_fonts)} train / {len(val_fonts)} held-out val)"
    )

    base_header, _, _ = load_q8pack(args.base_pack)
    existing_chars = {str(e["char"]) for e in base_header["entries"]}
    base_n = int(base_header["n_prototypes"])
    embed_dim = int(base_header["embed_dim"])
    cos_scale = float(base_header.get("cos_scale", 24.0))
    print(f"Loaded base pack: {base_n} prototypes, embed_dim={embed_dim}, cos_scale={cos_scale}")

    unseen_chars = select_unseen_cjk_chars(args.n_unseen, existing_chars, cjk_fonts)
    print(f"Selected {len(unseen_chars)} unseen CJK chars supported in all {len(cjk_fonts)} fonts")

    rec_3k2 = StandaloneRecogniser(
        args.locr, args.base_pack, cache_size=0, use_little_gemm=True
    )
    print(f"StandaloneRecogniser backend: {rec_3k2.backend}")

    t_mint = time.perf_counter()
    protos = mint_prototypes(
        rec_3k2,
        unseen_chars,
        train_fonts=train_fonts,
        samples_per_char=args.mint_samples,
        seed=args.seed,
    )
    mint_s = time.perf_counter() - t_mint
    print(f"Minted {len(unseen_chars)} prototypes in {mint_s:.2f}s (zero retraining)")

    zs_entries = [
        PrototypeEntry(
            prototype_id=i,
            character_id=base_n + i,
            char=ch,
            script_id="zeroshot_cjk",
            pack_name="zeroshot_1000",
        )
        for i, ch in enumerate(unseen_chars)
    ]
    zs_pack = VocabPack(name="zeroshot_1000", entries=zs_entries)
    zs_export_info = export_q8pack(
        torch.from_numpy(protos), zs_pack, args.out_pack, cos_scale=cos_scale
    )
    print(
        f"Exported {args.out_pack} ({zs_export_info['file_bytes']:,} bytes, "
        f"{zs_export_info['bytes_per_prototype']} B/proto)"
    )

    eval_cells, eval_labels = build_heldout_eval_set(
        unseen_chars,
        val_fonts=val_fonts,
        samples_per_char=args.eval_samples,
        img_size=rec_3k2.img_size,
        seed=args.seed + 100,
    )
    print(f"Rendered {len(eval_cells)} held-out glyphs from {len(val_fonts)} unseen fonts")

    rec_1k = StandaloneRecogniser(
        args.locr, args.out_pack, cache_size=0, use_little_gemm=True
    )
    eval_1k = evaluate_recogniser(rec_1k, eval_cells, eval_labels)
    print(
        f"1,000-way zero-shot: top-1={eval_1k['top1_acc']*100:.2f}% "
        f"({eval_1k['top1_hits']}/{eval_1k['n_samples']}), "
        f"top-5={eval_1k['top5_acc']*100:.2f}% "
        f"({eval_1k['top5_hits']}/{eval_1k['n_samples']})"
    )

    rec_4k2 = StandaloneRecogniser(
        args.locr, [args.base_pack, args.out_pack], cache_size=0, use_little_gemm=True
    )
    eval_4k2 = evaluate_recogniser(rec_4k2, eval_cells, eval_labels)
    print(
        f"4,200-way combined:  top-1={eval_4k2['top1_acc']*100:.2f}% "
        f"({eval_4k2['top1_hits']}/{eval_4k2['n_samples']}), "
        f"top-5={eval_4k2['top5_acc']*100:.2f}% "
        f"({eval_4k2['top5_hits']}/{eval_4k2['n_samples']})"
    )

    create_synthetic_pack(
        n_prototypes=10000,
        embed_dim=embed_dim,
        out_path=args.bench_10k_pack,
        cos_scale=cos_scale,
        seed=args.seed + 999,
    )
    rec_10k = StandaloneRecogniser(
        args.locr, args.bench_10k_pack, cache_size=0, use_little_gemm=True
    )

    bench_results: dict[str, Any] = {}
    for label, rec in [
        ("3200", rec_3k2),
        ("4200", rec_4k2),
        ("10000", rec_10k),
    ]:
        timing = rec.benchmark(n_iters=args.bench_iters, top_k=5)
        mem = rec.memory_footprint_bytes()
        bench_results[label] = {
            "n_prototypes": rec.n_prototypes,
            "backend": timing["backend"],
            "p50_ms": timing["p50_ms"],
            "p95_ms": timing["p95_ms"],
            "mean_ms": timing["mean_ms"],
            "memory_footprint_bytes": mem,
        }
        print(
            f"Bench {label:>5} protos ({timing['backend']}): "
            f"p50={timing['p50_ms']:.3f} ms, p95={timing['p95_ms']:.3f} ms, "
            f"total_ram={mem['total_bytes']/1024:.1f} KB "
            f"(proto_q8={mem['prototype_q8_bytes']/1024:.1f} KB)"
        )

    summary = {
        "locr_path": str(args.locr),
        "base_pack_path": str(args.base_pack),
        "zeroshot_pack_path": str(args.out_pack),
        "bench_10k_pack_path": str(args.bench_10k_pack),
        "backend": rec_3k2.backend,
        "fonts": {
            "total": len(cjk_fonts),
            "train_count": len(train_fonts),
            "val_count": len(val_fonts),
            "train_fonts": [Path(p).name for p in train_fonts],
            "val_fonts": [Path(p).name for p in val_fonts],
        },
        "minting": {
            "n_unseen_chars": len(unseen_chars),
            "samples_per_char": args.mint_samples,
            "mint_seconds": mint_s,
            "pack_export": zs_export_info,
        },
        "eval_zeroshot_1000way": eval_1k,
        "eval_combined_4200way": eval_4k2,
        "benchmarks": bench_results,
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved summary JSON to {args.out_json}")


if __name__ == "__main__":
    main()
