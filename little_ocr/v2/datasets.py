from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
import io
from pathlib import Path
import re
import shutil
from typing import Any
import urllib.request

import numpy as np
from PIL import Image
import pyarrow.parquet as pq

from little_ocr.v2.historical import HistoricalSample
from little_ocr.v2.taxonomy import PrototypeEntry, VocabPack

_IMAGE_EXTENSIONS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"})
_CODEPOINT_DIR_RE = re.compile(r"^[Uu]\+([0-9A-Fa-f]{4,6})$")
KMNIST_CHARS: tuple[str, ...] = ("お", "き", "す", "つ", "な", "は", "ま", "や", "れ", "を")


@dataclass(frozen=True)
class DatasetLicense:
    """License and redistribution metadata for an external historical dataset."""

    dataset_id: str
    license_name: str
    commercial_redistribution_allowed: bool
    source_url: str
    notes: str = ""


DATASET_LICENSES: dict[str, DatasetLicense] = {
    "kuzushiji-kanji": DatasetLicense(
        dataset_id="kuzushiji-kanji",
        license_name="CC BY-SA 4.0",
        commercial_redistribution_allowed=True,
        source_url="http://codh.rois.ac.jp/kmnist/dataset/kkanji/",
        notes="CODH Kuzushiji-Kanji dataset; attribution and share-alike required.",
    ),
    "kuzushiji-49": DatasetLicense(
        dataset_id="kuzushiji-49",
        license_name="CC BY-SA 4.0",
        commercial_redistribution_allowed=True,
        source_url="http://codh.rois.ac.jp/kmnist/dataset/k49/",
        notes="CODH Kuzushiji-49 dataset; attribution and share-alike required.",
    ),
    "jiezi": DatasetLicense(
        dataset_id="jiezi",
        license_name="CC BY-NC-ND 4.0",
        commercial_redistribution_allowed=False,
        source_url="https://huggingface.co/datasets/Ran0/JieZi",
        notes="Non-commercial, no-derivatives license; do not redistribute commercially.",
    ),
    "glyph-atlas-kanji": DatasetLicense(
        dataset_id="glyph-atlas-kanji",
        license_name="CC BY-SA 4.0",
        commercial_redistribution_allowed=True,
        source_url="https://huggingface.co/datasets/glyphatlas/glyph-atlas-kanji",
        notes="Glyph Atlas Kanji dataset; attribution and share-alike required.",
    ),
    "kmnist": DatasetLicense(
        dataset_id="kmnist",
        license_name="CC BY-SA 4.0",
        commercial_redistribution_allowed=True,
        source_url="http://codh.rois.ac.jp/kmnist/",
        notes="CODH Kuzushiji-MNIST (10-class hiragana) dataset; attribution and share-alike required.",
    ),
}


JIEZI_SCRIPT_MAP: dict[str, str] = {
    "oracle": "oracle",
    "oracle_bone": "oracle",
    "oracle bone": "oracle",
    "jiaguwen": "oracle",
    "甲骨文": "oracle",
    "bronze": "bronze",
    "bronze_script": "bronze",
    "bronze script": "bronze",
    "jinwen": "bronze",
    "金文": "bronze",
    "seal": "seal",
    "small_seal": "seal",
    "small seal": "seal",
    "seal_script": "seal",
    "seal script": "seal",
    "xiaozhuan": "seal",
    "zhuan": "seal",
    "篆书": "seal",
    "篆書": "seal",
    "小篆": "seal",
    "clerical": "clerical",
    "clerical_script": "clerical",
    "clerical script": "clerical",
    "lishu": "clerical",
    "隶书": "clerical",
    "隸書": "clerical",
    "regular": "regular",
    "regular_script": "regular",
    "regular script": "regular",
    "kaishu": "regular",
    "楷书": "regular",
    "楷書": "regular",
    "running": "running",
    "xingshu": "running",
    "行书": "running",
    "行書": "running",
    "cursive": "cursive",
    "caoshu": "cursive",
    "草书": "cursive",
    "草書": "cursive",
    "kuzushiji": "kuzushiji",
}


def get_dataset_license(dataset_id: str) -> DatasetLicense:
    """Return license metadata for a known dataset identifier."""
    key = dataset_id.strip().lower()
    if key not in DATASET_LICENSES:
        raise KeyError(f"Unknown dataset license id: {dataset_id!r}")
    return DATASET_LICENSES[key]


def _extract_source_doc(filename: str) -> str:
    """Extract a stable document/book identifier from an image filename prefix."""
    stem = Path(filename).stem
    if "_" in stem:
        return stem.split("_", 1)[0]
    if "-" in stem:
        return stem.split("-", 1)[0]
    return stem


def _normalize_jiezi_script(raw_script: Any) -> str:
    if raw_script is None:
        return "unknown"
    text = str(raw_script).strip()
    if not text:
        return "unknown"
    lowered = text.lower()
    if lowered in JIEZI_SCRIPT_MAP:
        return JIEZI_SCRIPT_MAP[lowered]
    if text in JIEZI_SCRIPT_MAP:
        return JIEZI_SCRIPT_MAP[text]
    return lowered.replace(" ", "_")


def _build_vocab_pack_from_pairs(
    pairs: Iterable[tuple[str, str]],
    pack_name: str,
) -> VocabPack:
    """Build a deterministic VocabPack from `(char, script_id)` pairs."""
    unique_pairs = sorted(set(pairs))
    char_to_id: dict[str, int] = {}
    entries: list[PrototypeEntry] = []

    for proto_id, (char, script_id) in enumerate(unique_pairs):
        if char not in char_to_id:
            char_to_id[char] = len(char_to_id)
        entries.append(
            PrototypeEntry(
                prototype_id=proto_id,
                character_id=char_to_id[char],
                char=char,
                script_id=script_id,
                pack_name=pack_name,
            )
        )

    return VocabPack(name=pack_name, entries=entries)


def _build_vocab_pack(samples: list[HistoricalSample], pack_name: str) -> VocabPack:
    """Build a deterministic VocabPack from historical samples."""
    return _build_vocab_pack_from_pairs(
        ((s.char, s.script_id) for s in samples),
        pack_name=pack_name,
    )


def _decode_parquet_image_u8(raw_image: Any, size: int) -> np.ndarray:
    """Decode a HuggingFace Parquet image struct (`{'bytes': ..., 'path': ...}`) or raw bytes."""
    if isinstance(raw_image, dict):
        img_bytes = raw_image.get("bytes")
    else:
        img_bytes = raw_image
    if not isinstance(img_bytes, (bytes, bytearray, memoryview)):
        raise ValueError(f"Unsupported Parquet image payload type: {type(raw_image).__name__}")
    with Image.open(io.BytesIO(bytes(img_bytes))) as img:
        gray = img.convert("L").resize((size, size), Image.Resampling.BILINEAR)
        return np.asarray(gray, dtype=np.uint8)


def _discover_parquet_shards(
    root_dir: str | Path,
    subdirs: tuple[str, ...] = ("data",),
    split_prefix: str | None = None,
) -> list[Path]:
    """Find sorted `.parquet` shards under `root_dir` or known subdirectories."""
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"Parquet dataset path not found: {root}")
    if root.is_file():
        if root.suffix.lower() != ".parquet":
            raise FileNotFoundError(f"Expected a .parquet file, got: {root}")
        return [root]

    search_dirs: list[Path] = []
    for sub in subdirs:
        candidate = root / sub
        if candidate.is_dir():
            search_dirs.append(candidate)
    search_dirs.append(root)

    for directory in search_dirs:
        if split_prefix:
            matched = sorted(directory.glob(f"{split_prefix}*.parquet"))
            if matched:
                return matched
        shards = sorted(directory.glob("*.parquet"))
        if shards:
            return shards

    raise FileNotFoundError(f"No .parquet shards found under: {root}")


def load_glyph_atlas_parquet(
    root_dir: str | Path,
    target_chars: set[str] | None = None,
    max_per_char: int | None = None,
    size: int = 32,
    max_shards: int | None = None,
    pack_name: str = "glyph-atlas-kanji",
) -> tuple[np.ndarray, list[str], list[str], VocabPack]:
    """Load Glyph Atlas Kanji crops from Parquet shards into uint8 `(N, size, size)` arrays.

    Extracts `(images_u8, chars, source_docs, vocab_pack)` where `source_docs` comes from
    `book_id` (falling back to `page_id` / `id` / image path) for leak-free book-level splits.
    """
    shards = _discover_parquet_shards(root_dir, subdirs=("data",))
    if max_shards is not None:
        shards = shards[:max_shards]

    images: list[np.ndarray] = []
    chars: list[str] = []
    source_docs: list[str] = []
    char_counts: dict[str, int] = {}
    pairs: set[tuple[str, str]] = set()
    target_set = set(target_chars) if target_chars is not None else None

    for shard in shards:
        pf = pq.ParquetFile(shard)
        available = set(pf.schema_arrow.names)
        doc_col = next(
            (c for c in ("book_id", "source_doc", "page_id", "id") if c in available),
            None,
        )
        cols = ["image", "char"]
        if doc_col is not None:
            cols.append(doc_col)

        done_all_targets = False
        for batch in pf.iter_batches(batch_size=1024, columns=cols):
            data = batch.to_pydict()
            raw_imgs = data["image"]
            raw_chars = data["char"]
            raw_docs = data[doc_col] if doc_col is not None else [None] * len(raw_chars)

            for raw_img, raw_ch, raw_doc in zip(raw_imgs, raw_chars, raw_docs):
                if not raw_ch:
                    continue
                ch = str(raw_ch).strip()
                if not ch:
                    continue
                if target_set is not None and ch not in target_set:
                    continue
                if max_per_char is not None and char_counts.get(ch, 0) >= max_per_char:
                    continue

                images.append(_decode_parquet_image_u8(raw_img, size=size))
                chars.append(ch)
                if raw_doc is not None and str(raw_doc).strip():
                    doc_id = str(raw_doc).strip()
                elif isinstance(raw_img, dict) and raw_img.get("path"):
                    doc_id = _extract_source_doc(str(raw_img["path"]))
                else:
                    doc_id = shard.stem
                source_docs.append(doc_id)
                char_counts[ch] = char_counts.get(ch, 0) + 1
                pairs.add((ch, "glyph_atlas"))

                if (
                    target_set is not None
                    and max_per_char is not None
                    and len(char_counts) == len(target_set)
                    and all(v >= max_per_char for v in char_counts.values())
                ):
                    done_all_targets = True
                    break
            if done_all_targets:
                break
        if done_all_targets:
            break

    if images:
        images_u8 = np.stack(images, axis=0)
    else:
        images_u8 = np.empty((0, size, size), dtype=np.uint8)
    vocab_pack = _build_vocab_pack_from_pairs(pairs, pack_name=pack_name)
    return images_u8, chars, source_docs, vocab_pack


def load_kmnist_parquet(
    root_dir: str | Path,
    split: str = "train",
    max_samples: int | None = None,
    size: int = 32,
    pack_name: str = "kmnist",
) -> tuple[np.ndarray, list[str], VocabPack]:
    """Load Kuzushiji-MNIST (KMNIST) Parquet shards and map labels `0..9` to hiragana."""
    shards = _discover_parquet_shards(
        root_dir,
        subdirs=("kmnist", "data"),
        split_prefix=f"{split}-",
    )

    images: list[np.ndarray] = []
    chars: list[str] = []
    pairs: set[tuple[str, str]] = set()

    for shard in shards:
        pf = pq.ParquetFile(shard)
        for batch in pf.iter_batches(batch_size=1024, columns=["image", "label"]):
            data = batch.to_pydict()
            for raw_img, raw_label in zip(data["image"], data["label"]):
                if raw_label is None:
                    continue
                label_idx = int(raw_label)
                if not (0 <= label_idx < len(KMNIST_CHARS)):
                    continue
                ch = KMNIST_CHARS[label_idx]
                images.append(_decode_parquet_image_u8(raw_img, size=size))
                chars.append(ch)
                pairs.add((ch, "kuzushiji"))
                if max_samples is not None and len(images) >= max_samples:
                    break
            if max_samples is not None and len(images) >= max_samples:
                break
        if max_samples is not None and len(images) >= max_samples:
            break

    if images:
        images_u8 = np.stack(images, axis=0)
    else:
        images_u8 = np.empty((0, size, size), dtype=np.uint8)
    vocab_pack = _build_vocab_pack_from_pairs(pairs, pack_name=pack_name)
    return images_u8, chars, vocab_pack


def load_kuzushiji_kanji_dir(
    root_dir: str | Path,
    pack_name: str = "kuzushiji-kanji",
) -> tuple[list[HistoricalSample], VocabPack]:
    """Load CODH Kuzushiji-Kanji glyphs from a `U+XXXX/<book_or_img>.png` tree.

    Extracts `char` from the directory's Unicode codepoint, sets `script_id="kuzushiji"`,
    and derives `source_doc` from the filename prefix so `split_by_source_doc` prevents
    book-level leakage across splits.
    """
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"Kuzushiji-Kanji directory not found: {root}")

    samples: list[HistoricalSample] = []
    for subdir in sorted(root.iterdir(), key=lambda p: p.name):
        if not subdir.is_dir():
            continue
        match = _CODEPOINT_DIR_RE.match(subdir.name)
        if not match:
            continue
        char = chr(int(match.group(1), 16))

        for img_path in sorted(subdir.iterdir(), key=lambda p: p.name):
            if not img_path.is_file() or img_path.suffix.lower() not in _IMAGE_EXTENSIONS:
                continue
            samples.append(
                HistoricalSample(
                    path=str(img_path),
                    char=char,
                    script_id="kuzushiji",
                    source_doc=_extract_source_doc(img_path.name),
                )
            )

    return samples, _build_vocab_pack(samples, pack_name=pack_name)


def load_jiezi_records(
    records: Iterable[dict[str, Any]],
    images_dir: str | Path,
    pack_name: str = "jiezi",
) -> tuple[list[HistoricalSample], VocabPack]:
    """Load Ran0/JieZi headword-recognition records, deduplicating repeated VQA entries.

    Multiple VQA questions may reference the same image file; only the first valid
    record for each unique resolved image path is kept.
    """
    base_dir = Path(images_dir)
    samples: list[HistoricalSample] = []
    seen_paths: set[str] = set()

    for rec in records:
        raw_path = (
            rec.get("image_path")
            or rec.get("image")
            or rec.get("img_path")
            or rec.get("path")
            or rec.get("file_name")
        )
        raw_char = (
            rec.get("char")
            or rec.get("headword")
            or rec.get("character")
            or rec.get("label")
            or rec.get("answer")
        )
        if not raw_path or not raw_char:
            continue

        char = str(raw_char).strip()
        if not char:
            continue

        rel_or_abs = Path(str(raw_path))
        full_path = rel_or_abs if rel_or_abs.is_absolute() else base_dir / rel_or_abs
        dedup_key = str(full_path.resolve())
        if dedup_key in seen_paths:
            continue
        seen_paths.add(dedup_key)

        raw_script = (
            rec.get("script_id")
            or rec.get("script")
            or rec.get("script_type")
            or rec.get("style")
            or rec.get("font")
        )
        script_id = _normalize_jiezi_script(raw_script)

        raw_doc = (
            rec.get("source_doc")
            or rec.get("source")
            or rec.get("book")
            or rec.get("doc_id")
        )
        source_doc = str(raw_doc).strip() if raw_doc else _extract_source_doc(full_path.name)

        samples.append(
            HistoricalSample(
                path=str(full_path),
                char=char,
                script_id=script_id,
                source_doc=source_doc,
            )
        )

    return samples, _build_vocab_pack(samples, pack_name=pack_name)


def download_codh_kuzushiji_manifest() -> dict[str, dict[str, Any]]:
    """Return official CODH Kuzushiji download URLs and license metadata."""
    return {
        "kuzushiji-kanji": {
            "license": DATASET_LICENSES["kuzushiji-kanji"],
            "files": {
                "kkanji.tar": "http://codh.rois.ac.jp/kmnist/dataset/kkanji/kkanji.tar",
            },
        },
        "kuzushiji-49": {
            "license": DATASET_LICENSES["kuzushiji-49"],
            "files": {
                "k49-train-imgs.npz": "http://codh.rois.ac.jp/kmnist/dataset/k49/k49-train-imgs.npz",
                "k49-train-labels.npz": "http://codh.rois.ac.jp/kmnist/dataset/k49/k49-train-labels.npz",
                "k49-test-imgs.npz": "http://codh.rois.ac.jp/kmnist/dataset/k49/k49-test-imgs.npz",
                "k49-test-labels.npz": "http://codh.rois.ac.jp/kmnist/dataset/k49/k49-test-labels.npz",
                "k49_classmap.csv": "http://codh.rois.ac.jp/kmnist/dataset/k49/k49_classmap.csv",
            },
        },
    }


def download_file(
    url: str,
    dest: str | Path,
    *,
    overwrite: bool = False,
    timeout: float = 60.0,
) -> Path:
    """Download a remote file to `dest` using an atomic `.part` temporary file."""
    dest_path = Path(dest)
    if dest_path.exists() and not overwrite:
        return dest_path

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response, tmp_path.open("wb") as out:
            shutil.copyfileobj(response, out)
        tmp_path.replace(dest_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    return dest_path
