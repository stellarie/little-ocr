from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
import re
import shutil
from typing import Any
import urllib.request

from little_ocr.v2.historical import HistoricalSample
from little_ocr.v2.taxonomy import PrototypeEntry, VocabPack

_IMAGE_EXTENSIONS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"})
_CODEPOINT_DIR_RE = re.compile(r"^[Uu]\+([0-9A-Fa-f]{4,6})$")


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


def _build_vocab_pack(samples: list[HistoricalSample], pack_name: str) -> VocabPack:
    """Build a deterministic VocabPack from historical samples."""
    unique_pairs = sorted({(s.char, s.script_id) for s in samples})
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
