from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq

from little_ocr.v2.datasets import (
    DATASET_LICENSES,
    KMNIST_CHARS,
    download_codh_kuzushiji_manifest,
    get_dataset_license,
    load_glyph_atlas_parquet,
    load_jiezi_records,
    load_kmnist_parquet,
    load_kuzushiji_kanji_dir,
)
from little_ocr.v2.historical import split_by_source_doc


def test_dataset_licenses_record_exact_terms() -> None:
    kkanji = get_dataset_license("kuzushiji-kanji")
    k49 = get_dataset_license("kuzushiji-49")
    jiezi = get_dataset_license("jiezi")

    assert kkanji.license_name == "CC BY-SA 4.0"
    assert kkanji.commercial_redistribution_allowed is True

    assert k49.license_name == "CC BY-SA 4.0"
    assert k49.commercial_redistribution_allowed is True

    assert jiezi.license_name == "CC BY-NC-ND 4.0"
    assert jiezi.commercial_redistribution_allowed is False
    assert DATASET_LICENSES["jiezi"] == jiezi


def test_load_kuzushiji_kanji_dir_parses_layout_and_prevents_book_leakage(tmp_path: Path) -> None:
    (tmp_path / "U+4E00").mkdir()
    (tmp_path / "U+6C34").mkdir()
    (tmp_path / "README.txt").write_text("ignore me", encoding="utf-8")

    (tmp_path / "U+4E00" / "docA_001.png").write_bytes(b"png")
    (tmp_path / "U+4E00" / "docB_002.png").write_bytes(b"png")
    (tmp_path / "U+6C34" / "docA_003.png").write_bytes(b"png")

    samples, pack = load_kuzushiji_kanji_dir(tmp_path)

    assert len(samples) == 3
    by_name = {Path(s.path).name: s for s in samples}

    assert by_name["docA_001.png"].char == "\u4e00"
    assert by_name["docA_001.png"].script_id == "kuzushiji"
    assert by_name["docA_001.png"].source_doc == "docA"

    assert by_name["docB_002.png"].char == "\u4e00"
    assert by_name["docB_002.png"].script_id == "kuzushiji"
    assert by_name["docB_002.png"].source_doc == "docB"

    assert by_name["docA_003.png"].char == "\u6c34"
    assert by_name["docA_003.png"].script_id == "kuzushiji"
    assert by_name["docA_003.png"].source_doc == "docA"

    assert pack.name == "kuzushiji-kanji"
    assert [(e.char, e.script_id) for e in pack.entries] == [
        ("\u4e00", "kuzushiji"),
        ("\u6c34", "kuzushiji"),
    ]

    train, val = split_by_source_doc(samples, val_ratio=0.5, seed=7)
    train_docs = {s.source_doc for s in train}
    val_docs = {s.source_doc for s in val}
    assert train_docs.isdisjoint(val_docs)


def test_load_jiezi_records_deduplicates_vqa_images_and_maps_scripts(tmp_path: Path) -> None:
    (tmp_path / "oracle_001.png").write_bytes(b"png")
    (tmp_path / "bronze_002.png").write_bytes(b"png")
    (tmp_path / "seal_003.png").write_bytes(b"png")

    records = [
        {
            "image": "oracle_001.png",
            "headword": "日",
            "script": "oracle",
            "question": "What character is this?",
        },
        {
            "image": "./oracle_001.png",
            "headword": "日",
            "script": "oracle",
            "question": "Identify the headword in this oracle bone inscription.",
        },
        {
            "image_path": "bronze_002.png",
            "char": "月",
            "script_type": "金文",
            "source_doc": "bronze_book_1",
        },
        {
            "image": "seal_003.png",
            "character": "水",
            "script": "small_seal",
        },
    ]

    samples, pack = load_jiezi_records(records, tmp_path)

    assert len(samples) == 3
    assert [(s.char, s.script_id, s.source_doc) for s in samples] == [
        ("日", "oracle", "oracle"),
        ("月", "bronze", "bronze_book_1"),
        ("水", "seal", "seal"),
    ]

    assert pack.name == "jiezi"
    assert {(e.char, e.script_id) for e in pack.entries} == {
        ("日", "oracle"),
        ("月", "bronze"),
        ("水", "seal"),
    }

    jiezi_license = get_dataset_license("jiezi")
    assert jiezi_license.license_name == "CC BY-NC-ND 4.0"
    assert jiezi_license.commercial_redistribution_allowed is False


def test_download_codh_kuzushiji_manifest_contains_expected_urls() -> None:
    manifest = download_codh_kuzushiji_manifest()
    assert manifest["kuzushiji-kanji"]["files"]["kkanji.tar"] == (
        "http://codh.rois.ac.jp/kmnist/dataset/kkanji/kkanji.tar"
    )
    assert manifest["kuzushiji-49"]["files"]["k49-train-imgs.npz"] == (
        "http://codh.rois.ac.jp/kmnist/dataset/k49/k49-train-imgs.npz"
    )
    assert manifest["kuzushiji-kanji"]["license"].license_name == "CC BY-SA 4.0"


def _png_bytes(val: int, size: tuple[int, int] = (16, 16)) -> bytes:
    buf = io.BytesIO()
    arr = np.full(size, val, dtype=np.uint8)
    Image.fromarray(arr, mode="L").save(buf, format="PNG")
    return buf.getvalue()


def test_parquet_dataset_licenses_registered() -> None:
    ga = get_dataset_license("glyph-atlas-kanji")
    km = get_dataset_license("kmnist")
    assert ga.license_name == "CC BY-SA 4.0"
    assert ga.commercial_redistribution_allowed is True
    assert km.license_name == "CC BY-SA 4.0"
    assert km.commercial_redistribution_allowed is True


def test_load_glyph_atlas_parquet_filters_and_caps(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()

    img_struct = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    table = pa.table(
        {
            "image": pa.array(
                [
                    {"bytes": _png_bytes(10), "path": "images/a1.png"},
                    {"bytes": _png_bytes(20), "path": "images/a2.png"},
                    {"bytes": _png_bytes(30), "path": "images/a3.png"},
                    {"bytes": _png_bytes(40), "path": "images/b1.png"},
                    {"bytes": _png_bytes(50), "path": "images/c1.png"},
                ],
                type=img_struct,
            ),
            "char": pa.array(["家", "家", "家", "水", "火"], type=pa.string()),
            "book_id": pa.array(["book1", "book2", "book3", "book1", "book2"], type=pa.string()),
        }
    )
    pq.write_table(table, data_dir / "train-00000-of-00001.parquet")

    imgs, chars, docs, pack = load_glyph_atlas_parquet(
        tmp_path,
        target_chars={"家", "水"},
        max_per_char=2,
        size=24,
    )
    assert imgs.shape == (3, 24, 24)
    assert imgs.dtype == np.uint8
    assert chars == ["家", "家", "水"]
    assert docs == ["book1", "book2", "book1"]
    assert pack.name == "glyph-atlas-kanji"
    assert [e.char for e in pack.entries] == ["家", "水"]


def test_load_kmnist_parquet_maps_hiragana_labels(tmp_path: Path) -> None:
    sub = tmp_path / "kmnist"
    sub.mkdir()

    img_struct = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    table = pa.table(
        {
            "image": pa.array(
                [{"bytes": _png_bytes(i * 20), "path": None} for i in range(4)],
                type=img_struct,
            ),
            "label": pa.array([0, 3, 8, 9], type=pa.int64()),
        }
    )
    pq.write_table(table, sub / "train-00000-of-00001.parquet")

    imgs, chars, pack = load_kmnist_parquet(tmp_path, split="train", max_samples=3, size=28)
    assert imgs.shape == (3, 28, 28)
    assert imgs.dtype == np.uint8
    assert chars == [KMNIST_CHARS[0], KMNIST_CHARS[3], KMNIST_CHARS[8]]
    assert pack.name == "kmnist"
    assert {(e.char, e.script_id) for e in pack.entries} == {
        ("お", "kuzushiji"),
        ("つ", "kuzushiji"),
        ("れ", "kuzushiji"),
    }
