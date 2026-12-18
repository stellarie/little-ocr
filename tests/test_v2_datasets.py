from __future__ import annotations

from pathlib import Path

from little_ocr.v2.datasets import (
    DATASET_LICENSES,
    download_codh_kuzushiji_manifest,
    get_dataset_license,
    load_jiezi_records,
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
