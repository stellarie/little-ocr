from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np

from little_ocr.v2.historical import (
    BalancedScriptSampler,
    HistoricalSample,
    split_by_source_doc,
    sqrt_frequency_weights,
)
from little_ocr.v2.render import (
    AugmentConfig,
    discover_cjk_fonts,
    map_vertical_punct,
    render_glyph,
)
from little_ocr.v2.shootout import filter_cjk_fonts, split_fonts
from little_ocr.v2.taxonomy import (
    PUNCT_ALPHANUM_CHARS,
    PrototypeEntry,
    TaxonomyRegistry,
    VocabPack,
)


def test_taxonomy_multi_pack_dedup_and_aggregation(tmp_path: Path) -> None:
    pack_ja = VocabPack(
        name="modern_ja",
        entries=[
            PrototypeEntry(0, 0, "山", "modern_ja", "modern_ja"),
            PrototypeEntry(1, 1, "川", "modern_ja", "modern_ja"),
        ],
    )
    pack_kuzushiji = VocabPack(
        name="kuzushiji",
        entries=[
            PrototypeEntry(0, 0, "山", "kuzushiji", "kuzushiji"),
            PrototypeEntry(1, 1, "山", "kuzushiji", "kuzushiji"),
            PrototypeEntry(2, 2, "木", "kuzushiji", "kuzushiji"),
        ],
    )

    pack_path = tmp_path / "kuzushiji.json"
    pack_kuzushiji.save(pack_path)
    reloaded = VocabPack.load(pack_path)
    assert reloaded.name == "kuzushiji"
    assert len(reloaded.entries) == 3

    registry = TaxonomyRegistry()
    registry.load_pack(pack_ja)
    registry.load_pack_file(pack_path)

    # Shared character '山' is deduplicated across packs, while prototypes stay distinct.
    assert registry.num_characters == 3
    assert registry.num_prototypes == 5
    shan_id = registry.char_to_char_id["山"]
    assert len(registry.char_id_to_protos[shan_id]) == 3

    # Prototype scores: give one kuzushiji prototype of '山' the highest score.
    proto_scores = np.zeros(registry.num_prototypes, dtype=np.float32)
    shan_protos = registry.char_id_to_protos[shan_id]
    chuan_proto = registry.char_id_to_protos[registry.char_to_char_id["川"]][0]
    mu_proto = registry.char_id_to_protos[registry.char_to_char_id["木"]][0]

    proto_scores[shan_protos[0]] = 0.2
    proto_scores[shan_protos[1]] = 0.9
    proto_scores[shan_protos[2]] = 0.4
    proto_scores[chuan_proto] = 0.85
    proto_scores[mu_proto] = 0.5

    ranked = registry.aggregate_character_scores(proto_scores, top_k=3)
    assert [char for _, char, _ in ranked] == ["山", "川", "木"]
    assert np.isclose(ranked[0][2], 0.9)

    # With calibration penalty for multi-prototype classes, '川' (1 proto) can overtake '山' (3 protos).
    calibrated = registry.aggregate_character_scores(
        proto_scores, top_k=3, multi_proto_penalty=0.1
    )
    assert calibrated[0][1] == "川"
    assert calibrated[1][1] == "山"


def test_render_glyph_shape_dtype_and_independent_polarity_stroke() -> None:
    cfg_dark_erode = AugmentConfig(
        invert_p=0.0,
        stroke_ops=("erode",),
        max_rotation_deg=0.0,
        blur_p=0.0,
        noise_std=0.0,
        outline_p=0.0,
        lowres_p=0.0,
        jpeg_p=0.0,
        vn_profile_probs=None,
    )
    cfg_light_erode = AugmentConfig(
        invert_p=1.0,
        stroke_ops=("erode",),
        max_rotation_deg=0.0,
        blur_p=0.0,
        noise_std=0.0,
        outline_p=0.0,
        lowres_p=0.0,
        jpeg_p=0.0,
        vn_profile_probs=None,
    )
    cfg_dark_dilate = AugmentConfig(
        invert_p=0.0,
        stroke_ops=("dilate",),
        max_rotation_deg=0.0,
        blur_p=0.0,
        noise_std=0.0,
        outline_p=0.0,
        lowres_p=0.0,
        jpeg_p=0.0,
        vn_profile_probs=None,
    )

    img_dark_erode = render_glyph(
        "A", font_path=None, size=32, cfg=cfg_dark_erode, rng=np.random.default_rng(7)
    )
    img_light_erode = render_glyph(
        "A", font_path=None, size=32, cfg=cfg_light_erode, rng=np.random.default_rng(7)
    )
    img_dark_dilate = render_glyph(
        "A", font_path=None, size=32, cfg=cfg_dark_dilate, rng=np.random.default_rng(7)
    )

    assert img_dark_erode.shape == (32, 32)
    assert img_dark_erode.dtype == np.uint8
    assert img_light_erode.shape == (32, 32)
    assert img_light_erode.dtype == np.uint8

    # Polarity inversion is exact complement when noise=0, proving stroke op is decoupled.
    assert np.array_equal(img_light_erode, 255 - img_dark_erode)
    # Dilation produces more ink than erosion on the same polarity.
    assert int(img_dark_dilate.sum()) >= int(img_dark_erode.sum())

    # Vertical punctuation mapping helper.
    assert map_vertical_punct("ー") == "丨"
    assert map_vertical_punct("「") == "﹁"
    assert map_vertical_punct("山") == "山"

    # Font discovery returns a list of strings without raising.
    fonts = discover_cjk_fonts()
    assert isinstance(fonts, list)


def test_split_by_source_doc_zero_leakage() -> None:
    samples = [
        HistoricalSample(
            path=f"doc{d}/p{i}.png",
            char=chr(0x5C71 + (i % 5)),
            script_id="kuzushiji",
            source_doc=f"book_{d:02d}",
        )
        for d in range(10)
        for i in range(6)
    ]

    train1, val1 = split_by_source_doc(samples, val_ratio=0.2, seed=123)
    train2, val2 = split_by_source_doc(samples, val_ratio=0.2, seed=123)

    assert train1 == train2
    assert val1 == val2
    assert len(train1) + len(val1) == len(samples)
    assert len(train1) > 0 and len(val1) > 0

    train_docs = {s.source_doc for s in train1}
    val_docs = {s.source_doc for s in val1}
    assert train_docs.isdisjoint(val_docs)


def test_sqrt_frequency_weights_and_balanced_sampler_deterministic() -> None:
    counts = {"common": 100, "medium": 25, "singleton": 1}
    weights = sqrt_frequency_weights(counts, max_singleton_repeat=3)

    assert np.isclose(sum(weights.values()), 1.0)
    assert weights["common"] > weights["medium"] > weights["singleton"]
    # Singleton weight is capped relative to its natural frequency (1 / 126).
    assert weights["singleton"] <= (3.0 / 126.0) * 1.1

    samples: list[HistoricalSample] = []
    for i in range(20):
        samples.append(HistoricalSample(f"k_a_{i}.png", "山", "kuzushiji", "b1"))
    samples.append(HistoricalSample("k_rare_0.png", "鬱", "kuzushiji", "b1"))
    for i in range(5):
        samples.append(HistoricalSample(f"s_a_{i}.png", "山", "seal", "b2"))
    samples.append(HistoricalSample("s_rare_0.png", "龍", "seal", "b2"))

    sampler_a = BalancedScriptSampler(samples, max_singleton_repeat=3, seed=99)
    sampler_b = BalancedScriptSampler(samples, max_singleton_repeat=3, seed=99)

    batch_a = sampler_a.sample_batch(200)
    batch_b = sampler_b.sample_batch(200)
    assert batch_a == batch_b

    script_counts = Counter(s.script_id for s in batch_a)
    assert script_counts["kuzushiji"] > 50
    assert script_counts["seal"] > 50


def _pick_cjk_font() -> str:
    fonts = discover_cjk_fonts()
    preferred = ("yugothr.ttc", "yugothm.ttc", "msyh.ttc", "meiryo.ttc", "msgothic.ttc")
    for name in preferred:
        for path in fonts:
            if Path(path).name.lower() == name:
                return path
    assert fonts, "Expected at least one system font for CJK em-framing test"
    return fonts[0]


def test_em_relative_framing_preserves_kana_and_punct_scale_and_position() -> None:
    font_path = _pick_cjk_font()
    cfg = AugmentConfig(
        em_framing=True,
        jitter_px=0.0,
        vn_profile_probs={"clean_wob": 1.0},
    )

    img_tsu = render_glyph("つ", font_path=font_path, size=32, cfg=cfg, rng=np.random.default_rng(1))
    img_small_tsu = render_glyph("っ", font_path=font_path, size=32, cfg=cfg, rng=np.random.default_rng(1))
    img_kuchi = render_glyph("口", font_path=font_path, size=32, cfg=cfg, rng=np.random.default_rng(1))
    img_period = render_glyph("。", font_path=font_path, size=32, cfg=cfg, rng=np.random.default_rng(1))

    ink_tsu = int((img_tsu > 32).sum())
    ink_small_tsu = int((img_small_tsu > 32).sum())
    ink_kuchi = int((img_kuchi > 32).sum())
    ink_period = int((img_period > 32).sum())

    assert ink_small_tsu > 0
    assert ink_small_tsu < ink_tsu
    assert ink_period > 0
    assert ink_period < ink_kuchi

    # Period '。' sits in the lower-left quadrant of the 32x32 cell.
    ys, xs = np.nonzero(img_period > 32)
    assert float(ys.mean()) > 16.0
    assert float(xs.mean()) < 16.0


def test_vn_composite_profile_bright_foreground_on_dark_background() -> None:
    font_path = _pick_cjk_font()
    cfg = AugmentConfig(
        em_framing=True,
        jitter_px=1.0,
        lowres_p=0.0,
        jpeg_p=0.0,
        vn_profile_probs={"vn_composite": 1.0},
    )
    img = render_glyph("山", font_path=font_path, size=32, cfg=cfg, rng=np.random.default_rng(42))

    assert img.shape == (32, 32)
    assert img.dtype == np.uint8
    assert float(img.mean()) < 140.0
    assert int(img.max()) - int(img.min()) > 100


def test_discover_cjk_fonts_custom_and_repo_data_fonts(tmp_path: Path) -> None:
    custom_dir = tmp_path / "my_fonts"
    custom_dir.mkdir()
    fake_ttf = custom_dir / "SampleCJK.ttf"
    fake_ttf.write_bytes(b"")
    ignored = custom_dir / "readme.txt"
    ignored.write_text("not a font", encoding="utf-8")

    custom_found = discover_cjk_fonts(font_dirs=[custom_dir])
    assert custom_found == [str(fake_ttf)]

    repo_fonts_dir = Path(__file__).resolve().parents[1] / "data" / "fonts"
    if repo_fonts_dir.is_dir():
        repo_files = {
            str(p)
            for p in repo_fonts_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in (".ttf", ".otf", ".ttc")
        }
        if repo_files:
            default_found = set(discover_cjk_fonts())
            assert repo_files.issubset(default_found)


def test_lowres_and_jpeg_augmentations_deterministic_and_clean_profiles_untouched() -> None:
    font_path = _pick_cjk_font()
    base_kwargs = dict(
        invert_p=0.0,
        stroke_ops=("none",),
        max_rotation_deg=0.0,
        blur_p=0.0,
        noise_std=0.0,
        outline_p=0.0,
        jitter_px=0.0,
        vn_profile_probs={"mild_wob": 1.0},
    )
    cfg_none = AugmentConfig(lowres_p=0.0, jpeg_p=0.0, **base_kwargs)
    cfg_lowres = AugmentConfig(
        lowres_p=1.0, lowres_min_px=14, lowres_max_px=18, jpeg_p=0.0, **base_kwargs
    )
    cfg_jpeg = AugmentConfig(
        lowres_p=0.0, jpeg_p=1.0, jpeg_quality_range=(45, 55), **base_kwargs
    )

    img_none = render_glyph("電", font_path=font_path, size=32, cfg=cfg_none, rng=np.random.default_rng(11))
    img_lowres_1 = render_glyph("電", font_path=font_path, size=32, cfg=cfg_lowres, rng=np.random.default_rng(11))
    img_lowres_2 = render_glyph("電", font_path=font_path, size=32, cfg=cfg_lowres, rng=np.random.default_rng(11))
    img_jpeg_1 = render_glyph("電", font_path=font_path, size=32, cfg=cfg_jpeg, rng=np.random.default_rng(11))
    img_jpeg_2 = render_glyph("電", font_path=font_path, size=32, cfg=cfg_jpeg, rng=np.random.default_rng(11))

    assert img_lowres_1.shape == (32, 32) and img_lowres_1.dtype == np.uint8
    assert img_jpeg_1.shape == (32, 32) and img_jpeg_1.dtype == np.uint8
    assert np.array_equal(img_lowres_1, img_lowres_2)
    assert np.array_equal(img_jpeg_1, img_jpeg_2)
    assert not np.array_equal(img_none, img_lowres_1)
    assert not np.array_equal(img_none, img_jpeg_1)

    # Clean profiles must remain untouched even when lowres_p=1.0 and jpeg_p=1.0.
    cfg_clean_off = AugmentConfig(
        jitter_px=0.0, lowres_p=0.0, jpeg_p=0.0, vn_profile_probs={"clean_bow": 1.0}
    )
    cfg_clean_on = AugmentConfig(
        jitter_px=0.0, lowres_p=1.0, jpeg_p=1.0, vn_profile_probs={"clean_bow": 1.0}
    )
    clean_off = render_glyph("電", font_path=font_path, size=32, cfg=cfg_clean_off, rng=np.random.default_rng(11))
    clean_on = render_glyph("電", font_path=font_path, size=32, cfg=cfg_clean_on, rng=np.random.default_rng(11))
    assert np.array_equal(clean_off, clean_on)


def test_mincho_serif_fonts_present_in_train_and_val_splits() -> None:
    mincho_tokens = ("mincho", "serif", "kaisei", "simsun", "yumin", "mingliu", "batang")
    cjk_fonts = filter_cjk_fonts(discover_cjk_fonts())
    train_fonts, val_fonts = split_fonts(cjk_fonts)

    train_mincho = [
        Path(f).name for f in train_fonts if any(tok in Path(f).name.lower() for tok in mincho_tokens)
    ]
    val_mincho = [
        Path(f).name for f in val_fonts if any(tok in Path(f).name.lower() for tok in mincho_tokens)
    ]
    assert len(train_mincho) >= 3, f"Expected >=3 Mincho/serif fonts in train_fonts, got {train_mincho}"
    assert len(val_mincho) >= 1, f"Expected >=1 Mincho/serif font in val_fonts, got {val_mincho}"


def test_augment_config_defaults_and_clean_punct_taxonomy() -> None:
    cfg = AugmentConfig()
    assert cfg.lowres_p == 0.25
    assert cfg.outline_p == 0.20
    assert cfg.jpeg_p == 0.20

    assert "\uFF0C" in PUNCT_ALPHANUM_CHARS
    for forbidden in ("゛", "゜", "´", "`"):
        assert forbidden not in PUNCT_ALPHANUM_CHARS


def test_filter_cjk_fonts_excludes_wild_grass_script_cursive_fonts() -> None:
    cjk_fonts = filter_cjk_fonts(discover_cjk_fonts())
    names_lower = [Path(f).name.lower() for f in cjk_fonts]
    for banned in ("zhimangxing", "longcang", "liujianmaocao", "mashanzheng"):
        assert not any(banned in n for n in names_lower), f"Banned cursive font leaked: {banned}"
    assert len(cjk_fonts) >= 4


def test_filled_outline_and_vn_composite_with_real_bg_and_fallback(tmp_path: Path) -> None:
    from PIL import Image
    from little_ocr.v2.render import _composite_vn

    font_path = _pick_cjk_font()
    cfg_outline = AugmentConfig(
        invert_p=0.0,
        stroke_ops=("none",),
        max_rotation_deg=0.0,
        blur_p=0.0,
        noise_std=0.0,
        outline_p=1.0,
        lowres_p=0.0,
        jpeg_p=0.0,
        jitter_px=0.0,
        vn_profile_probs={"mild_wob": 1.0},
    )
    img_outline = render_glyph(
        "漢", font_path=font_path, size=32, cfg=cfg_outline, rng=np.random.default_rng(7)
    )
    assert img_outline.shape == (32, 32)
    assert img_outline.dtype == np.uint8
    # Filled bright glyph (>200) + dark outer stroke halo (<50) over mid-tone bg
    assert int(img_outline.max()) > 200
    assert int(img_outline.min()) < 50

    # Test _composite_vn with a real background JPG directory and with an empty fallback dir
    bg_dir = tmp_path / "bgs"
    bg_dir.mkdir()
    bg_arr = np.full((256, 256, 3), 180, dtype=np.uint8)
    bg_arr[:, 128:, :] = 90
    Image.fromarray(bg_arr, mode="RGB").save(bg_dir / "scene_0.jpg", format="JPEG")

    mask = Image.new("L", (128, 128), color=0)
    mask.paste(255, (32, 32, 96, 96))

    comp_bg = _composite_vn(mask, size=32, scale=4, rng=np.random.default_rng(13), bg_dir=bg_dir)
    comp_fb = _composite_vn(
        mask, size=32, scale=4, rng=np.random.default_rng(13), bg_dir=tmp_path / "missing"
    )
    assert comp_bg.shape == (32, 32) and comp_bg.dtype == np.uint8
    assert comp_fb.shape == (32, 32) and comp_fb.dtype == np.uint8
    assert int(comp_bg.max()) > 150
    assert int(comp_fb.max()) > 150
