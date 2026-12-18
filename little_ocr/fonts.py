import os
import re
import subprocess

from fontTools.ttLib import TTFont
from PIL import ImageFont

LINEAGES = {
    "sourcehan": ["Noto Sans CJK JP", "Noto Serif CJK JP", "Noto Sans Mono CJK JP"],
    "ipa": [
        "IPAGothic", "IPAMincho", "IPAPGothic", "IPAPMincho",
        "IPAexGothic", "IPAexMincho",
    ],
    "mplus": [
        "VL Gothic", "VL PGothic", "Ume Gothic", "Ume P Gothic",
        "UmePlus Gothic", "UmePlus P Gothic",
    ],
    "motoya": ["MotoyaLCedar", "MotoyaLMaru"],
    "hanamin": ["HanaMinA"],
}
HELDOUT_LINEAGES = {"motoya", "hanamin"}

# TTC files hold SC, TC, KR, and HK faces beside the JP face.
_NON_JP_FACE = re.compile(r"^Noto (Sans|Serif|Sans Mono) CJK (HK|KR|SC|TC)$")


def lineage_of(aliases):
    for alias in aliases:
        for lineage, families in LINEAGES.items():
            if alias in families:
                return lineage
        if alias.startswith("Takao"):
            return "ipa"
    return None


def enumerate_fonts():
    raw = subprocess.run(
        ["fc-list", ":lang=ja", "--format", "%{file}\t%{index}\t%{family}\t%{style}\n"],
        capture_output=True, text=True, check=True,
    ).stdout
    seen = {}
    skipped = {"non_jp_face": 0, "duplicate_file": 0}
    for line in raw.splitlines():
        if not line.strip():
            continue
        path, index, family, style = line.split("\t")
        aliases = family.split(",")
        primary = aliases[0]
        if _NON_JP_FACE.match(primary):
            skipped["non_jp_face"] += 1
            continue
        lineage = lineage_of(aliases)
        if lineage is None:
            raise RuntimeError(f"font family has no lineage: {family!r} in {path}")
        real = os.path.realpath(path)
        key = (real, int(index))
        if key in seen:
            skipped["duplicate_file"] += 1
            continue
        stem = os.path.splitext(os.path.basename(real))[0]
        seen[key] = {
            "id": f"{stem}#{index}",
            "path": real,
            "index": int(index),
            "family": primary,
            "style": style.split(",")[0],
            "lineage": lineage,
            "split": "heldout" if lineage in HELDOUT_LINEAGES else "train",
        }
    fonts = sorted(seen.values(), key=lambda f: (f["lineage"], f["id"]))
    for f in fonts:
        face = TTFont(f["path"], fontNumber=f["index"], lazy=True)
        f["version"] = face["name"].getDebugName(5)
        pil_family = ImageFont.truetype(f["path"], 12, index=f["index"]).getname()[0]
        assert pil_family.startswith(f["family"]), (pil_family, f)
        face.close()
    return fonts, skipped


def check_split(fonts):
    train = {f["lineage"] for f in fonts if f["split"] == "train"}
    held = {f["lineage"] for f in fonts if f["split"] == "heldout"}
    assert not train & held, train & held
    ids_train = {f["id"] for f in fonts if f["split"] == "train"}
    ids_held = {f["id"] for f in fonts if f["split"] == "heldout"}
    assert not ids_train & ids_held
