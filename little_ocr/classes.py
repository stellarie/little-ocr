import hashlib
import json
import unicodedata

from .config import CORPUS_DIR


def _jis_rows(first, last):
    out = []
    for row in range(first, last + 1):
        for cell in range(1, 95):
            try:
                out.append(bytes((0xA0 + row, 0xA0 + cell)).decode("euc_jp"))
            except UnicodeDecodeError:
                pass
    return out


KANJI_L1 = _jis_rows(16, 47)
KANJI_L2 = _jis_rows(48, 84)
HIRAGANA = [chr(c) for c in range(0x3041, 0x3097)]
KATAKANA = [chr(c) for c in range(0x30A1, 0x30FB)] + ["ー"]
ASCII = [chr(c) for c in range(0x21, 0x7F)]
PUNCT = ["、", "。"]

# Sizes are fixed by JIS X 0208. A mismatch means the codec table is wrong.
assert len(KANJI_L1) == 2965, len(KANJI_L1)
assert len(KANJI_L2) == 3390, len(KANJI_L2)
assert all("CJK UNIFIED IDEOGRAPH" in unicodedata.name(c) for c in KANJI_L1 + KANJI_L2)

_GROUPS = [
    ("kanji1", KANJI_L1),
    ("kanji2", KANJI_L2),
    ("hiragana", HIRAGANA),
    ("katakana", KATAKANA),
    ("ascii", ASCII),
    ("punct", PUNCT),
]
CLASSES = sorted({c for _, g in _GROUPS for c in g})
INDEX = {c: i for i, c in enumerate(CLASSES)}
GROUP = {c: name for name, g in _GROUPS for c in g}
CLASSES_SHA256 = hashlib.sha256("".join(CLASSES).encode()).hexdigest()


def corpus_chars():
    crops = json.loads((CORPUS_DIR / "manifest.json").read_text("utf-8"))["crops"]
    return sorted({ch["c"] for crop in crops for ch in crop["chars"]})


def assert_corpus_covered():
    missing = [c for c in corpus_chars() if c not in INDEX]
    assert not missing, f"corpus characters missing from class list: {missing}"
    return len(corpus_chars())
