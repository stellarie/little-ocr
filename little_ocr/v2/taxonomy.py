from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ..classes import HIRAGANA, KANJI_L1, KANJI_L2, KATAKANA

KNOWN_SCRIPTS: tuple[str, ...] = (
    "modern_ja",
    "modern_zh_sc",
    "modern_zh_tc",
    "kuzushiji",
    "seal",
    "bronze",
    "oracle",
)

MODULAR_PACK_NAMES: tuple[str, ...] = (
    "jp_core",
    "jp_extended",
    "zh_sc",
    "zh_tc",
    "pan_cjk_10k",
)

_CJK_COMMON_PUNCT: tuple[str, ...] = tuple("。、「」『』！？・…（）〜")
_JA_PUNCT: tuple[str, ...] = (*_CJK_COMMON_PUNCT, "ー")
_EXCLUDED_PUNCT_LOOKALIKES: frozenset[str] = frozenset(("゛", "゜", "´", "`"))
PUNCT_ALPHANUM_CHARS: tuple[str, ...] = tuple(
    ch
    for ch in dict.fromkeys(
        [
            *(chr(cp) for cp in range(0x21, 0x7F)),
            *(chr(cp) for cp in range(0xFF10, 0xFF1A)),
            *(chr(cp) for cp in range(0xFF21, 0xFF3B)),
            *(chr(cp) for cp in range(0xFF41, 0xFF5B)),
            *"。、「」『』【】〈〉《》（）［］｛｝！？：；，．・…—―‐－〜～＋＝／＼＠＃＄％＆＊＇＂｀々〆〇ヶヵ",
        ]
    )
    if ch not in _EXCLUDED_PUNCT_LOOKALIKES
)
_PUNCT_ALPHANUM_SET: frozenset[str] = frozenset(PUNCT_ALPHANUM_CHARS)
_KANJI_L1_SET: frozenset[str] = frozenset(KANJI_L1)
_KANJI_L2_SET: frozenset[str] = frozenset(KANJI_L2)
_HIRAGANA_SET: frozenset[str] = frozenset(HIRAGANA)
_KATAKANA_SET: frozenset[str] = frozenset(KATAKANA)
_JA_PUNCT_SET: frozenset[str] = frozenset(_JA_PUNCT)
_CJK_COMMON_PUNCT_SET: frozenset[str] = frozenset(_CJK_COMMON_PUNCT)
_JA_ALL_SET: frozenset[str] = (
    _HIRAGANA_SET | _KATAKANA_SET | _JA_PUNCT_SET | _KANJI_L1_SET | _KANJI_L2_SET
)
_JP_CORE_SET: frozenset[str] = (
    _HIRAGANA_SET | _KATAKANA_SET | _JA_PUNCT_SET | _PUNCT_ALPHANUM_SET | _KANJI_L1_SET
)
_JP_EXTENDED_SET: frozenset[str] = _JP_CORE_SET | _KANJI_L2_SET


@lru_cache(maxsize=2)
def gb2312_chars(level1_only: bool = False) -> tuple[str, ...]:
    """Decode valid GB2312 CJK Unified Ideographs (0x4E00..0x9FFF)."""
    max_b1 = 0xD7 if level1_only else 0xF7
    out: list[str] = []
    for b1 in range(0xB0, max_b1 + 1):
        for b2 in range(0xA1, 0xFF):
            try:
                ch = bytes((b1, b2)).decode("gb2312")
            except UnicodeDecodeError:
                continue
            if len(ch) == 1 and 0x4E00 <= ord(ch) <= 0x9FFF:
                out.append(ch)
    return tuple(out)


@lru_cache(maxsize=1)
def big5_level1_chars() -> tuple[str, ...]:
    """Decode valid Big5 Level 1 CJK Unified Ideographs (5,401 chars)."""
    out: list[str] = []
    for b1 in range(0xA4, 0xC7):
        for b2 in (*range(0x40, 0x7F), *range(0xA1, 0xFF)):
            if b1 == 0xC6 and b2 >= 0x7F:
                continue
            try:
                ch = bytes((b1, b2)).decode("big5")
            except UnicodeDecodeError:
                continue
            if len(ch) == 1 and 0x4E00 <= ord(ch) <= 0x9FFF:
                out.append(ch)
    return tuple(out)


def infer_script_id(ch: str) -> str:
    """Infer primary script_id for a character (Japanese first, then SC, then TC)."""
    if (
        ch in _JA_ALL_SET
        or ch in _PUNCT_ALPHANUM_SET
        or (len(ch) == 1 and 0x3040 <= ord(ch) <= 0x30FF)
    ):
        return "modern_ja"
    try:
        ch.encode("gb2312")
        return "modern_zh_sc"
    except UnicodeEncodeError:
        pass
    try:
        ch.encode("big5")
        return "modern_zh_tc"
    except UnicodeEncodeError:
        pass
    return "modern_ja"


def build_modular_pack_charsets(trained_chars: Sequence[str]) -> dict[str, tuple[str, ...]]:
    """Partition deduplicated ``trained_chars`` into modular vocabulary pack charsets."""
    ordered = tuple(dict.fromkeys(str(ch) for ch in trained_chars))
    zh_sc_set = (
        _CJK_COMMON_PUNCT_SET | _PUNCT_ALPHANUM_SET | frozenset(gb2312_chars(level1_only=False))
    )
    zh_tc_set = _CJK_COMMON_PUNCT_SET | _PUNCT_ALPHANUM_SET | frozenset(big5_level1_chars())

    return {
        "jp_core": tuple(ch for ch in ordered if ch in _JP_CORE_SET),
        "jp_extended": tuple(ch for ch in ordered if ch in _JP_EXTENDED_SET),
        "zh_sc": tuple(ch for ch in ordered if ch in zh_sc_set),
        "zh_tc": tuple(ch for ch in ordered if ch in zh_tc_set),
        "pan_cjk_10k": ordered,
    }


@dataclass(frozen=True)
class PrototypeEntry:
    """Visual prototype entry decoupled from canonical character identity."""

    prototype_id: int
    character_id: int
    char: str
    script_id: str
    pack_name: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "prototype_id": self.prototype_id,
            "character_id": self.character_id,
            "char": self.char,
            "script_id": self.script_id,
            "pack_name": self.pack_name,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], default_pack_name: str = "") -> PrototypeEntry:
        return cls(
            prototype_id=int(data["prototype_id"]),
            character_id=int(data["character_id"]),
            char=str(data["char"]),
            script_id=str(data["script_id"]),
            pack_name=str(data.get("pack_name", default_pack_name)),
        )


@dataclass
class VocabPack:
    """Serializable collection of visual prototypes for a script or domain."""

    name: str
    entries: list[PrototypeEntry] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "entries": [entry.to_dict() for entry in self.entries],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> VocabPack:
        name = str(data["name"])
        entries = [
            PrototypeEntry.from_dict(item, default_pack_name=name)
            for item in data.get("entries", [])
        ]
        return cls(name=name, entries=entries)

    def save(self, path: str | Path) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> VocabPack:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)


class TaxonomyRegistry:
    """On-demand multi-pack registry mapping visual prototypes to canonical characters."""

    def __init__(self) -> None:
        self.packs: dict[str, VocabPack] = {}
        self.prototypes: dict[int, PrototypeEntry] = {}
        self.proto_to_char_id: dict[int, int] = {}
        self.char_id_to_char: dict[int, str] = {}
        self.char_to_char_id: dict[str, int] = {}
        self.char_id_to_protos: dict[int, list[int]] = {}
        self._next_char_id: int = 0
        self._next_proto_id: int = 0

    def _allocate_char_id(self, char: str, preferred_id: int) -> int:
        if char in self.char_to_char_id:
            return self.char_to_char_id[char]
        if preferred_id >= 0 and preferred_id not in self.char_id_to_char:
            char_id = preferred_id
        else:
            while self._next_char_id in self.char_id_to_char:
                self._next_char_id += 1
            char_id = self._next_char_id
        self.char_to_char_id[char] = char_id
        self.char_id_to_char[char_id] = char
        self.char_id_to_protos.setdefault(char_id, [])
        self._next_char_id = max(self._next_char_id, char_id + 1)
        return char_id

    def _allocate_proto_id(self, preferred_id: int) -> int:
        if preferred_id >= 0 and preferred_id not in self.prototypes:
            proto_id = preferred_id
        else:
            while self._next_proto_id in self.prototypes:
                self._next_proto_id += 1
            proto_id = self._next_proto_id
        self._next_proto_id = max(self._next_proto_id, proto_id + 1)
        return proto_id

    def load_pack(self, pack: VocabPack) -> VocabPack:
        """Load a VocabPack, deduplicating shared characters across packs."""
        if pack.name in self.packs:
            return self.packs[pack.name]

        registered_entries: list[PrototypeEntry] = []
        for entry in pack.entries:
            char_id = self._allocate_char_id(entry.char, entry.character_id)
            proto_id = self._allocate_proto_id(entry.prototype_id)
            resolved = PrototypeEntry(
                prototype_id=proto_id,
                character_id=char_id,
                char=entry.char,
                script_id=entry.script_id,
                pack_name=entry.pack_name or pack.name,
            )
            self.prototypes[proto_id] = resolved
            self.proto_to_char_id[proto_id] = char_id
            self.char_id_to_protos[char_id].append(proto_id)
            registered_entries.append(resolved)

        resolved_pack = VocabPack(name=pack.name, entries=registered_entries)
        self.packs[pack.name] = resolved_pack
        return resolved_pack

    def load_pack_file(self, path: str | Path) -> VocabPack:
        return self.load_pack(VocabPack.load(path))

    @property
    def num_characters(self) -> int:
        return len(self.char_id_to_char)

    @property
    def num_prototypes(self) -> int:
        return len(self.prototypes)

    def get_character_id(self, prototype_id: int) -> int:
        return self.proto_to_char_id[prototype_id]

    def aggregate_character_scores(
        self,
        proto_scores: np.ndarray | dict[int, float],
        top_k: int = 5,
        multi_proto_penalty: float = 0.0,
    ) -> list[tuple[int, str, float]]:
        """Aggregate prototype scores into per-character scores via max-over-prototypes.

        When ``multi_proto_penalty`` is non-zero, subtracts
        ``multi_proto_penalty * log(num_prototypes)`` for multi-prototype classes
        to counteract max-over-K inflation.
        """
        if isinstance(proto_scores, dict):
            score_map = {int(pid): float(val) for pid, val in proto_scores.items()}
        else:
            arr = np.asarray(proto_scores, dtype=np.float64).ravel()
            score_map = {
                pid: float(arr[pid])
                for pid in self.prototypes
                if 0 <= pid < arr.shape[0]
            }

        best_by_char: dict[int, float] = {}
        count_by_char: dict[int, int] = {}

        for pid, score in score_map.items():
            char_id = self.proto_to_char_id.get(pid)
            if char_id is None:
                continue
            count_by_char[char_id] = count_by_char.get(char_id, 0) + 1
            prev = best_by_char.get(char_id)
            if prev is None or score > prev:
                best_by_char[char_id] = score

        ranked: list[tuple[int, str, float]] = []
        for char_id, max_score in best_by_char.items():
            n_protos = count_by_char[char_id]
            calibrated = max_score
            if multi_proto_penalty != 0.0 and n_protos > 1:
                calibrated -= multi_proto_penalty * math.log(n_protos)
            ranked.append((char_id, self.char_id_to_char[char_id], calibrated))

        ranked.sort(key=lambda item: (-item[2], item[0]))
        return ranked[:top_k]
