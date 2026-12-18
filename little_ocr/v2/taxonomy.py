from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

KNOWN_SCRIPTS: tuple[str, ...] = (
    "modern_ja",
    "modern_zh_sc",
    "modern_zh_tc",
    "kuzushiji",
    "seal",
    "bronze",
    "oracle",
)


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
