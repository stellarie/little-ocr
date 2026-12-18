from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class HistoricalSample:
    """Single historical glyph crop tied to its source document/book."""

    path: str
    char: str
    script_id: str
    source_doc: str


def sqrt_frequency_weights(
    counts: dict[str, int], max_singleton_repeat: int = 3
) -> dict[str, float]:
    """Compute normalized sqrt-frequency sampling weights with capped singleton repeat."""
    positive = {k: int(v) for k, v in counts.items() if int(v) > 0}
    if not positive:
        return {}

    total_samples = sum(positive.values())
    raw_weights = {k: math.sqrt(v) for k, v in positive.items()}
    raw_sum = sum(raw_weights.values())

    if max_singleton_repeat > 0 and total_samples > 0:
        # Cap singleton weight so its sampling probability does not exceed
        # max_singleton_repeat times its natural frequency (1 / total_samples).
        singleton_cap = (max_singleton_repeat / total_samples) * raw_sum
        adjusted = {
            k: (min(w, singleton_cap) if positive[k] == 1 else w)
            for k, w in raw_weights.items()
        }
    else:
        adjusted = raw_weights

    norm = sum(adjusted.values())
    if norm <= 0.0:
        uniform = 1.0 / len(positive)
        return {k: uniform for k in positive}

    return {k: w / norm for k, w in adjusted.items()}


def split_by_source_doc(
    samples: list[HistoricalSample], val_ratio: float = 0.15, seed: int = 42
) -> tuple[list[HistoricalSample], list[HistoricalSample]]:
    """Deterministically split samples by source_doc so no book leaks across train/val."""
    if not samples:
        return [], []

    by_doc: dict[str, list[HistoricalSample]] = defaultdict(list)
    for sample in samples:
        by_doc[sample.source_doc].append(sample)

    docs = sorted(by_doc.keys())
    if len(docs) == 1 or val_ratio <= 0.0:
        return list(samples), []

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(docs))
    shuffled_docs = [docs[int(i)] for i in order]

    target_val = max(1, int(round(len(samples) * val_ratio)))
    val_docs: set[str] = set()
    val_count = 0

    for idx, doc in enumerate(shuffled_docs):
        # Always keep at least one document in train.
        if len(val_docs) >= len(docs) - 1:
            break
        if val_count < target_val or idx == 0:
            val_docs.add(doc)
            val_count += len(by_doc[doc])

    train_samples = [s for s in samples if s.source_doc not in val_docs]
    val_samples = [s for s in samples if s.source_doc in val_docs]
    return train_samples, val_samples


class BalancedScriptSampler:
    """Hierarchical (script_id -> char -> sample) sampler using sqrt-frequency weights."""

    def __init__(
        self,
        samples: list[HistoricalSample],
        max_singleton_repeat: int = 3,
        seed: int = 42,
        script_weights: dict[str, float] | None = None,
    ) -> None:
        if not samples:
            raise ValueError("BalancedScriptSampler requires at least one sample")

        self.rng = np.random.default_rng(seed)
        self._by_script: dict[str, dict[str, list[HistoricalSample]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for sample in samples:
            self._by_script[sample.script_id][sample.char].append(sample)

        self.scripts: list[str] = sorted(self._by_script.keys())
        if script_weights is None:
            self._script_probs = np.full(
                len(self.scripts), 1.0 / len(self.scripts), dtype=np.float64
            )
        else:
            raw = np.array(
                [max(0.0, float(script_weights.get(s, 0.0))) for s in self.scripts],
                dtype=np.float64,
            )
            total = float(raw.sum())
            if total <= 0.0:
                raise ValueError("script_weights must have positive total weight")
            self._script_probs = raw / total

        self._char_tables: dict[str, tuple[list[str], np.ndarray]] = {}
        for script_id in self.scripts:
            char_map = self._by_script[script_id]
            chars = sorted(char_map.keys())
            counts = {c: len(char_map[c]) for c in chars}
            weights = sqrt_frequency_weights(
                counts, max_singleton_repeat=max_singleton_repeat
            )
            probs = np.array([weights[c] for c in chars], dtype=np.float64)
            probs /= probs.sum()
            self._char_tables[script_id] = (chars, probs)

    def sample_one(self) -> HistoricalSample:
        script_idx = int(self.rng.choice(len(self.scripts), p=self._script_probs))
        script_id = self.scripts[script_idx]

        chars, probs = self._char_tables[script_id]
        char_idx = int(self.rng.choice(len(chars), p=probs))
        char = chars[char_idx]

        bucket = self._by_script[script_id][char]
        sample_idx = int(self.rng.integers(0, len(bucket)))
        return bucket[sample_idx]

    def sample_batch(self, batch_size: int) -> list[HistoricalSample]:
        return [self.sample_one() for _ in range(batch_size)]
