"""Shared text/vocabulary helpers and a prefix trie."""
from __future__ import annotations

import bisect
from pathlib import Path

import numpy as np

PAD, UNK, BOS = "<pad>", "<unk>", "<s>"


class Vocab:
    """Word <-> id mapping. Ids 0..2 are reserved for <pad>, <unk>, <s>."""

    def __init__(self, words: list[str], counts: list[int]):
        self.itos = [PAD, UNK, BOS] + list(words)
        self.stoi = {w: i for i, w in enumerate(self.itos)}
        self.counts = np.array([0, 0, 0] + list(counts), dtype=np.int64)

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, words: list[str]) -> list[int]:
        return [self.stoi.get(w, 1) for w in words]

    @classmethod
    def from_tsv(cls, path: Path) -> "Vocab":
        from src.data.vocab import read_vocab
        rows = read_vocab(path)
        return cls([w for w, _ in rows], [n for _, n in rows])


class Trie:
    """Prefix trie mapping a prefix to the ids of all vocabulary words starting with it."""

    def __init__(self, words: list[str] | None = None):
        self.root: dict = {}
        for i, w in enumerate(words or []):
            self.insert(w, i)

    def insert(self, word: str, idx: int) -> None:
        node = self.root
        for ch in word:
            node = node.setdefault(ch, {})
            node.setdefault("$", []).append(idx)

    def ids_with_prefix(self, prefix: str) -> list[int]:
        node = self.root
        for ch in prefix:
            node = node.get(ch)
            if node is None:
                return []
        return node.get("$", []) if prefix else []


def sorted_prefix_range(sorted_words: list[str], prefix: str) -> tuple[int, int]:
    lo = bisect.bisect_left(sorted_words, prefix)
    hi = bisect.bisect_left(sorted_words, prefix + "￿")
    return lo, hi
