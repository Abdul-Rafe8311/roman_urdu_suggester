"""SymSpell-style edit-distance candidate generator and frequency-ranked baseline corrector.

A deletion index is built over the vocabulary; for a query we generate its deletes (up to
`max_ed`) and look them up, then verify with true Damerau-Levenshtein (optimal string alignment)
distance. Candidates are ranked by (distance, -frequency).
"""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations


def osa_distance(a: str, b: str, cap: int = 3) -> int:
    """Optimal-string-alignment distance (insert/delete/substitute/adjacent transposition), early exit above `cap`."""
    if abs(len(a) - len(b)) > cap:
        return cap + 1
    la, lb = len(a), len(b)
    d = [[0] * (lb + 1) for _ in range(la + 1)]
    for i in range(la + 1):
        d[i][0] = i
    for j in range(lb + 1):
        d[0][j] = j
    for i in range(1, la + 1):
        for j in range(1, lb + 1):
            c = 0 if a[i - 1] == b[j - 1] else 1
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + c)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                d[i][j] = min(d[i][j], d[i - 2][j - 2] + 1)
    return d[la][lb]


def _deletes(word: str, max_ed: int) -> set[str]:
    out = {word}
    frontier = {word}
    for _ in range(max_ed):
        nxt = set()
        for w in frontier:
            for i in range(len(w)):
                nxt.add(w[:i] + w[i + 1:])
        out |= nxt
        frontier = nxt
    return out


class SymSpell:
    def __init__(self, vocab: list[tuple[str, int]], max_ed: int = 2, max_word_len: int = 20):
        self.max_ed = max_ed
        self.freq = dict(vocab)
        self.words = [w for w, _ in vocab]
        self.index: dict[str, list[str]] = defaultdict(list)
        for w, _ in vocab:
            if len(w) <= max_word_len:
                for d in _deletes(w, max_ed):
                    self.index[d].append(w)

    def candidates(self, word: str, max_ed: int | None = None) -> list[tuple[str, int, int]]:
        """Return (candidate, distance, frequency) sorted by distance then frequency. Excludes `word` itself."""
        max_ed = self.max_ed if max_ed is None else max_ed
        seen: dict[str, int] = {}
        for d in _deletes(word, max_ed):
            for c in self.index.get(d, ()):
                if c != word and c not in seen:
                    dist = osa_distance(word, c, max_ed)
                    if dist <= max_ed:
                        seen[c] = dist
        out = [(c, dist, self.freq[c]) for c, dist in seen.items()]
        out.sort(key=lambda x: (x[1], -x[2]))
        return out


class EditCorrector:
    """Baseline: leave in-vocabulary words (and protected words) alone; for others pick the nearest, most frequent candidate."""

    def __init__(self, vocab: list[tuple[str, int]], max_ed: int = 2, protected: set[str] | None = None,
                 min_len: int = 3):
        self.sym = SymSpell(vocab, max_ed)
        self.protected = protected or set()
        self.min_len = min_len

    def correct_word(self, word: str) -> str:
        if word in self.sym.freq or word in self.protected or len(word) < self.min_len:
            return word
        cands = self.sym.candidates(word)
        return cands[0][0] if cands else word

    def correct(self, text: str) -> str:
        return " ".join(self.correct_word(w) for w in text.split())
