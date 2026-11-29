"""Count-based bigram/trigram next-word model.

Counts are stored as sorted int64 key arrays (memory-light, no Python dicts of tuples).
- `predict` uses stupid backoff (Brants et al. 2007) for ranking.
- `log_prob` / perplexity use linear interpolation (a normalised distribution), since
  stupid-backoff scores are not probabilities.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

from src.utils.text import Trie, Vocab


class NGramModel:
    def __init__(self, vocab: Vocab, backoff: float = 0.4, lambdas: tuple[float, float, float] = (0.6, 0.3, 0.1)):
        self.vocab = vocab
        self.V = len(vocab)
        self.backoff = backoff
        self.lambdas = lambdas
        self.uni = np.zeros(self.V, dtype=np.float64)
        self.bi_keys = self.bi_cnt = self.tri_keys = self.tri_cnt = np.zeros(0, dtype=np.int64)
        self.bi_ctx: dict[int, int] = {}
        self.tri_ctx: dict[int, int] = {}
        self.trie = Trie(vocab.itos[3:])  # trie ids are offset by 3

    # ---------------- training ----------------
    def fit(self, sentences) -> "NGramModel":
        V = self.V
        bi_parts, tri_parts = [], []
        buf_b, buf_t = [], []

        def flush():
            if buf_b:
                bi_parts.append(np.unique(np.concatenate(buf_b), return_counts=True))
                buf_b.clear()
            if buf_t:
                tri_parts.append(np.unique(np.concatenate(buf_t), return_counts=True))
                buf_t.clear()

        for n, sent in enumerate(sentences, 1):
            ids = np.array([2, 2] + self.vocab.encode(sent.split()), dtype=np.int64)
            np.add.at(self.uni, ids[2:], 1)
            buf_b.append(ids[1:-1] * V + ids[2:])
            buf_t.append((ids[:-2] * V + ids[1:-1]) * V + ids[2:])
            if n % 200_000 == 0:
                flush()
        flush()
        self.bi_keys, self.bi_cnt = _merge(bi_parts)
        self.tri_keys, self.tri_cnt = _merge(tri_parts)
        self.bi_ctx = _ctx_totals(self.bi_keys, self.bi_cnt, V, 1)
        self.tri_ctx = _ctx_totals(self.tri_keys, self.tri_cnt, V, 2)
        self.uni_total = self.uni.sum()
        return self

    # ---------------- inference ----------------
    def _dist(self, keys, cnt, base: int) -> tuple[np.ndarray, np.ndarray]:
        lo = np.searchsorted(keys, base * self.V)
        hi = np.searchsorted(keys, (base + 1) * self.V)
        return keys[lo:hi] - base * self.V, cnt[lo:hi]

    def _ctx_ids(self, context: list[str]) -> tuple[int, int]:
        ids = self.vocab.encode(context[-2:])
        ids = [2] * (2 - len(ids)) + ids
        return ids[0], ids[1]

    def context_counts(self, context: list[str]) -> tuple[int, int]:
        """Training counts of the trigram context (last two words) and bigram context (last word)."""
        c1, c2 = self._ctx_ids(context)
        return self.tri_ctx.get(c1 * self.V + c2, 0), self.bi_ctx.get(c2, 0)

    def scores(self, context: list[str]) -> np.ndarray:
        """Stupid-backoff score for every vocabulary id (higher = more likely)."""
        c1, c2 = self._ctx_ids(context)
        s = self.backoff ** 2 * self.uni / self.uni_total
        w, c = self._dist(self.bi_keys, self.bi_cnt, c2)
        if len(w):
            s[w] = self.backoff * c / self.bi_ctx[c2]
        w, c = self._dist(self.tri_keys, self.tri_cnt, c1 * self.V + c2)
        if len(w):
            s[w] = c / self.tri_ctx[c1 * self.V + c2]
        s[:3] = 0.0
        return s

    def predict(self, context: list[str], k: int = 5, prefix: str = "") -> list[tuple[str, float]]:
        s = self.scores(context)
        if prefix:
            ids = np.array(self.trie.ids_with_prefix(prefix), dtype=np.int64) + 3
            if len(ids) == 0:
                return []
            sub = s[ids]
            top = ids[np.argsort(-sub)[:k]]
        else:
            top = np.argpartition(-s, k)[:k]
            top = top[np.argsort(-s[top])]
        return [(self.vocab.itos[i], float(s[i])) for i in top]

    def prob(self, context: list[str], target: str) -> float:
        """Interpolated probability P(target | context) (normalised)."""
        c1, c2 = self._ctx_ids(context)
        t = self.vocab.stoi.get(target, 1)
        l3, l2, l1 = self.lambdas
        p = l1 * (self.uni[t] + 1) / (self.uni_total + self.V)
        if c2 in self.bi_ctx:
            i = np.searchsorted(self.bi_keys, c2 * self.V + t)
            c = self.bi_cnt[i] if i < len(self.bi_keys) and self.bi_keys[i] == c2 * self.V + t else 0
            p += l2 * c / self.bi_ctx[c2]
        else:
            p += l2 * (self.uni[t] + 1) / (self.uni_total + self.V)
        k3 = c1 * self.V + c2
        if k3 in self.tri_ctx:
            key = k3 * self.V + t
            i = np.searchsorted(self.tri_keys, key)
            c = self.tri_cnt[i] if i < len(self.tri_keys) and self.tri_keys[i] == key else 0
            p += l3 * c / self.tri_ctx[k3]
        else:
            p += l3 * (self.uni[t] + 1) / (self.uni_total + self.V)
        return p

    # ---------------- persistence ----------------
    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.__dict__, f, protocol=4)

    @classmethod
    def load(cls, path: Path) -> "NGramModel":
        m = cls.__new__(cls)
        with open(path, "rb") as f:
            m.__dict__.update(pickle.load(f))
        return m


def _merge(parts):
    keys = np.concatenate([k for k, _ in parts])
    cnt = np.concatenate([c for _, c in parts])
    order = np.argsort(keys, kind="stable")
    keys, cnt = keys[order], cnt[order]
    uk, idx = np.unique(keys, return_index=True)
    return uk, np.add.reduceat(cnt, idx)


def _ctx_totals(keys: np.ndarray, cnt: np.ndarray, V: int, order_minus1: int) -> dict[int, int]:
    ctx = keys // V
    uc, idx = np.unique(ctx, return_index=True)
    sums = np.add.reduceat(cnt, idx)
    return dict(zip(uc.tolist(), sums.tolist()))
