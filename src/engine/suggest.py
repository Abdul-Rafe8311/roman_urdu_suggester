"""Prefix-aware next-word suggestions: neural LM probabilities (+ optional N-gram blend), trie prefix filter, style."""
from __future__ import annotations

import numpy as np
import torch

from src.engine.style import StyleProfile


class Suggester:
    def __init__(self, lm, ngram=None, alpha: float = 0.0, groups: dict[str, str] | None = None):
        """alpha = weight of the N-gram distribution in the probability mix (0 = LM only)."""
        self.lm, self.ngram, self.alpha = lm, ngram, alpha
        self.vocab = lm.vocab
        self.groups = groups or {}
        self.forms: dict[str, list[str]] = {}
        for v, c in self.groups.items():
            self.forms.setdefault(c, [c]).append(v)

    def probs(self, context: list[str]) -> np.ndarray:
        p = self.lm.log_probs(context).exp().cpu().numpy().astype(np.float64)
        if self.ngram is not None and self.alpha > 0:
            s = self.ngram.scores(context)
            s = s / max(s.sum(), 1e-12)
            p = (1 - self.alpha) * p + self.alpha * s
        return p

    def suggest(self, context: list[str], prefix: str = "", k: int = 3, style: StyleProfile | None = None,
                ) -> list[tuple[str, float]]:
        p = self.probs(context)
        if prefix:
            ids = np.array(self.lm.trie.ids_with_prefix(prefix), dtype=np.int64) + 3
            if len(ids) == 0:
                return []
        else:
            ids = np.argpartition(-p, min(k * 3, len(p) - 1))[: k * 3]
        order = ids[np.argsort(-p[ids])]
        out: list[tuple[str, float]] = []
        seen = set()
        for i in order:
            w = self.vocab.itos[int(i)]
            score = float(p[i])
            if style is not None:
                pw = style.preferred(w)
                if pw != w and pw in self.vocab.stoi and (not prefix or pw.startswith(prefix)):
                    w = pw  # show the user's own spelling of the same word (probability of the original form)
            if w not in seen:
                seen.add(w)
                out.append((w, score))
            if len(out) == k:
                break
        return out
