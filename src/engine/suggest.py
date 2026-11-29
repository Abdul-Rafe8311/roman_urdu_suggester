"""Prefix-aware next-word suggestions: neural LM probabilities (+ optional N-gram blend), trie prefix filter, style.

Probability of the next word w given the text typed so far (`context` = every previous word of the text):

    p(w) = (1 - alpha_b) * p_LM(w) + alpha_b * p_ngram(w)          (blend)
    p(w) = (1 - lam) * p(w) + lam * q(w)                            (recent-words cache, if enabled)

alpha_b is the N-gram weight for the context's bucket (`blend_bucket`: how many previous words there are and how much
N-gram evidence the last two of them have); buckets without a tuned weight use the global `alpha`.
q is the recent-words cache: a distribution over the vocabulary words already typed in the text, an occurrence t words
back weighted decay**(t-1). Both are tuned on validation (src/engine/tune_suggest.py).
"""
from __future__ import annotations

import numpy as np

from src.engine.style import StyleProfile

# trigram-context count bins for blend buckets: (lower bound, label), first match wins
TRI_BINS = ((100, "tri_hi"), (10, "tri_mid"), (1, "tri_lo"))


def blend_bucket(ngram, context: list[str]) -> str:
    """'c{previous words, capped at 3}_{evidence}', evidence = trigram-context count bin, 'bi' (only the last word was
    seen as a context) or 'uni' (no N-gram context)."""
    tri, bi = ngram.context_counts(context)
    level = next((lab for lo, lab in TRI_BINS if tri >= lo), "bi" if bi > 0 else "uni")
    return f"c{min(len(context), 3)}_{level}"


class Suggester:
    def __init__(self, lm, ngram=None, alpha: float = 0.0, groups: dict[str, str] | None = None,
                 alpha_by_bucket: dict[str, float] | None = None, cache: dict | None = None):
        """alpha = weight of the N-gram distribution in the probability mix (0 = LM only); `alpha_by_bucket` overrides it
        per `blend_bucket`. `cache` = {"weight": lam, "decay": d, "max_words": n} enables the recent-words cache."""
        self.lm, self.ngram, self.alpha = lm, ngram, alpha
        self.alpha_by_bucket = alpha_by_bucket or {}
        self.cache = cache if cache and cache.get("weight", 0) > 0 else None
        self.vocab = lm.vocab
        self.groups = groups or {}
        self.forms: dict[str, list[str]] = {}
        for v, c in self.groups.items():
            self.forms.setdefault(c, [c]).append(v)

    @property
    def uses_ngram(self) -> bool:
        return self.ngram is not None and (self.alpha > 0 or any(a > 0 for a in self.alpha_by_bucket.values()))

    def alpha_for(self, context: list[str]) -> float:
        if not self.alpha_by_bucket or self.ngram is None:
            return self.alpha
        return self.alpha_by_bucket.get(blend_bucket(self.ngram, context), self.alpha)

    def cache_dist(self, context: list[str]) -> np.ndarray | None:
        """Recent-words distribution over the vocabulary, or None when the text has no known previous word."""
        c = self.cache
        stoi = self.vocab.stoi
        q = np.zeros(len(self.vocab), dtype=np.float64)
        w = 1.0
        for word in reversed(context[-c.get("max_words", 200):]):
            i = stoi.get(word, 1)
            if i > 2:
                q[i] += w
            w *= c["decay"]
        s = q.sum()
        return q / s if s > 0 else None

    def probs(self, context: list[str]) -> np.ndarray:
        p = self.lm.log_probs(context).exp().cpu().numpy().astype(np.float64)
        if self.ngram is not None:
            a = self.alpha_for(context)
            if a > 0:
                s = self.ngram.scores(context)
                s = s / max(s.sum(), 1e-12)
                p = (1 - a) * p + a * s
        if self.cache is not None:
            q = self.cache_dist(context)
            if q is not None:
                lam = self.cache["weight"]
                p = (1 - lam) * p + lam * q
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
