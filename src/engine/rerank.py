"""Candidate reranking: combine char-scorer logit, word frequency and LM context score into a posterior.

Candidate 0 is always the original (identity) form, so "keep" competes with every correction on equal terms:
    score_i = w_char * char_i + w_freq * logfreq_i + w_ctx * ctx_i + style_bonus * [i is the user's preferred form]
    posterior = softmax(score)
A correction is made only when the best non-identity candidate has the top score AND its posterior >= threshold.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Weights:
    char: float = 1.0
    freq: float = 0.2
    ctx: float = 0.5
    style: float = 1.0
    tau_unknown: float = 0.8   # confidence needed to change an out-of-vocabulary word
    tau_known: float = 0.97    # confidence needed to change a rare in-vocabulary word
    rare_count: int = 50       # in-vocab words at or above this count are never touched

    def to_dict(self) -> dict:
        return dict(self.__dict__)

    @classmethod
    def from_dict(cls, d: dict) -> "Weights":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class Features:
    """Per-word candidate features. Row 0 is the identity candidate."""
    candidates: list[str]
    char: np.ndarray
    freq: np.ndarray
    ctx: np.ndarray
    preferred: np.ndarray = field(default=None)  # 1.0 where the candidate is the user's preferred spelling


def posterior(f: Features, w: Weights, use_ctx: bool = True, use_style: bool = True) -> np.ndarray:
    s = w.char * f.char + w.freq * f.freq
    if use_ctx:
        s = s + w.ctx * f.ctx
    if use_style and f.preferred is not None:
        s = s + w.style * f.preferred
    s = s - s.max()
    p = np.exp(s)
    return p / p.sum()


def choose(f: Features, w: Weights, known: bool, use_ctx: bool = True, use_style: bool = True,
           tau: float | None = None) -> tuple[str, float]:
    """Return (output word, confidence). Output is the original unless a correction clears the threshold."""
    if len(f.candidates) < 2:
        return f.candidates[0], 1.0
    p = posterior(f, w, use_ctx, use_style)
    best = 1 + int(np.argmax(p[1:]))
    thr = tau if tau is not None else (w.tau_known if known else w.tau_unknown)
    if p[best] >= thr and p[best] > p[0]:
        return f.candidates[best], float(p[best])
    return f.candidates[0], float(p[0])
