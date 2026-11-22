"""Cached-feature scoring used for threshold tuning and ablation re-tuning (validation data only)."""
from __future__ import annotations

from src.engine import rerank
from src.engine.engine import Engine
from src.engine.rerank import Weights
from src.eval import metrics as M

# Loosest settings any tuning grid may pick; rows outside them are never considered and need no features.
MAX_RARE_COUNT = 1000
MIN_ABBREV_RATIO = 5.0


def build_cache(eng: Engine, rows: list[tuple[str, str, str]]):
    """rows: (noisy, clean, prev_words). Returns per-row (noisy, clean, features|None).

    Features are computed for every word the engine could consider under some grid setting (incl. 2-letter words
    and abbreviation-rule words); `evaluate` applies the gating of the Weights being scored.
    """
    loose = Weights(rare_count=MAX_RARE_COUNT, abbrev_ratio=MIN_ABBREV_RATIO)
    cache = []
    for noisy, clean, prev in rows:
        if len(noisy) < 2 or not noisy.isalpha():
            cache.append((noisy, clean, None))
            continue
        if eng.codemix.is_english(noisy, prev.split()[-1] if prev.split() else None):
            cache.append((noisy, clean, None))
            continue
        if eng.frequent_kept(noisy, loose):   # kept under every grid setting
            cache.append((noisy, clean, None))
            continue
        cache.append((noisy, clean, eng.features(noisy, prev.split())))
    return cache


def evaluate(eng: Engine, cache, w: Weights, use_ctx=True) -> dict:
    out = []
    for noisy, clean, f in cache:
        short = eng.is_short(noisy)
        if f is None or eng.frequent_kept(noisy, w) or (short and w.tau_short > 1):
            out.append((noisy, clean, noisy))
            continue
        pred, _ = rerank.choose(f, w, noisy in eng.freq, use_ctx, False, short=short)
        out.append((noisy, clean, pred))
    return M.correction_metrics(out)
