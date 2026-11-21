"""Cached-feature scoring used for threshold tuning and ablation re-tuning (validation data only)."""
from __future__ import annotations

from src.engine import rerank
from src.engine.engine import Engine
from src.engine.rerank import Weights
from src.eval import metrics as M


def build_cache(eng: Engine, rows: list[tuple[str, str, str]]):
    """rows: (noisy, clean, prev_words). Returns per-row (noisy, clean, features|None)."""
    cache = []
    for noisy, clean, prev in rows:
        if len(noisy) < eng.min_len or not noisy.isalpha():
            cache.append((noisy, clean, None))
            continue
        if eng.codemix.is_english(noisy, prev.split()[-1] if prev.split() else None):
            cache.append((noisy, clean, None))
            continue
        if noisy in eng.freq and eng.freq[noisy] >= 1000:   # never considered under any rare_count in the grid
            cache.append((noisy, clean, None))
            continue
        cache.append((noisy, clean, eng.features(noisy, prev.split())))
    return cache


def evaluate(eng: Engine, cache, w: Weights, use_ctx=True) -> dict:
    out = []
    for noisy, clean, f in cache:
        if f is None or (noisy in eng.freq and eng.freq[noisy] >= w.rare_count):
            out.append((noisy, clean, noisy))
            continue
        pred, _ = rerank.choose(f, w, noisy in eng.freq, use_ctx, False)
        out.append((noisy, clean, pred))
    return M.correction_metrics(out)
