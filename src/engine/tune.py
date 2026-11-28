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
    """rows: (noisy, clean, prev_words). Returns per-row (noisy, clean, features|None, pair_margin|None).

    Features are computed for every word the engine could consider under some grid setting (incl. 2-letter words
    and abbreviation-rule words); `evaluate` applies the gating of the Weights being scored. pair_margin is the LM
    margin for configured context pairs (engine step 3b), None for other words.
    """
    loose = Weights(rare_count=MAX_RARE_COUNT, abbrev_ratio=MIN_ABBREV_RATIO)
    cache = []
    for noisy, clean, prev in rows:
        if len(noisy) < 2 or not noisy.isalpha():
            cache.append((noisy, clean, None, None))
            continue
        if eng.codemix.is_english(noisy, prev.split()[-1] if prev.split() else None):
            cache.append((noisy, clean, None, None))
            continue
        pm = eng.pair_margin(noisy, prev.split())
        if eng.frequent_kept(noisy, loose):   # kept under every grid setting
            cache.append((noisy, clean, None, pm))
            continue
        cache.append((noisy, clean, eng.features(noisy, prev.split()), pm))
    return cache


def predict_cached(eng: Engine, cache, w: Weights, use_ctx=True, rules=False) -> list[tuple[str, str, str]]:
    """(noisy, clean, predicted) for each cached row under Weights `w`. `rules`: also apply the unknown-word rules
    (long vowel, loanword; engine step 6), as Engine.decide does. Chat skeleton spellings (Engine.short_spellings,
    as configured when this runs) are kept, as Engine.decide does."""
    out = []
    for noisy, clean, f, pm in cache:
        if noisy in eng.short_spellings or noisy in eng.protected_extra:
            out.append((noisy, clean, noisy))   # chat skeleton (only suggested) / extra-dictionary word: kept
            continue
        if use_ctx and pm is not None and w.pair_margin > 0 and pm >= w.pair_margin:
            out.append((noisy, clean, eng.pairs[noisy]))
            continue
        short = eng.is_short(noisy)
        if f is None or eng.frequent_kept(noisy, w) or (short and w.tau_short > 1):
            out.append((noisy, clean, noisy))
            continue
        known = noisy in eng.freq
        pred, _ = rerank.choose(f, w, known, use_ctx, False, short=short, abbrev=eng.truncated(noisy, w))
        if pred != noisy and eng.guards_form(noisy, pred):
            pred = noisy   # a common word is not changed into another valid form of itself
        if rules and not known:
            d = eng.unknown_word_rule(noisy, pred, w)
            pred = d.output if d is not None else pred
        out.append((noisy, clean, pred))
    return out


def handled(eng: Engine, noisy: str, clean: str, pred: str) -> bool:
    """Right, or a kept chat skeleton spelling whose intended full spelling is among the offered suggestions."""
    return pred == clean or (pred == noisy and clean in eng.short_spellings.get(noisy, ())[:3])


def evaluate(eng: Engine, cache, w: Weights, use_ctx=True) -> dict:
    return M.correction_metrics(predict_cached(eng, cache, w, use_ctx))
