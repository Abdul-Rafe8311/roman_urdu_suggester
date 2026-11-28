"""Extra correction-dictionary words: valid targets for spelling correction that are not in the LM vocabulary.

The vocabulary (data/vocab/vocab.tsv) comes from the formal training corpus, so everyday chat words (bhej, chai, bike,
mujhy) and English loanwords (kitchen, error) can never be proposed as corrections. This adds, as SymSpell candidates
only (the LM vocabulary is unchanged):

  * "english": data/vocab/english_common.txt (the 5,000 wordfreq words the English protection list already uses;
    never english_heldout.txt, which is evaluation-only)
  * "chat":    words of data/synthetic/chat_train.txt (Claude-generated chat sentences, training split only;
    chat_val.txt and every test / gold set are excluded)

Every extra word gets the same pseudo-count `count` (it has no count in the formal corpus) and, since the LM cannot
score it, the context score `ctx` (engine.extra_ctx) instead of the LM log-probability. The spec lives in
artifacts/models/engine_config.json under "dictionary" and is chosen on validation by scripts/tune_fixes.py; with no
spec the engine behaves exactly as before.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

SOURCES = ("english", "chat")


def load_extra_words(spec: dict | None, vocab_dir: Path, chat_train: Path, vocab_words: set[str]) -> dict[str, int]:
    """word -> pseudo-count for the configured sources, excluding words already in the vocabulary."""
    if not spec or not spec.get("sources"):
        return {}
    unknown = set(spec["sources"]) - set(SOURCES)
    if unknown:
        raise ValueError(f"unknown dictionary sources {sorted(unknown)}; expected a subset of {SOURCES}")
    min_len, count = int(spec.get("min_len", 3)), int(spec.get("count", 11))
    words: set[str] = set()
    if "english" in spec["sources"]:
        p = vocab_dir / "english_common.txt"
        if p.exists():
            words |= {l.strip() for l in open(p, encoding="utf-8") if l.strip()}
    if "chat" in spec["sources"] and chat_train.exists():
        c = Counter(w for l in open(chat_train, encoding="utf-8") for w in l.lower().split())
        words |= {w for w, n in c.items() if n >= int(spec.get("chat_min_count", 1))}
    return {w: count for w in sorted(words) if len(w) >= min_len and w.isalpha() and w.isascii() and w not in vocab_words}


def heldout_typo_rows(words: set[str], exclude: set[str], frac: float, seed: int, probs: dict[str, float],
                      contexts: dict[str, list[str]], fallback: list[list[str]]) -> list[tuple[str, str, str]]:
    """Validation typos whose targets are extra-dictionary words: one synthetic typo (src/data/typos.py, the
    generator of typo_val.tsv) for each word of a seeded `frac` slice of `words - exclude`. `exclude` holds words the
    char scorer saw as training targets and every gold-set word, so neither memorised pairs nor test words are
    tuned on. Context: the word's previous words in `contexts` (validation sentences), else a fallback context.
    Returns (noisy, clean, previous words)."""
    import random

    from src.data.typos import corrupt_word
    rng = random.Random(seed)
    pool = sorted(words - exclude)
    held = sorted(rng.sample(pool, int(frac * len(pool))))
    rows = []
    for i, w in enumerate(held):
        r = corrupt_word(w, rng, probs)
        if r is None or r[0] == w:
            continue
        ctx = contexts.get(w) or fallback[i % len(fallback)]
        rows.append((r[0], w, " ".join(ctx[-4:])))
    return rows
