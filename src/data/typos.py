"""Synthetic typo generation (error types, keyboard model, Roman Urdu phonetic slips) and dataset builders."""
from __future__ import annotations

import random
from pathlib import Path
from typing import Iterable

from src.data.vocab import write_tsv

QWERTY = ["qwertyuiop", "asdfghjkl", "zxcvbnm"]
NEIGHBORS: dict[str, str] = {}
for r, row in enumerate(QWERTY):
    for c, ch in enumerate(row):
        n = set()
        for dr in (-1, 0, 1):
            rr = r + dr
            if 0 <= rr < 3:
                for dc in (-1, 0, 1):
                    cc = c + dc + (0 if dr == 0 else (0 if dr == -1 else 0))
                    if 0 <= cc < len(QWERTY[rr]) and QWERTY[rr][cc] != ch:
                        n.add(QWERTY[rr][cc])
        NEIGHBORS[ch] = "".join(sorted(n))

VOWELS = "aeiou"
# Roman Urdu phonetic slips: (pattern, replacement). Applied at a random occurrence.
PHONETIC = [("kh", "h"), ("h", "kh"), ("z", "j"), ("j", "z"), ("ai", "ay"), ("ay", "ai"), ("ee", "i"), ("i", "ee"),
            ("oo", "u"), ("u", "oo"), ("aa", "a"), ("a", "aa"), ("ei", "ai"), ("o", "u"), ("e", "i"), ("q", "k"),
            ("k", "q"), ("w", "v"), ("sh", "s"), ("s", "sh")]

ERROR_TYPES = ["delete", "insert", "swap", "keyboard", "double", "drop_vowel", "phonetic"]


def _delete(w, rng):
    i = rng.randrange(len(w))
    return w[:i] + w[i + 1:]


def _insert(w, rng):
    i = rng.randrange(len(w) + 1)
    return w[:i] + rng.choice("abcdefghijklmnopqrstuvwxyz") + w[i:]


def _swap(w, rng):
    if len(w) < 2:
        return w
    i = rng.randrange(len(w) - 1)
    return w[:i] + w[i + 1] + w[i] + w[i + 2:]


def _keyboard(w, rng):
    idx = [i for i, c in enumerate(w) if c in NEIGHBORS]
    if not idx:
        return w
    i = rng.choice(idx)
    return w[:i] + rng.choice(NEIGHBORS[w[i]]) + w[i + 1:]


def _double(w, rng):
    i = rng.randrange(len(w))
    return w[:i + 1] + w[i] + w[i + 1:]


def _drop_vowel(w, rng):
    idx = [i for i, c in enumerate(w) if c in VOWELS and i > 0]
    if not idx:
        return w
    i = rng.choice(idx)
    return w[:i] + w[i + 1:]


def drop_vowels(w: str, rng: random.Random, k: int = 2) -> str:
    """SMS-style abbreviation: drop `k` non-initial vowels (bohat -> bht, mujhe -> mjh). Char-scorer augmentation only."""
    idx = [i for i, c in enumerate(w) if c in VOWELS and i > 0]
    if len(idx) < k:
        return w
    drop = set(rng.sample(idx, k))
    return "".join(c for i, c in enumerate(w) if i not in drop)


def _phonetic(w, rng):
    opts = [(p, r) for p, r in PHONETIC if p in w]
    if not opts:
        return w
    p, r = rng.choice(opts)
    starts = [i for i in range(len(w)) if w.startswith(p, i)]
    i = rng.choice(starts)
    return w[:i] + r + w[i + len(p):]


_FUNCS = {"delete": _delete, "insert": _insert, "swap": _swap, "keyboard": _keyboard, "double": _double,
          "drop_vowel": _drop_vowel, "phonetic": _phonetic}


def corrupt_word(word: str, rng: random.Random, probs: dict[str, float], max_tries: int = 5) -> tuple[str, str] | None:
    """Return (noisy, error_type) or None if no realistic corruption was found.

    Words shorter than 3 letters are never corrupted (too ambiguous to be a useful training signal).
    One error per word, so noisy words stay within a small edit distance of the clean word.
    """
    if len(word) < 3:
        return None
    types = list(probs)
    weights = [probs[t] for t in types]
    for _ in range(max_tries):
        t = rng.choices(types, weights)[0]
        noisy = _FUNCS[t](word, rng)
        if noisy != word and len(noisy) >= 2:
            return noisy, t
    return None


def make_pairs(sentences: Iterable[str], n_pairs: int, vocab: set[str], probs: dict[str, float],
               unchanged_fraction: float, seed: int, per_sentence: int = 1, context_len: int = 4) -> list[tuple]:
    """Build (noisy, clean, error_type, prev_words) rows from a list of sentences.

    Only in-vocabulary words are used as `clean` targets. `unchanged_fraction` of rows have noisy == clean
    (error_type 'none') to teach the model when not to correct.
    """
    rng = random.Random(seed)
    sents = list(sentences)
    rows: list[tuple] = []
    order = list(range(len(sents)))
    rng.shuffle(order)
    while len(rows) < n_pairs:
        progressed = False
        for si in order:
            w = sents[si].split()
            cand = [i for i, x in enumerate(w) if x in vocab]
            if not cand:
                continue
            for i in rng.sample(cand, min(per_sentence, len(cand))):
                prev = " ".join(w[max(0, i - context_len):i])
                if rng.random() < unchanged_fraction:
                    rows.append((w[i], w[i], "none", prev))
                else:
                    # only words long enough to corrupt are used; otherwise skip (keeps 'none' share = unchanged_fraction)
                    res = corrupt_word(w[i], rng, probs)
                    if res is None:
                        continue
                    rows.append((res[0], w[i], res[1], prev))
                progressed = True
                if len(rows) >= n_pairs:
                    return rows
        if not progressed:
            break
    return rows


SHORT_ERROR_TYPES = ("insert", "keyboard", "swap", "phonetic", "double")


def make_short_pairs(sentences: Iterable[str], targets: set[str], n_pairs: int, seed: int,
                     context_len: int = 4) -> list[tuple]:
    """(noisy, clean, error_type, prev_words) typo rows for 2-letter function words (ki -> kix, ko -> ku).

    `corrupt_word` skips words under 3 letters, so the main typo sets contain no such rows; this builds them from the
    given split's sentences (evaluation and tuning only). Deletions are excluded (they leave one letter, which the
    engine never corrects). Rows whose noisy form is itself a target word are dropped (real-word confusions).
    """
    rng = random.Random(seed)
    sents = list(sentences)
    rng.shuffle(sents)
    rows: list[tuple] = []
    for s in sents:
        w = s.split()
        idx = [i for i, x in enumerate(w) if x in targets]
        if not idx:
            continue
        i = rng.choice(idx)
        t = rng.choice(SHORT_ERROR_TYPES)
        noisy = _FUNCS[t](w[i], rng)
        if noisy == w[i] or noisy in targets or len(noisy) < 2:
            continue
        rows.append((noisy, w[i], t, " ".join(w[max(0, i - context_len):i])))
        if len(rows) >= n_pairs:
            break
    return rows


SEED_VARIANTS = [("kia", "kya"), ("kiya", "kya"), ("hy", "hai"), ("nai", "nahi"), ("nahin", "nahi"),
                 ("rahay", "rahe"), ("jisay", "jise"), ("mujay", "mujhe"), ("acha", "achha"), ("bohat", "bahut")]


def make_variant_test(sentences: Iterable[str], draft_variants: dict[str, str], vocab: set[str], n: int,
                      seed: int, context_len: int = 4) -> list[tuple]:
    """Rows (word, canonical, prev_words, expected_action='keep') for words that are variants of another form.

    Variants come from the DRAFT variant map (unreviewed) plus a short seed list of well-known Roman Urdu
    variants, restricted to forms that occur in the evaluation sentences. Expected action is always `keep`.
    """
    rng = random.Random(seed)
    pairs = dict(draft_variants)
    pairs.update({v: c for v, c in SEED_VARIANTS if v in vocab})
    rows = []
    sents = list(sentences)
    rng.shuffle(sents)
    for s in sents:
        w = s.split()
        for i, x in enumerate(w):
            if x in pairs:
                rows.append((x, pairs[x], " ".join(w[max(0, i - context_len):i]), "keep"))
        if len(rows) >= n * 3:
            break
    rng.shuffle(rows)
    return rows[:n]


def save_pairs(path: Path, rows: list[tuple]) -> None:
    write_tsv(path, ["noisy", "clean", "error_type", "prev_words"], rows)
