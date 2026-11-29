"""Unified evaluation helpers. Every model is evaluated through the same callables on the same examples.

Interfaces:
    predict(context: list[str], k: int, prefix: str) -> list[str]     next-word / completion suggestions
    correct(word: str, prev_words: list[str]) -> str                  corrected form (== word when unchanged)
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Callable

from src.eval import metrics as M


def read_lines(path: Path) -> list[str]:
    return [l.strip() for l in open(path, encoding="utf-8") if l.strip()]


def nextword_examples(sentences: list[str], vocab: set[str], context_len: int | None = None
                      ) -> list[tuple[list[str], str]]:
    """(context, target) for every position i >= 1 whose target is in the vocabulary (OOV targets are excluded
    and their share is reported separately by `oov_rate`). The context is every previous word of the sentence
    (`context_len` caps it): the models read only their own window (LM 4 words, N-gram 2), the suggester's
    recent-words cache reads all of it."""
    ex = []
    for s in sentences:
        w = s.split()
        for i in range(1, len(w)):
            if w[i] in vocab:
                ex.append((w[0 if context_len is None else max(0, i - context_len):i], w[i]))
    return ex


def oov_rate(sentences: list[str], vocab: set[str]) -> float:
    tot = oov = 0
    for s in sentences:
        for x in s.split()[1:]:
            tot += 1
            oov += x not in vocab
    return oov / max(1, tot)


def eval_nextword(predict: Callable, examples, ks=(1, 3, 5)) -> dict[str, float]:
    ranked = [predict(c, max(ks), "") for c, _ in examples]
    return M.topk_accuracy(ranked, [t for _, t in examples], ks)


def eval_prefix(predict: Callable, examples, lengths=(1, 2, 3), k: int = 3) -> dict[str, float]:
    out = {}
    for L in lengths:
        sub = [(c, t) for c, t in examples if len(t) > L]
        hits = sum(t in predict(c, k, t[:L]) for c, t in sub)
        out[f"prefix{L}_top{k}"] = hits / max(1, len(sub))
    return out


def read_typo_rows(path: Path) -> list[tuple[str, str, str, str]]:
    with open(path, encoding="utf-8") as f:
        return [(r["noisy"], r["clean"], r["error_type"], r["prev_words"])
                for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)]


def read_variant_rows(path: Path) -> list[tuple[str, str, str]]:
    with open(path, encoding="utf-8") as f:
        return [(r["word"], r["canonical"], r["prev_words"])
                for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)]


def eval_correction(correct: Callable, rows, variant_rows=None, english: list[str] | None = None,
                    real_word: Callable[[str], bool] | None = None) -> dict[str, float]:
    preds = [correct(n, p.split()) for n, _, _, p in rows]
    # accuracy split by whether the typo produced another valid vocabulary word (when real_word is given)
    res = M.correction_metrics([(n, c, p) for (n, c, _, _), p in zip(rows, preds)], real_word)
    if variant_rows:
        vp = [correct(w, p.split()) for w, _, p in variant_rows]
        res["variant_false_correction_rate"] = 1 - M.keep_rate([w for w, _, _ in variant_rows], vp)
    if english:
        res["english_keep_rate"] = M.keep_rate(english, [correct(w, []) for w in english])
    return res


def by_error_type(correct: Callable, rows) -> dict[str, float]:
    out: dict[str, list[int]] = {}
    for n, c, t, p in rows:
        if t == "none":
            continue
        out.setdefault(t, []).append(correct(n, p.split()) == c)
    return {f"acc_{t}": sum(v) / len(v) for t, v in out.items()}
