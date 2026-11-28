"""Variant-aware scoring: count a correction as right when it is a valid spelling variant of the intended word.

Roman Urdu has no standard spelling, and gold sets disagree on it: the generated set writes chat spellings (mujhy,
khany, dafa) where the vocabulary has mujhe, khanay, dafaa. Strict scoring calls `dafa -> dafaa` a failure. Here a
prediction also counts as correct when

  1. it has the same spelling key as the intended word: long vowels ee -> i, oo -> u, other doubled letters collapsed
     (tayyar = tayar, jahaan = jahan, kitaab = kitab) and a final chat "-y" / "-ay" read as "-e" (mujhy = mujhe,
     khanay = khane). Differences other than that ending count only when both words have >= MIN_LEN letters: in short
     words vowel length often separates different words (kam / kaam, par / paar, nam / naam), and
  2. it is a real spelling, not a leftover typo: a word the engine changed must be in the reference lexicon
     (vocab.tsv + English list + synthetic-chat words, the same for every model compared); a word the engine left as
     typed must be an established spelling (vocab count >= KEEP_MIN_COUNT), so `sath` (for saath) counts but an
     uncorrected doubling typo such as `sathh` never does.

The unreviewed draft variant map (variants.tsv, reviewed=0) is NOT used: it pairs grammatical forms (gaya / gaye).
Strict accuracy stays the headline metric and every acceptance target is checked on it; this is reported next to it.
"""
from __future__ import annotations

import re

KEEP_MIN_COUNT = 200
MIN_LEN = 5
_DOUBLE = re.compile(r"(.)\1+")
_END = re.compile(r"(ay|(?<=[^aeiou])y)$")


def spelling_key(w: str) -> str:
    return _END.sub("e", _DOUBLE.sub(r"\1", w.replace("ee", "i").replace("oo", "u")))


def _ending_only(a: str, b: str) -> bool:
    return _END.sub("e", a) == _END.sub("e", b)


class VariantScorer:
    def __init__(self, counts: dict[str, int], lexicon: set[str]):
        self.counts, self.lexicon = counts, lexicon | set(counts)

    @classmethod
    def load(cls, cfg: dict) -> "VariantScorer":
        from src.data.vocab import read_vocab
        from src.engine.dictionary import load_extra_words
        from src.seed import resolve
        P = cfg["paths"]
        vdir = resolve(P["vocab_dir"])
        counts = dict(read_vocab(vdir / "vocab.tsv"))
        extra = load_extra_words({"sources": ["english", "chat"], "min_len": 1}, vdir,
                                 resolve(P.get("synthetic_dir", "data/synthetic")) / "chat_train.txt", set(counts))
        return cls(counts, set(extra))

    def equal(self, noisy: str, intended: str, pred: str) -> bool:
        if pred == intended:
            return True
        if spelling_key(pred) != spelling_key(intended):
            return False
        if min(len(pred), len(intended)) < MIN_LEN and not _ending_only(pred, intended):
            return False
        if pred == noisy:
            return self.counts.get(pred, 0) >= KEEP_MIN_COUNT
        return pred in self.lexicon

    def accuracy(self, rows: list[tuple[str, str, str]]) -> dict[str, float]:
        """rows: (noisy, intended, predicted) typo rows (noisy != intended). Strict and variant-aware accuracy."""
        rows = [r for r in rows if r[0] != r[1]]
        strict = sum(p == c for _, c, p in rows)
        aware = sum(self.equal(n, c, p) for n, c, p in rows)
        n = max(1, len(rows))
        return {"accuracy": strict / n, "accuracy_variant_aware": aware / n, "variant_credited": aware - strict}
