"""Right-context evidence for ambiguous short forms (k = ki / ke / ka): which reading fits the words AFTER it.

The postposition agrees with the following noun (ali ki kitaab, ali ke saath), and takes the oblique form ke when that
noun is itself followed by a postposition (ali ke ghar mein, but ali ka ghar hai / ali ka ghar.). The LM only sees the
previous words, so readings are scored as

    score(o) = log p_LM(o | previous words) + beta * [log P(o | right) - log P(o)]

(Bayes: p(o | left, right) ~ p(o | left) * P(o | right) / P(o)). P(o | right) is counted in the training text with
back-off from the next two words to the next word to the prior:

    P(o)              = c(o) / sum c
    P(o | n1)         = (c(o, n1) + mu * P(o)) / (c(n1) + mu)
    P(o | n1, n2)     = (c(o, n1, n2) + mu2 * P(o | n1)) / (c(n1, n2) + mu2)       n2 = END after the last word

When no reading was ever seen before n1, the right-context term is skipped. beta, mu, mu2 (mu2 = 0: next word only)
are tuned on validation by scripts/tune_short_forms.py and stored in engine_config.json "short_form".
"""
from __future__ import annotations

import csv
import math
from collections import Counter
from pathlib import Path

FILE_NAME = "short_form_next.tsv"
END = "</s>"
TOTAL = "<total>"


def count_right(paths: list[Path], readings: set[str]) -> Counter:
    """Counter over (reading, n1, n2) and (reading, n1, "") and (reading, TOTAL, "") for every reading followed by
    at least one word; n2 is END when n1 ends the sentence."""
    c: Counter = Counter()
    for p in paths:
        with open(p, encoding="utf-8") as f:
            for line in f:
                w = line.split()
                for i in range(len(w) - 1):
                    if w[i] in readings:
                        n1 = w[i + 1]
                        n2 = w[i + 2] if i + 2 < len(w) else END
                        c[(w[i], TOTAL, "")] += 1
                        c[(w[i], n1, "")] += 1
                        c[(w[i], n1, n2)] += 1
    return c


def save(path: Path, counts: Counter, min_pair_count: int = 2) -> None:
    """Writes every one-word row and the two-word rows seen at least `min_pair_count` times (keeps the file small)."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f, delimiter="\t")
        wr.writerow(["reading", "next", "next2", "count"])
        for (r, n1, n2), n in sorted(counts.items(), key=lambda t: (t[0][0], -t[1], t[0][1], t[0][2])):
            if n2 == "" or n >= min_pair_count:
                wr.writerow([r, n1, n2, n])


class RightContext:
    def __init__(self, counts: dict[tuple[str, str, str], int]):
        self.c = counts
        tot = {r: n for (r, n1, n2), n in counts.items() if n1 == TOTAL}
        s = float(sum(tot.values())) or 1.0
        self.prior = {r: n / s for r, n in tot.items()}

    @classmethod
    def load(cls, path: Path) -> "RightContext | None":
        if not path.exists():
            return None
        with open(path, encoding="utf-8") as f:
            return cls({(r["reading"], r["next"], r.get("next2") or ""): int(r["count"])   # no next2: one-word file
                        for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)})

    def log_ratio(self, readings: list[str], n1: str, n2: str | None, mu: float, mu2: float) -> list[float] | None:
        """log P(o | right) - log P(o) for each reading, or None if no reading was ever followed by n1."""
        c1 = [self.c.get((o, n1, ""), 0) for o in readings]
        if not any(c1):
            return None
        pr = [self.prior.get(o, 1e-9) for o in readings]
        s1 = sum(c1)
        p = [(c + mu * q) / (s1 + mu) for c, q in zip(c1, pr)]
        if n2 is not None and mu2 > 0:
            c2 = [self.c.get((o, n1, n2), 0) for o in readings]
            s2 = sum(c2)
            if s2:
                p = [(c + mu2 * q) / (s2 + mu2) for c, q in zip(c2, p)]
        return [math.log(x) - math.log(q) for x, q in zip(p, pr)]
