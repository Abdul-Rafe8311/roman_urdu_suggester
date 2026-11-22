"""Validate the existing train/val/test splits and write cleaned interim copies.

Raw files are only read, never modified. Every filtering step is counted so it
can be reported in docs/data_report.md.
"""
from __future__ import annotations

import collections
import re
from pathlib import Path
from typing import Iterable

NON_LATIN = re.compile(r"[؀-ۿݐ-ݿﭐ-﷿ﹰ-﻿]")
VALID = re.compile(r"^[a-z0-9' ]+$")


def read_lines(path: Path) -> Iterable[str]:
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            yield line.strip()


def clean_split(path: Path, min_words: int, stats: dict) -> list[str]:
    """Load one split, dropping empty / Urdu-script / invalid / too-short lines and exact duplicates."""
    seen: set[str] = set()
    out: list[str] = []
    s = collections.Counter()
    for line in read_lines(path):
        s["raw"] += 1
        line = " ".join(line.lower().split())
        if not line:
            s["empty"] += 1
        elif NON_LATIN.search(line):
            s["urdu_script"] += 1
        elif not VALID.match(line):
            s["invalid_chars"] += 1
        elif len(line.split()) < min_words:
            s["too_short"] += 1
        elif line in seen:
            s["duplicate"] += 1
        else:
            seen.add(line)
            out.append(line)
    s["kept"] = len(out)
    stats[path.name] = dict(s)
    return out


def remove_overlap(lines: list[str], block: set[str]) -> tuple[list[str], int]:
    kept = [x for x in lines if x not in block]
    return kept, len(lines) - len(kept)


def trigram_coverage(targets: list[str], train: Iterable[str]) -> list[float]:
    """For each target sentence, the max fraction of its word trigrams found in a single train sentence.

    A high value indicates the target is a near-copy of a train sentence (leakage through augmentation).
    """
    idx: dict[tuple, list[int]] = collections.defaultdict(list)
    n = []
    for i, s in enumerate(targets):
        w = s.split()
        tg = {tuple(w[j:j + 3]) for j in range(max(1, len(w) - 2))}
        n.append(len(tg))
        for g in tg:
            idx[g].append(i)
    best = [0.0] * len(targets)
    for line in train:
        w = line.split()
        hits: collections.Counter = collections.Counter()
        for j in range(max(1, len(w) - 2)):
            for k in idx.get(tuple(w[j:j + 3]), ()):
                hits[k] += 1
        for k, h in hits.items():
            r = min(1.0, h / n[k])
            if r > best[k]:
                best[k] = r
    return best


def write_lines(path: Path, lines: Iterable[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for x in lines:
            f.write(x + "\n")
