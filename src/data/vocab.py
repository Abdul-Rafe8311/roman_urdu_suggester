"""Vocabulary construction and conservative spelling-variant grouping (train data only)."""
from __future__ import annotations

import collections
import csv
import re
from pathlib import Path

VOWELS = set("aeiouy")


def count_words(path: Path) -> collections.Counter:
    c: collections.Counter = collections.Counter()
    with open(path, encoding="utf-8") as f:
        for line in f:
            c.update(line.split())
    return c


def build_vocab(counter: collections.Counter, min_count: int, max_size: int) -> list[tuple[str, int]]:
    items = [(w, n) for w, n in counter.items() if n >= min_count]
    items.sort(key=lambda x: (-x[1], x[0]))
    return items[:max_size]


def write_tsv(path: Path, header: list[str], rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def read_vocab(path: Path) -> list[tuple[str, int]]:
    with open(path, encoding="utf-8") as f:
        r = csv.DictReader(f, delimiter="\t")
        return [(row["word"], int(row["count"])) for row in r]


def edit_distance(a: str, b: str, cap: int = 3) -> int:
    """Levenshtein distance with early exit once it exceeds `cap`."""
    if abs(len(a) - len(b)) > cap:
        return cap + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        if min(cur) > cap:
            return cap + 1
        prev = cur
    return prev[-1]


def skeleton(w: str) -> str:
    """Roman Urdu phonetic skeleton: collapse repeats, unify common digraphs, drop non-initial vowels."""
    s = re.sub(r"(.)\1+", r"\1", w)
    s = s.replace("kh", "K").replace("gh", "G").replace("sh", "S").replace("ch", "C")
    s = s.replace("ph", "f").replace("aa", "a")
    # 'h' after a consonant is usually an aspiration marker (achha/acha); drop it after the first letter
    s = re.sub(r"(?<=[^aeiouy])h", "", s) if len(s) > 3 else s
    return s[:1] + "".join(c for c in s[1:] if c not in VOWELS)


def propose_variants(vocab: list[tuple[str, int]], min_len: int = 4, max_ed: int = 2,
                     max_ratio: float = 0.5) -> list[dict]:
    """Conservative draft: same skeleton, edit distance <= max_ed, both words >= min_len,
    and the variant must be at most `max_ratio` as frequent as the canonical form.

    Output is a DRAFT: skeleton equality does not make two words variants
    (e.g. bara/bura share a skeleton but differ in meaning), so nothing here is marked reviewed.
    """
    groups: dict[str, list[tuple[str, int]]] = collections.defaultdict(list)
    for w, n in vocab:
        if len(w) >= min_len:
            groups[skeleton(w)].append((w, n))
    rows = []
    for sk, members in groups.items():
        if len(members) < 2:
            continue
        members.sort(key=lambda x: -x[1])
        canon, cn = members[0]
        for w, n in members[1:]:
            ed = edit_distance(w, canon, max_ed)
            if ed <= max_ed and n <= max_ratio * cn:
                rows.append({"variant": w, "canonical": canon, "count": n, "reviewed": 0,
                             "edit_distance": ed, "canonical_count": cn, "ratio": round(n / cn, 4)})
    rows.sort(key=lambda r: -r["count"])
    return rows


def load_variants(path: Path, trusted_only: bool = True) -> dict[str, str]:
    """Return {variant: canonical}. Only rows with reviewed == 1 are trusted by default."""
    out: dict[str, str] = {}
    if not path.exists():
        return out
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if not trusted_only or row["reviewed"].strip() == "1":
                out[row["variant"]] = row["canonical"]
    return out
