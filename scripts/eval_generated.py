"""Convert the generated sentence-pair sets in data/gold/ to typo rows and evaluate the engine on them.

Inputs (wrong,correct CSVs, one sentence pair per row):
    data/gold/roman_urdu_new.csv
    data/gold/roman_urdu_sentence_pairs_all.csv
Output:
    data/gold/generated_typos.tsv   noisy, intended, context, source, origin, error_type

These rows are labelled source="generated set". They are kept apart from data/gold/real_typos.tsv (human-collected) and
are EVALUATION ONLY: no training script reads them (training reads data/processed/ and data/interim/ only).

Usage: python scripts/eval_generated.py [--top 20]
"""
from __future__ import annotations

import argparse
import csv
import difflib
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.typos import NEIGHBORS, PHONETIC, VOWELS  # noqa: E402
from src.engine.engine import Engine  # noqa: E402
from src.seed import load_config, resolve, set_seed  # noqa: E402

INPUTS = ["roman_urdu_new.csv", "roman_urdu_sentence_pairs_all.csv"]
OUT_NAME = "generated_typos.tsv"
SOURCE = "generated set"
TOKEN = re.compile(r"[a-z0-9']+")


def tokens(s: str) -> list[str]:
    return TOKEN.findall(s.lower())


def classify(noisy: str, clean: str) -> str:
    """Best-effort typo type using the same names as src/data/typos.py, plus 'substitute' and 'multi'."""
    n, c = noisy, clean
    if len(n) == len(c) - 1:
        for i in range(len(c)):
            if c[:i] + c[i + 1:] == n:
                return "drop_vowel" if c[i] in VOWELS and i > 0 else "delete"
    if len(n) == len(c) + 1:
        for i in range(len(n)):
            if n[:i] + n[i + 1:] == c:
                return "double" if (i > 0 and n[i] == n[i - 1]) or (i + 1 < len(n) and n[i] == n[i + 1]) else "insert"
    for p, r in PHONETIC:  # checked before keyboard/swap: e.g. ai->ay is phonetic, not swap
        for i in range(len(c)):
            if c.startswith(p, i) and c[:i] + r + c[i + len(p):] == n:
                return "phonetic"
    if len(n) == len(c):
        diff = [i for i in range(len(c)) if n[i] != c[i]]
        if len(diff) == 2 and diff[1] == diff[0] + 1 and n[diff[0]] == c[diff[1]] and n[diff[1]] == c[diff[0]]:
            return "swap"
        if len(diff) == 1:
            return "keyboard" if n[diff[0]] in NEIGHBORS.get(c[diff[0]], "") else "substitute"
    # several non-initial vowels dropped (SMS style: link -> lnk handled above, bohat -> bht here)
    if len(n) < len(c) and n[:1] == c[:1] and "".join(ch for i, ch in enumerate(c) if i == 0 or ch not in VOWELS) == \
            "".join(ch for i, ch in enumerate(n) if i == 0 or ch not in VOWELS):
        return "drop_vowel"
    return "multi"


def convert(gold: Path) -> tuple[list[dict], dict]:
    rows, stats = [], Counter()
    for name in INPUTS:
        with open(gold / name, encoding="utf-8", newline="") as f:
            for line_no, r in enumerate(csv.DictReader(f), start=2):
                w, c = tokens(r["wrong"]), tokens(r["correct"])
                stats["sentences"] += 1
                sm = difflib.SequenceMatcher(a=w, b=c, autojunk=False)
                for op, a0, a1, b0, b1 in sm.get_opcodes():
                    if op == "equal":
                        continue
                    if op != "replace" or a1 - a0 != b1 - b0:
                        stats["skipped_split_merge"] += 1  # word split/merged/inserted: not a one-word typo
                        continue
                    for k in range(a1 - a0):
                        noisy, intended = w[a0 + k], c[b0 + k]
                        j = b0 + k
                        rows.append({"noisy": noisy, "intended": intended, "context": " ".join(c[max(0, j - 4):j]),
                                     "source": SOURCE, "origin": f"{name} line {line_no}",
                                     "error_type": classify(noisy, intended)})
    stats["typo_rows_raw"] = len(rows)
    seen, uniq = set(), []
    for r in rows:
        key = (r["noisy"], r["intended"], r["context"])
        if key not in seen:
            seen.add(key)
            uniq.append(r)
    stats["typo_rows_dedup"] = len(uniq)
    stats["unique_typo_pairs"] = len({(r["noisy"], r["intended"]) for r in uniq})
    return uniq, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=20)
    args = ap.parse_args()
    cfg = load_config()
    set_seed(cfg["seed"])
    gold = resolve(cfg["paths"]["gold_dir"])
    rows, stats = convert(gold)
    out = gold / OUT_NAME
    with open(out, "w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)
    print(f"wrote {out}")
    for k, v in stats.items():
        print(f"  {k}: {v}")

    eng = Engine.load(cfg, with_ngram=True)
    rw_min = cfg["eval"].get("real_word_min_count", 1000)
    by_type: dict[str, list[bool]] = defaultdict(list)
    fails: Counter = Counter()
    rw, nw = [], []
    for r in rows:
        pred = eng.correct_word(r["noisy"], r["context"].split())
        ok = pred == r["intended"]
        by_type[r["error_type"]].append(ok)
        (rw if eng.freq.get(r["noisy"], 0) >= rw_min else nw).append(ok)
        if not ok:
            fails[(r["noisy"], r["intended"], pred, r["error_type"])] += 1

    allok = [x for v in by_type.values() for x in v]
    print(f"\noverall accuracy: {sum(allok) / len(allok):.3f}  ({sum(allok)}/{len(allok)})")
    print(f"  non-word typos:  {sum(nw) / max(1, len(nw)):.3f}  (n={len(nw)})")
    print(f"  real-word typos: {sum(rw) / max(1, len(rw)):.3f}  (n={len(rw)}; noisy form train count >= {rw_min})")
    print("\naccuracy by typo type:")
    print(f"  {'type':<12}{'n':>6}{'acc':>8}")
    for t, v in sorted(by_type.items(), key=lambda kv: -len(kv[1])):
        print(f"  {t:<12}{len(v):>6}{sum(v) / len(v):>8.3f}")
    print(f"\ntop {args.top} failures (by frequency):")
    print(f"  {'count':>5}  {'typo':<14}{'intended':<14}{'predicted':<14}type")
    for (n, i, p, t), k in fails.most_common(args.top):
        print(f"  {k:>5}  {n:<14}{i:<14}{p:<14}{t}")


if __name__ == "__main__":
    main()
