"""Build the Claude-written chat-style sentence set and its typo pairs (training data only).

Inputs:
    data/synthetic/batches/*.txt   chat-style Roman Urdu sentences written by Claude (one per line, standard spelling)
Outputs:
    data/synthetic/chat_sentences.txt   cleaned, deduplicated, overlap-filtered sentences (all of them)
    data/synthetic/chat_train.txt       95% -> LM fine-tuning and char-scorer typo pairs
    data/synthetic/chat_val.txt         5%  -> validation only (LM checkpoint selection, char-scorer val loss)
    The split is stable: a sentence that is already in chat_train.txt / chat_val.txt keeps its side, so models
    trained on an earlier build never see their validation sentences move into training (or the reverse); a new
    sentence goes to validation when a hash of its text falls in the lowest VAL_FRACTION.
    data/synthetic/chat_typos_{train,val}.tsv   noisy, clean, error_type, prev_words (src/data/chat_typos.py)
    data/synthetic/build_report.json    counts for every filtering step

Held-out data is never used for anything except removing overlapping sentences:
  * exact match with any sentence of test_set.txt / validation_set.txt / data/interim/{val,test}*.txt or of the
    generated/gold sets in data/gold/ (both `wrong` and `correct` sides);
  * trigram coverage >= 0.5 by a single held-out sentence (the leakage measure of prepare_data.py);
  * containing the `context + intended` phrase (>= 3 words) of any row of data/gold/*.tsv (real_typos.tsv,
    generated_typos.tsv, ...).

Usage: python scripts/build_synthetic.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import split  # noqa: E402
from src.data.chat_typos import make_chat_pairs  # noqa: E402
from src.data.typos import save_pairs  # noqa: E402
from src.data.vocab import read_vocab  # noqa: E402
from src.seed import load_config, resolve, set_seed  # noqa: E402

TOKEN = re.compile(r"[a-z0-9']+")
VAL_FRACTION = 0.05
PAIRS_PER_SENTENCE = {"train": 12, "val": 12}


def norm(s: str) -> str:
    return " ".join(TOKEN.findall(s.lower()))


def heldout_sentences(cfg: dict) -> list[str]:
    """Every sentence that is evaluation or tuning data, normalised the same way as the synthetic sentences."""
    P = cfg["paths"]
    out: list[str] = []
    for p in (resolve(P["raw_test"]), resolve(P["raw_val"])):
        out += [norm(x) for x in split.read_lines(p)]
    interim = resolve(P["interim_dir"])
    for name in ("test.txt", "val.txt", "test_lowoverlap.txt", "val_lowoverlap.txt"):
        if (interim / name).exists():
            out += [norm(x) for x in split.read_lines(interim / name)]
    gold = resolve(P["gold_dir"])
    for p in sorted(gold.glob("*.csv")):
        with open(p, encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                out += [norm(v) for v in r.values() if v]
    return [s for s in dict.fromkeys(out) if s]


def heldout_phrases(cfg: dict) -> set[str]:
    """`context intended` phrases (>= 3 words) of every gold typo row."""
    gold = resolve(cfg["paths"]["gold_dir"])
    out = set()
    for p in sorted(gold.glob("*.tsv")):
        with open(p, encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                ph = norm(f"{r.get('context') or ''} {r.get('intended') or ''}")
                if len(ph.split()) >= 3:
                    out.add(ph)
    return out


def stable_split(lines: list[str], previous: dict[str, list[str]], val_fraction: float) -> dict[str, list[str]]:
    """Split `lines` into train / val so that every sentence of the previous build keeps its side (and its file order);
    a new sentence goes to val when a hash of its text falls in the lowest `val_fraction`. Old sentences that are no
    longer kept are dropped."""
    side = {x: s for s, v in previous.items() for x in v}
    kept = set(lines)
    order = [x for v in previous.values() for x in v if x in kept] + [x for x in lines if x not in side]

    def side_of(x: str) -> str:
        if x in side:
            return side[x]
        return "val" if int(hashlib.sha256(x.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF < val_fraction else "train"

    return {"val": [x for x in order if side_of(x) == "val"], "train": [x for x in order if side_of(x) == "train"]}


def main() -> None:
    cfg = load_config()
    set_seed(cfg["seed"])
    root = resolve("data/synthetic")
    stats: dict = {}
    raw = [x for p in sorted((root / "batches").glob("*.txt")) for x in split.read_lines(p)]
    stats["raw_lines"] = len(raw)
    lines = [norm(x) for x in raw]
    lines = [x for x in lines if len(x.split()) >= cfg["data"]["min_words"]]
    stats["after_min_words"] = len(lines)
    lines = list(dict.fromkeys(lines))
    stats["after_dedup"] = len(lines)

    held = heldout_sentences(cfg)
    held_set = set(held)
    exact = [x for x in lines if x in held_set]
    lines = [x for x in lines if x not in held_set]
    cov = split.trigram_coverage(lines, held)
    near = [x for x, c in zip(lines, cov) if c >= 0.5 and len(x.split()) >= 3]
    near_set = set(near)
    lines = [x for x in lines if x not in near_set]
    phrases = heldout_phrases(cfg)
    by_len: dict[int, set[str]] = {}
    for ph in phrases:
        by_len.setdefault(len(ph.split()), set()).add(ph)

    def has_phrase(s: str) -> bool:
        w = s.split()
        return any(" ".join(w[i:i + n]) in group for n, group in by_len.items() for i in range(len(w) - n + 1))

    phr = [x for x in lines if has_phrase(x)]
    phr_set = set(phr)
    lines = [x for x in lines if x not in phr_set]
    stats.update({"heldout_sentences_checked": len(held), "heldout_phrases_checked": len(phrases),
                  "removed_exact_heldout": len(exact), "removed_trigram_overlap_ge_0.5": len(near),
                  "removed_gold_phrase": len(phr), "kept": len(lines),
                  "removed_examples": {"exact": exact[:10], "trigram": near[:10], "phrase": phr[:10]}})
    split.write_lines(root / "chat_sentences.txt", lines)

    # stable split: keep the side of every sentence of the previous build; hash new ones
    previous = {side: list(split.read_lines(root / f"chat_{side}.txt"))   # read_lines is a generator
                for side in ("train", "val") if (root / f"chat_{side}.txt").exists()}
    if previous:
        parts = stable_split(lines, previous, VAL_FRACTION)
        prev = {x for v in previous.values() for x in v}
        stats["split"] = {"kept_previous_side": sum(x in prev for x in lines), "new": sum(x not in prev for x in lines)}
    else:   # first build: seeded shuffle, as before
        rng = random.Random(cfg["seed"])
        order = list(lines)
        rng.shuffle(order)
        n_val = int(len(order) * VAL_FRACTION)
        parts = {"val": order[:n_val], "train": order[n_val:]}
    vocab = {w for w, _ in read_vocab(resolve(cfg["paths"]["vocab_dir"]) / "vocab.tsv")}
    for name, sents in parts.items():
        split.write_lines(root / f"chat_{name}.txt", sents)
        rows = make_chat_pairs(sents, vocab, PAIRS_PER_SENTENCE[name], seed=cfg["seed"] + (11 if name == "train" else 12))
        save_pairs(root / f"chat_typos_{name}.tsv", rows)
        types: dict[str, int] = {}
        for r in rows:
            types[r[2]] = types.get(r[2], 0) + 1
        stats[f"{name}_sentences"] = len(sents)
        stats[f"{name}_typo_pairs"] = len(rows)
        stats[f"{name}_typo_types"] = dict(sorted(types.items()))
        stats[f"{name}_unique_pairs"] = len({(r[0], r[1]) for r in rows})
    (root / "build_report.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in stats.items() if k != "removed_examples"}, indent=2))


if __name__ == "__main__":
    main()
