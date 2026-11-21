"""M3: generate typo_train/val/test.tsv (from the matching split only) and variant_test.tsv."""
from __future__ import annotations

import collections
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import typos as T  # noqa: E402
from src.data.vocab import read_vocab, write_tsv  # noqa: E402
from src.data.vocab import load_variants  # noqa: E402
from src.seed import load_config, resolve, set_seed  # noqa: E402


def read(path: Path) -> list[str]:
    return [l.strip() for l in open(path, encoding="utf-8") if l.strip()]


def main() -> None:
    cfg = load_config()
    set_seed(cfg["seed"])
    P, C = cfg["paths"], cfg["typos"]
    interim, proc, vdir = resolve(P["interim_dir"]), resolve(P["processed_dir"]), resolve(P["vocab_dir"])
    vocab = {w for w, _ in read_vocab(vdir / "vocab.tsv")}
    probs = C["error_probs"]
    for split, key, per in (("train", "train_pairs", 1), ("val", "val_pairs", 8), ("test", "test_pairs", 8)):
        sents = read(interim / f"{split}.txt")
        rows = T.make_pairs(sents, C[key], vocab, probs, C["unchanged_fraction"], C["seeds"][split], per_sentence=per)
        T.save_pairs(proc / f"typo_{split}.tsv", rows)
        kinds = collections.Counter(r[2] for r in rows)
        oov = sum(1 for r in rows if r[0] in vocab and r[2] != "none")
        print(f"typo_{split}.tsv: {len(rows):,} pairs from {len(sents):,} {split} sentences; "
              f"types={dict(kinds)}; noisy form already in vocab: {oov:,}")

    variants = load_variants(vdir / "variants.tsv", trusted_only=False)
    rows = T.make_variant_test(read(interim / "test.txt"), variants, vocab, C["variant_test_size"], C["seeds"]["test"])
    write_tsv(proc / "variant_test.tsv", ["word", "canonical", "prev_words", "expected_action"], rows)
    print(f"variant_test.tsv: {len(rows)} rows (DRAFT unreviewed variants; expected_action=keep)")
    # validation twin of the variant set (from val sentences) so thresholds are never tuned on test data
    rows = T.make_variant_test(read(interim / "val.txt"), variants, vocab, C["variant_test_size"], C["seeds"]["val"])
    write_tsv(proc / "variant_val.tsv", ["word", "canonical", "prev_words", "expected_action"], rows)
    print(f"variant_val.tsv: {len(rows)} rows")


if __name__ == "__main__":
    main()
