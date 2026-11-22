"""M2: build vocab.tsv, draft variants.tsv, a review report, and english_common.txt (train data only)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import vocab as V  # noqa: E402
from src.seed import load_config, resolve, set_seed  # noqa: E402


def build_english(n: int, out: Path) -> str:
    """~n common English words, a-z only. Needs `wordfreq` (pip install wordfreq); it is only used here, at build time."""
    try:
        from wordfreq import top_n_list
    except ImportError:
        raise SystemExit("wordfreq is required to build english_common.txt: pip install wordfreq")
    words = [w for w in top_n_list("en", n * 3) if w.isascii() and w.isalpha() and len(w) >= 2 or w in ("a", "i")]
    held = [w for w in top_n_list("en", n * 3 + 3000) if w.isascii() and w.isalpha() and len(w) >= 3]
    held = [w for w in held if w not in set(words[:n])][:3000]
    words = words[:n]
    out.write_text("\n".join(words) + "\n", encoding="utf-8")
    # held-out English words (NOT in the protection list) used to measure generalisation of code-mix protection
    out.with_name("english_heldout.txt").write_text("\n".join(held) + "\n", encoding="utf-8")
    return "wordfreq top_n_list('en')"


def main() -> None:
    cfg = load_config()
    set_seed(cfg["seed"])
    vc, P = cfg["vocab"], cfg["paths"]
    vdir = resolve(P["vocab_dir"])
    counter = V.count_words(resolve(P["interim_dir"]) / "train.txt")
    vocab = V.build_vocab(counter, vc["min_count"], vc["max_size"])
    V.write_tsv(vdir / "vocab.tsv", ["word", "count"], vocab)
    print(f"vocab: {len(vocab)} words (of {len(counter)} types); min_count={vc['min_count']}")

    rows = V.propose_variants(vocab, max_ed=vc["variant"]["max_edit_distance"])
    V.write_tsv(vdir / "variants.tsv", ["variant", "canonical", "count", "reviewed"],
                [(r["variant"], r["canonical"], r["count"], r["reviewed"]) for r in rows])
    rank = {w: i for i, (w, _) in enumerate(vocab)}
    top_n = vc["variant"]["review_top_n"]
    review = [(r["variant"], r["canonical"], r["count"], r["canonical_count"], r["edit_distance"], r["ratio"],
               "top%d" % top_n if rank[r["variant"]] < top_n or rank[r["canonical"]] < top_n else "other",
               "", "") for r in rows]
    review.sort(key=lambda x: (x[6] != "top%d" % top_n, -x[2]))
    V.write_tsv(vdir / "variants_review.tsv",
                ["variant", "canonical", "variant_count", "canonical_count", "edit_distance", "ratio",
                 "priority", "decision(approve/reject)", "notes"], review)
    print(f"variants: {len(rows)} DRAFT pairs, 0 reviewed. Review file: {vdir / 'variants_review.tsv'}")
    print("  to approve: set `decision` to approve in variants_review.tsv, then run scripts/apply_review.py")

    src = build_english(vc["english_size"], vdir / "english_common.txt")
    print(f"english_common.txt written from {src}")
    n = build_english_known(vc.get("english_known_size", 50000), vdir / "english_known.txt")
    print(f"english_known.txt: {n:,} words (loanword-rule guard)")


def build_english_known(n: int, out: Path) -> int:
    """Large English lexicon (wordfreq top n, a-z only). Not a protection list: it only stops the loanword rule from
    rewriting a real English word into another one (patent -> patient)."""
    from wordfreq import top_n_list
    words = [w for w in top_n_list("en", n) if w.isascii() and w.isalpha()]
    out.write_text("\n".join(words) + "\n", encoding="utf-8")
    return len(words)


if __name__ == "__main__":
    main()
