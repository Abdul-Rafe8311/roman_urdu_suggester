import collections

from src.data import split, typos, vocab


def write(p, lines):
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_clean_split_counts_every_filter(tmp_path):
    f = tmp_path / "a.txt"
    write(f, ["mein ghar ja raha hon", "", "mein ghar ja raha hon", "یہ اردو ہے ہے ہے", "ok", "bad!chars here now ok"])
    stats = {}
    out = split.clean_split(f, 2, stats)
    assert out == ["mein ghar ja raha hon"]
    s = stats["a.txt"]
    assert s["empty"] == 1 and s["duplicate"] == 1 and s["urdu_script"] == 1 and s["too_short"] == 1
    assert s["invalid_chars"] == 1 and s["kept"] == 1


def test_remove_overlap_and_no_raw_modification(tmp_path):
    f = tmp_path / "raw.txt"
    write(f, ["a b c d", "e f g h"])
    before = f.read_bytes()
    split.clean_split(f, 2, {})
    assert f.read_bytes() == before
    kept, n = split.remove_overlap(["a b c d", "x y z w"], {"a b c d"})
    assert kept == ["x y z w"] and n == 1


def test_trigram_coverage_flags_near_copies():
    cov = split.trigram_coverage(["a b c d e", "q r s t u"], ["a b c d e", "zz yy xx ww"])
    assert cov[0] == 1.0 and cov[1] == 0.0


def test_vocab_min_count_and_order():
    c = collections.Counter({"a": 10, "b": 5, "c": 2, "d": 3})
    v = vocab.build_vocab(c, 3, 10)
    assert v == [("a", 10), ("b", 5), ("d", 3)]
    assert vocab.build_vocab(c, 3, 2) == [("a", 10), ("b", 5)]


def test_variant_map_conservative_and_unreviewed(tmp_path):
    v = [("kya", 1000), ("kia", 100), ("ke", 5000), ("ki", 4000), ("ko", 3000), ("hai", 2000)]
    rows = vocab.propose_variants(v)
    pairs = {(r["variant"], r["canonical"]) for r in rows}
    assert ("kia", "kya") not in pairs  # 3-letter words are below min_len=4: never grouped automatically
    assert not any(r["variant"] in ("ke", "ki", "ko") for r in rows)   # short function words never merged
    assert all(r["reviewed"] == 0 for r in rows)
    longer = vocab.propose_variants([("achha", 1000), ("acha", 100), ("bara", 900), ("zameen", 500)])
    assert ("acha", "achha") in {(r["variant"], r["canonical"]) for r in longer}


def test_only_reviewed_variants_are_trusted(tmp_path):
    p = tmp_path / "variants.tsv"
    p.write_text("variant\tcanonical\tcount\treviewed\nacha\tachha\t10\t1\nkia\tkya\t5\t0\n")
    assert vocab.load_variants(p) == {"acha": "achha"}
    assert set(vocab.load_variants(p, trusted_only=False)) == {"acha", "kia"}


def test_typo_generation_properties():
    import random
    rng = random.Random(0)
    probs = {t: 1.0 for t in typos.ERROR_TYPES}
    assert typos.corrupt_word("ab", rng, probs) is None
    from src.models.edit_corrector import osa_distance
    for _ in range(300):
        res = typos.corrupt_word("zindagi", rng, probs)
        assert res is not None
        noisy, kind = res
        assert noisy != "zindagi" and kind in typos.ERROR_TYPES and osa_distance(noisy, "zindagi", 5) <= 3


def test_make_pairs_unchanged_share_and_source_restriction():
    sents = ["mein ghar ja raha hon", "tum kal aaunga ho kya"] * 50
    vset = {"mein", "ghar", "ja", "raha", "hon", "tum", "kal", "aaunga", "ho", "kya"}
    probs = {t: 1.0 for t in typos.ERROR_TYPES}
    rows = typos.make_pairs(sents, 400, vset, probs, 0.15, seed=1, per_sentence=2)
    assert len(rows) == 400
    share = sum(r[2] == "none" for r in rows) / len(rows)
    assert 0.05 < share < 0.3
    assert all(r[1] in vset for r in rows)          # targets only from the supplied split's vocabulary
    assert rows == typos.make_pairs(sents, 400, vset, probs, 0.15, seed=1, per_sentence=2)  # reproducible
    assert rows != typos.make_pairs(sents, 400, vset, probs, 0.15, seed=2, per_sentence=2)


def test_variant_test_expected_keep():
    rows = typos.make_variant_test(["tum kia kar rahay ho"], {"rahay": "rahe"}, {"kia", "rahay"}, 10, 0)
    assert rows and all(r[3] == "keep" for r in rows)
