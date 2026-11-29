"""Correction fixes: extra correction dictionary, dropped-vowel short forms, `k` readings, variant-aware scoring."""
import numpy as np
import pytest

from src.engine import rerank
from src.engine.dictionary import load_extra_words
from src.engine.rerank import Features, Weights
from src.eval.variant_scoring import VariantScorer, spelling_key


# ---------------------------------------------------------------- 1. extra correction dictionary
def test_load_extra_words_sources_and_filters(tmp_path):
    (tmp_path / "english_common.txt").write_text("kitchen\nphone\nit\nghar\n")
    chat = tmp_path / "chat_train.txt"
    chat.write_text("bhej do yaar\nchai pi lo bhej\n")
    vocab = {"ghar", "do", "lo"}
    assert load_extra_words(None, tmp_path, chat, vocab) == {}
    both = load_extra_words({"sources": ["english", "chat"], "count": 7}, tmp_path, chat, vocab)
    assert both == {w: 7 for w in ("bhej", "chai", "kitchen", "phone", "yaar")}   # no vocab words, none under 3 letters
    assert set(load_extra_words({"sources": ["chat"], "chat_min_count": 2}, tmp_path, chat, vocab)) == {"bhej"}
    with pytest.raises(ValueError):
        load_extra_words({"sources": ["test_set"]}, tmp_path, chat, vocab)


def test_extra_words_become_candidates_without_touching_the_lm_vocab(engine):
    assert engine.correct_word("chachaa", ["mein"]) != "chacha"   # not a candidate yet
    n_lm = len(engine.vocab.itos)
    engine.configure_dictionary({"chacha": 50, "ghar": 99}, extra_ctx=-5.0, max_cands=30)
    assert engine.extra == {"chacha"} and engine.freq["ghar"] == 3000   # vocab words keep their real counts
    assert len(engine.vocab.itos) == n_lm and engine.max_cands == 30 and engine.extra_ctx == -5.0
    f = engine.features("chachaa", ["mein"])
    assert "chacha" in f.candidates and f.ctx[f.candidates.index("chacha")] == -5.0
    engine.configure_dictionary({})   # back to the plain vocabulary
    assert "chacha" not in engine.freq and engine.max_cands == 15


# ---------------------------------------------------------------- 2a. dropped-vowel short forms
def test_restores_vowels():
    assert rerank.restores_vowels("krna", "karna") and rerank.restores_vowels("chcha", "chacha")
    assert rerank.restores_vowels("bht", "bohat")
    assert not rerank.restores_vowels("baa", "baad")      # a consonant was restored: still needs LM support
    assert not rerank.restores_vowels("krna", "krna") and not rerank.restores_vowels("karna", "krna")


def _abbrev_features():
    # identity krna vs karna: posterior of karna ~0.82, and no LM context support (equal ctx)
    return Features(["krna", "karna"], np.array([0.0, 1.5]), np.zeros(2), np.zeros(2))


def test_tau_abbrev_weak_relaxes_only_dropped_vowel_truncations():
    base = dict(tau_known=0.9, tau_abbrev=0.5, abbrev_margin=6.0)
    f = _abbrev_features()
    assert rerank.choose(f, Weights(**base), known=True, abbrev=True)[0] == "krna"          # old rule: tau_known
    assert rerank.choose(f, Weights(**base, tau_abbrev_weak=0.7), known=True, abbrev=True)[0] == "karna"
    g = Features(["baa", "baad"], np.array([0.0, 1.5]), np.zeros(2), np.zeros(2))           # consonant restored
    assert rerank.choose(g, Weights(**base, tau_abbrev_weak=0.7), known=True, abbrev=True)[0] == "baa"


# ---------------------------------------------------------------- 2b. `k` is offered, never applied
def test_short_form_readings_are_suggested_not_applied(engine):
    engine.short_forms = {"k": ["kar", "ka"]}
    engine.configure_dictionary({})   # rebuild keeps short_forms
    r = engine.correct("tum k ghar")
    assert r["corrected"] == "tum k ghar" and r["changes"] == []
    (s,) = r["suggestions"]
    assert s["index"] == 1 and s["original"] == "k" and [o["word"] for o in s["options"]][0] == "kar"
    assert abs(sum(o["probability"] for o in s["options"]) - 1) < 1e-3
    assert engine.correct("tum ghar")["suggestions"] == []


# ---------------------------------------------------------------- 4. variant-aware scoring
def test_spelling_key():
    assert spelling_key("jahaan") == spelling_key("jahan") and spelling_key("apkee") == spelling_key("apki")
    assert spelling_key("apkee") != spelling_key("apke")       # long i (feminine) is not e (masculine)
    assert spelling_key("mujhy") == spelling_key("mujhe") == spelling_key("mujhay")
    assert spelling_key("tayyar") == spelling_key("tayar")
    assert spelling_key("bhai") != spelling_key("bhe") and spelling_key("gaya") != spelling_key("gaye")


def test_variant_scorer_needs_a_real_spelling():
    vs = VariantScorer({"khilaf": 9000, "jahaan": 300, "khilaaff": 1, "kam": 50000, "mujhe": 90000}, {"puranay"})
    assert vs.equal("jhaan", "jahan", "jahaan")        # corrected to the dictionary spelling
    assert vs.equal("khilaf", "khilaaf", "khilaf")     # kept an established spelling
    assert not vs.equal("khilaaff", "khilaf", "khilaaff")   # an uncorrected typo is never credited
    assert not vs.equal("kam", "kaam", "kam")          # short minimal pair: different words
    assert vs.equal("mjhy", "mujhy", "mujhe")          # chat ending -y = -e, any length
    assert vs.equal("prany", "purany", "puranay")   # lexicon-only word (no count) is fine when the engine chose it
    assert not vs.equal("ghr", "ghar", "gar")
    r = vs.accuracy([("jhaan", "jahan", "jahaan"), ("ghr", "ghar", "ghar"), ("x", "y", "z"), ("ok", "ok", "ok")])
    assert r["accuracy"] == pytest.approx(1 / 3) and r["accuracy_variant_aware"] == pytest.approx(2 / 3)
    assert r["variant_credited"] == 1


# ---------------------------------------------------------------- 2c. next-word evidence for short forms
def test_right_context_counts_roundtrip_and_backoff(tmp_path):
    from src.engine import short_forms as S
    txt = tmp_path / "train.txt"
    txt.write_text("ali ka ghar hai\nus ka ghar hai\nus ke ghar mein\nun ke ghar mein\nwo ke ghar se\n"
                   "ali ki kitaab\nki\nus ka kaam\nis ka naam\n")
    c = S.count_right([txt], {"ka", "ki", "ke"})
    assert c[("ka", "ghar", "")] == 2 and c[("ke", "ghar", "mein")] == 2 and c[("ki", "kitaab", S.END)] == 1
    assert c[("ki", S.TOTAL, "")] == 1   # the sentence-final "ki" has no next word
    S.save(tmp_path / S.FILE_NAME, c, min_pair_count=1)
    rc = S.RightContext.load(tmp_path / S.FILE_NAME)
    opts = ["ka", "ki", "ke"]
    one = rc.log_ratio(opts, "ghar", None, mu=1.0, mu2=0.0)   # next word only: 3 of 3 ke precede ghar, 2 of 4 ka
    assert one.index(max(one)) == 2
    hai = rc.log_ratio(opts, "ghar", "hai", mu=1.0, mu2=1.0)          # "ghar hai": nominative ka
    mein = rc.log_ratio(opts, "ghar", "mein", mu=1.0, mu2=1.0)        # "ghar mein": oblique ke
    assert hai.index(max(hai)) == 0 and mein.index(max(mein)) == 2
    assert rc.log_ratio(opts, "unseen", None, 1.0, 1.0) is None       # no evidence: right context skipped
    assert S.RightContext.load(tmp_path / "missing.tsv") is None


def test_next_word_reorders_short_form_readings(engine):
    from src.engine.short_forms import TOTAL, RightContext
    engine.short_forms = {"k": ["kar", "kal"]}
    left = [o["word"] for o in engine.correct("tum k ghar")["suggestions"][0]["options"]]
    assert left[0] == "kar"                      # previous words only: the more frequent reading
    engine.short_next = RightContext({("kal", TOTAL, ""): 60, ("kar", TOTAL, ""): 900,
                                      ("kal", "ghar", ""): 50, ("kar", "ghar", ""): 1})
    engine.short_beta, engine.short_mu, engine.short_mu2 = 1.0, 10.0, 0.0
    r = engine.correct("tum k ghar")
    assert r["corrected"] == "tum k ghar" and r["changes"] == []          # still never applied
    assert r["suggestions"][0]["options"][0]["word"] == "kal"
    assert engine.correct("tum k")["suggestions"][0]["options"][0]["word"] == "kar"   # no next word: as before


# ---------------------------------------------------------------- 3. chat skeleton spellings: suggest, don't correct
def test_splits_clusters():
    assert rerank.splits_clusters("krna", "karna") and rerank.splits_clusters("bht", "bohat")
    assert rerank.splits_clusters("agr", "agar")
    assert not rerank.splits_clusters("bat", "baat")     # vowel lengthening: a typo or a valid variant
    assert not rerank.splits_clusters("rah", "raha")     # dropped final vowel
    assert not rerank.splits_clusters("krna", "karnaa")


def test_short_spelling_is_kept_and_its_full_spelling_suggested(tiny_vocab):
    from conftest import StubLM, StubScorer
    from src.engine.engine import Engine, Flags
    from src.engine.tune import handled
    from src.utils.text import Vocab
    rows = [("karna", 5000), ("krna", 300), ("mein", 4000), ("ghar", 3000)]
    v = Vocab([w for w, _ in rows], [n for _, n in rows])
    eng = Engine(rows, v, StubLM(v), StubScorer(), set(), {}, {}, Weights(tau_unknown=0.2, tau_known=0.9,
                 rare_count=1000, abbrev_ratio=5.0), flags=Flags())
    eng.set_short_spellings(min_count=100, ratio=5.0)
    assert eng.short_spellings == {"krna": ["karna"]}
    r = eng.correct("mein krna")
    assert r["corrected"] == "mein krna" and r["changes"] == []
    assert r["suggestions"] == [{"index": 1, "original": "krna", "options": [{"word": "karna", "probability": 1.0}]}]
    assert eng.decide("krna", ["mein"]).reason == "short_spelling"
    assert handled(eng, "krna", "karna", "krna") and not handled(eng, "krna", "kerna", "krna")
    eng.set_short_spellings(0)
    assert eng.short_spellings == {} and eng.decide("krna", ["mein"]).reason != "short_spelling"
    eng.set_short_spellings(min_count=500, ratio=5.0)   # krna is too rare to count as an established spelling
    assert eng.short_spellings == {}


def test_tau_extra_guards_corrections_into_extra_words():
    f = Features(["kitchn", "kitchen"], np.array([0.0, 1.5]), np.zeros(2), np.zeros(2),
                 is_extra=np.array([False, True]))
    w = Weights(tau_unknown=0.2)
    assert rerank.choose(f, w, known=False)[0] == "kitchen"                      # posterior ~0.82
    assert rerank.choose(f, Weights(tau_unknown=0.2, tau_extra=0.9), known=False)[0] == "kitchn"


def test_heldout_typo_rows_are_seeded_and_exclude_words():
    from src.engine.dictionary import heldout_typo_rows
    words = {f"word{c}x{c}" for c in "abcdefghijklmnop"} | {"kitchen", "bhejna"}
    probs = {"delete": 1.0, "swap": 1.0}
    a = heldout_typo_rows(words, {"kitchen"}, 0.5, 7, probs, {"bhejna": ["mujhe", "notes"]}, [["yaar"]])
    assert a == heldout_typo_rows(words, {"kitchen"}, 0.5, 7, probs, {"bhejna": ["mujhe", "notes"]}, [["yaar"]])
    assert 0 < len(a) <= 8 and all(c != "kitchen" and n != c for n, c, _ in a)
    assert all(p == ("mujhe notes" if c == "bhejna" else "yaar") for _, c, p in a)


def test_rarer_kept_skeleton_gets_a_suggestion_without_changing_the_correction(tiny_vocab):
    from conftest import StubLM, StubScorer
    from src.engine.engine import Engine, Flags
    from src.utils.text import Vocab
    rows = [("bohat", 9000), ("bht", 40), ("acha", 4000)]
    v = Vocab([w for w, _ in rows], [n for _, n in rows])
    eng = Engine(rows, v, StubLM(v), StubScorer(), set(), {}, {}, Weights(tau_unknown=0.2, tau_known=0.999,
                 rare_count=1000), flags=Flags())
    before = eng.correct("bht acha")
    assert before["corrected"] == "bht acha" and before["suggestions"] == []    # rule off: nothing offered
    eng.set_short_spellings(min_count=200, ratio=20.0)                       # bht (40) is below min_count
    assert "bht" not in eng.short_spellings
    r = eng.correct("bht acha")
    assert r["corrected"] == before["corrected"] and r["changes"] == before["changes"]
    assert r["suggestions"][0]["original"] == "bht" and r["suggestions"][0]["options"][0]["word"] == "bohat"


# ---------------------------------------------------------------- 4. chat-skeleton bonus (bhot -> bohot, not bhoot)
def _bhot_features():
    # candidates: identity, bhoot (lengthening rival), bohot (skeleton fill), bhi (short word with a high LM score)
    return Features(["bhot", "bhoot", "bohot", "bhi"], np.array([0.0, 2.0, 1.5, -3.0]), np.zeros(4),
                    np.array([-14.0, -9.9, -9.6, -5.0]), skel=np.array([0.0, 0.0, 1.0, 0.0]))


def test_skeleton_bonus_needs_context_support_against_its_rival():
    f = _bhot_features()
    base = Weights(char=1.0, freq=0.0, ctx=1.0, tau_unknown=0.2)
    assert rerank.choose(f, base, known=False)[0] == "bhoot"                       # off: the rival wins
    on = Weights(char=1.0, freq=0.0, ctx=1.0, tau_unknown=0.2, skel=0.5, skel_margin=0.0)
    assert rerank.choose(f, on, known=False)[0] == "bohot"
    # the rival is bhoot (best non-skeleton score), not bhi (best LM score): support = -9.6 - (-9.9) = 0.3
    assert rerank.skeleton_support(f, 0.0, f.char + f.ctx).tolist() == [0.0, 0.0, 1.0, 0.0]
    assert rerank.skeleton_support(f, 0.5, f.char + f.ctx).tolist() == [0.0, 0.0, 0.0, 0.0]   # not enough support
    strict = Weights(char=1.0, freq=0.0, ctx=1.0, tau_unknown=0.2, skel=0.5, skel_margin=0.5)
    assert rerank.choose(f, strict, known=False)[0] == "bhoot"
    p_off = rerank.posterior(f, on, use_ctx=False)
    assert np.allclose(p_off, rerank.posterior(f, base, use_ctx=False))


def test_engine_marks_skeleton_candidates(engine):
    f = engine.features("ghr", ["mein"])
    assert f.skel is not None and f.skel[0] == 0.0
    assert all(f.skel[i] == (1.0 if rerank.splits_clusters("ghr", c) else 0.0) for i, c in enumerate(f.candidates) if i)
    assert f.skel[f.candidates.index("ghar")] == 1.0


# ---------------------------------------------------------------- 5. correct words are not changed into another form
def test_other_form():
    assert rerank.other_form("mehnga", "mehngay") and rerank.other_form("mehnga", "mehngi")
    assert rerank.other_form("aitbar", "aitbaar") and rerank.other_form("bhej", "bheja")
    assert not rerank.other_form("ghr", "ghar") and not rerank.other_form("amad", "ahmad")
    assert not rerank.other_form("mehnga", "mehnga")


def test_valid_form_guards(engine):
    engine.configure_dictionary({"gharon": 50})
    engine.protected_extra = {"gharon"}
    assert engine.decide("gharon", ["mein"]).reason == "dictionary_word"     # protected extra word typed exactly
    engine.protected_extra = set()
    engine.extra_forms = True
    assert engine.guards_form("gharon", "ghar")          # extra word -> another form of it: guarded
    assert not engine.guards_form("gharon", "kar")       # a different word is not guarded
    engine.extra_forms, engine.valid_form_min = False, 1000
    assert engine.guards_form("raha", "rahay")           # raha (2000) >= 1000 and rahay is another form
    assert not engine.guards_form("rahay", "raha")       # rahay (900) is below min_count


def test_distrusted_extra_context_does_not_lower_the_threshold():
    # posterior of mehngay ~0.85: between tau_rare_ctx (0.8) and tau_known (0.9)
    f = Features(["mehnga", "mehngay"], np.array([0.0, 1.2]), np.zeros(2), np.array([-14.0, -8.9]),
                 is_extra=np.array([True, False]))
    w = dict(ctx=0.1, tau_known=0.9, tau_rare_ctx=0.8, rare_margin=4.0)
    assert rerank.choose(f, Weights(**w), known=True)[0] == "mehngay"             # fake 5-nat margin unlocks 0.8
    assert rerank.choose(f, Weights(**w, distrust_extra_ctx=1.0), known=True)[0] == "mehnga"


# ---------------------------------------------------------------- synthetic set: stable train / val split
def test_stable_split_keeps_previous_sides_and_hashes_new_sentences():
    import sys
    sys.path.insert(0, "scripts")
    from build_synthetic import stable_split
    previous = {"train": ["ghar chalo", "khana kha lo", "purani baat"], "val": ["kal milte hain"]}
    lines = ["ghar chalo", "khana kha lo", "kal milte hain"] + [f"naya jumla number {i}" for i in range(400)]
    parts = stable_split(lines, previous, 0.05)
    assert parts["train"][:2] == ["ghar chalo", "khana kha lo"] and parts["val"][0] == "kal milte hain"
    assert "purani baat" not in parts["train"]                         # no longer kept: dropped
    assert set(parts["train"]) | set(parts["val"]) == set(lines) and not set(parts["train"]) & set(parts["val"])
    assert 5 <= len(parts["val"]) - 1 <= 45                            # ~5% of the 400 new sentences
    assert stable_split(lines, previous, 0.05) == parts                # deterministic
    again = stable_split(lines, parts, 0.05)                           # rebuilding keeps every side
    assert again == parts
