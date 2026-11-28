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
