import numpy as np

from src.engine import rerank
from src.engine.codemix import CodeMix
from src.engine.engine import Flags
from src.engine.rerank import Features, Weights
from src.engine.style import StyleProfile
from src.engine.suggest import Suggester


def test_correct_text_is_left_alone(engine):
    r = engine.correct("mein ghar ja raha hon")
    assert r["corrected"] == "mein ghar ja raha hon" and r["changes"] == []


def test_typo_is_corrected_with_confidence(engine):
    r = engine.correct("mein gharr ja raha hon")
    assert r["corrected"] == "mein ghar ja raha hon"
    assert r["changes"][0]["original"] == "gharr" and 0.5 < r["changes"][0]["confidence"] <= 1.0


def test_rare_known_word_needs_strong_evidence(engine):
    # 'ghr' is in the vocabulary (count 4 < rare_count) so it is a candidate for correction but under tau_known
    d = engine.decide("ghr", ["mein"])
    assert d.reason in ("corrected", "rare_known_kept")


def test_approved_variant_preserved(engine):
    assert engine.correct("tum kia kar rahay ho")["corrected"] == "tum kia kar rahay ho"


def test_variant_protection_flag(engine):
    engine.flags = Flags(use_variants=False)
    d = engine.decide("kia", ["tum"])
    assert d.reason != "approved_variant"


def test_english_preserved(engine):
    assert engine.correct("I am going ghar")["corrected"] == "I am going ghar"
    assert engine.decide("phone", []).reason == "english"
    engine.flags = Flags(use_codemix=False)
    assert engine.decide("phone", []).reason != "english"


def test_unknown_name_is_not_replaced(engine):
    assert engine.correct("mein Zxqwvbn ja raha hon")["corrected"] == "mein Zxqwvbn ja raha hon"


def test_ambiguous_word_kept_when_below_threshold(engine):
    engine.w.tau_unknown = 0.999999
    assert engine.correct("mein gharr ja")["corrected"] == "mein gharr ja"      # confidence below threshold -> keep
    engine.w.tau_unknown = 0.6


def test_confidence_threshold_is_monotonic(engine):
    n = []
    for tau in (0.3, 0.6, 0.9, 0.99, 0.99999):
        engine.w.tau_unknown = tau
        n.append(len(engine.correct("mein gharr ja raha hn kal")["changes"]))
    assert n == sorted(n, reverse=True)


def test_context_changes_ranking(engine):
    f_no = engine.features("bra", ["tum"])
    f_yes = engine.features("ghr", ["mein"])
    assert f_yes.ctx.shape == f_yes.char.shape and not np.allclose(f_yes.ctx, 0)
    engine.flags = Flags(use_context=False)
    assert np.allclose(engine.features("ghr", ["mein"]).ctx, 0)


def test_rerank_prefers_high_posterior_and_keeps_identity_when_unsure():
    f = Features(["xyz", "abc", "abd"], np.array([0.0, 2.0, 1.9]), np.zeros(3), np.zeros(3))
    w = Weights(tau_unknown=0.9)
    assert rerank.choose(f, w, known=False)[0] == "xyz"               # best candidate only ~0.46 posterior
    f2 = Features(["xyz", "abc"], np.array([0.0, 6.0]), np.zeros(2), np.zeros(2))
    out, conf = rerank.choose(f2, w, known=False)
    assert out == "abc" and conf > 0.99
    assert rerank.choose(f2, w, known=True, tau=1.01)[0] == "xyz"
    p = rerank.posterior(f2, w)
    assert abs(p.sum() - 1) < 1e-9


def test_style_profile_explicit_and_learned():
    groups = {"kia": "kya"}
    s = StyleProfile({"kya": "kia"}, groups)
    assert s.preferred("kya") == "kia" and s.preferred("ghar") == "ghar"
    s2 = StyleProfile(None, groups, min_uses=2)
    assert s2.preferred("kya") == "kya"
    s2.observe(["kia", "kia", "kya"])
    assert s2.preferred("kya") == "kia"


def test_style_changes_suggestion_and_correction(engine):
    sug = engine.suggest("tum", "k", 3, user_style={"kya": "kia"})
    assert sug and sug[0][0] == "kia"
    plain = engine.suggest("tum", "k", 3)
    assert plain[0][0] == "kya"
    engine.flags = Flags(use_style=False)
    assert engine.suggest("tum", "k", 3, user_style={"kya": "kia"})[0][0] == "kya"


def test_prefix_suggestions(engine):
    out = engine.suggest("mein kal", "aa", 3)
    assert out and all(w.startswith("aa") for w, _ in out)
    assert all(0 <= s <= 1 for _, s in out)
    assert engine.suggest("mein kal", "qqq", 3) == []


def test_codemix_rules():
    cm = CodeMix({"run", "phone", "play", "school"})
    assert cm.is_english("phone") and cm.is_english("running") and cm.is_english("schools")
    assert cm.is_english("attention")           # -tion pattern
    assert not cm.is_english("ghar") and not cm.is_english("qwzx")


def test_short_english_words_need_core_status_or_english_context():
    cm = CodeMix({"men", "he", "the", "phone", "run"})
    assert cm.is_english("the")                      # core function word
    assert not cm.is_english("men") and not cm.is_english("he", "mein")   # 'he'/'men' collide with Roman Urdu typos
    assert cm.is_english("men", "phone")             # English context => protected


def test_empty_and_odd_input(engine):
    assert engine.correct("")["corrected"] == ""
    assert engine.correct("   ")["changes"] == []
    assert engine.correct("123 !! ok")["corrected"] == "123 !! ok"


def test_two_letter_words_only_considered_when_enabled(engine):
    assert engine.decide("hn", ["mein"]).reason == "short_or_nonalpha"          # v1 default: tau_short > 1
    engine.w.tau_short = 0.5
    assert engine.needs_candidates("hn", ["mein"])[0]
    assert all(len(c) <= 3 for c in engine.features("hn", ["mein"]).candidates)  # edit distance 1 only
    assert engine.decide("ho", ["mein"]).reason == "known"                       # frequent 2-letter words stay


def test_abbreviation_rule_reopens_frequent_abbreviations(engine):
    assert engine.abbrev["ghr"] == 3000 / 4                                      # ghr is 'ghar' minus one letter
    engine.w.rare_count = 3                                                      # make 'ghr' count as frequent
    assert engine.decide("ghr", ["mein"]).reason == "known"
    engine.w.abbrev_ratio = 100.0
    assert engine.needs_candidates("ghr", ["mein"])[0]
    engine.w.abbrev_ratio = 1000.0                                               # ratio 750 is below the bar
    assert not engine.needs_candidates("ghr", ["mein"])[0]


def test_dropped_letters_feature():
    assert rerank.is_subsequence("krna", "karna") and not rerank.is_subsequence("karna", "krna")
    f = Features(["krna", "karna", "kirana"], np.zeros(3), np.zeros(3), np.zeros(3), ins=np.array([0.0, 1.0, 1.0]))
    assert np.allclose(rerank.posterior(f, Weights(ins=0.0)), 1 / 3)
    p = rerank.posterior(f, Weights(ins=1.0))
    assert p[1] > p[0] and np.isclose(p[1], p[2])


def test_engine_features_mark_dropped_letter_candidates(engine):
    f = engine.features("ghr", ["mein"])
    assert f.ins[0] == 0.0 and f.ins[f.candidates.index("ghar")] == 1.0


def test_context_pair_rule_uses_lm_margin_and_respects_style(engine):
    engine.pairs = {"ghr": "ghar", "kia": "kya"}
    assert engine.decide("ghr", ["tum"]).reason != "context_pair"               # rule off by default (pair_margin 0)
    engine.w.pair_margin = 8.0
    # stub LM: margin log(3001/5) ~ 6.4, plus log(20) after 'mein'
    assert engine.pair_margin("ghr", ["tum"]) < 8.0 < engine.pair_margin("ghr", ["mein"])
    d = engine.decide("ghr", ["mein"])
    assert (d.output, d.reason) == ("ghar", "context_pair")
    assert engine.decide("ghr", ["tum"]).reason != "context_pair"
    st = StyleProfile({"ghar": "ghr"}, {"ghr": "ghar"})
    assert engine.decide("ghr", ["mein"], st).reason != "context_pair"         # user prefers the typed form
    engine.w.pair_margin = 0.1
    assert engine.decide("kia", ["mein"]).output == "kia"                      # approved variants are never rewritten


def test_correction_metrics_split_real_word_typos():
    from src.eval import metrics as M
    rows = [("ka", "kar", "ka"), ("ghr", "ghar", "ghar"), ("tm", "tum", "tum"), ("hai", "hai", "hai")]
    m = M.correction_metrics(rows, real_word=lambda w: w in {"ka", "hai"})
    assert m["accuracy"] == 2 / 3
    assert (m["accuracy_realword"], m["n_realword_typos"]) == (0.0, 1)
    assert (m["accuracy_nonword"], m["n_nonword_typos"]) == (1.0, 2)
    assert "accuracy_nonword" not in M.correction_metrics(rows)
