"""v4 short-word / truncation options: aspirate detection, short-word pair builder, threshold selection."""
import numpy as np

from src.data.typos import make_short_pairs
from src.engine.engine import restores_aspirate
from src.engine.rerank import Features, Weights, choose, threshold


def test_restores_aspirate():
    assert restores_aspirate("gar", "ghar")
    assert restores_aspirate("kana", "khana")
    assert not restores_aspirate("gar", "agar")     # inserted letter is not h
    assert not restores_aspirate("ar", "har")       # h not after a consonant
    assert not restores_aspirate("gar", "garh")     # h after r, not an aspirable consonant


def test_make_short_pairs_only_two_letter_targets():
    sents = ["main ne usko ki kitab di", "us ka ghar ko dekho"] * 50
    rows = make_short_pairs(sents, {"ne", "ki", "ka", "ko"}, 40, seed=1)
    assert rows and len(rows) <= 40
    for noisy, clean, t, prev in rows:
        assert clean in {"ne", "ki", "ka", "ko"} and noisy != clean and noisy not in {"ne", "ki", "ka", "ko"}
        assert t != "delete" and len(noisy) >= 2
        assert len(prev.split()) <= 4


def test_tau_abbrev_defaults_to_tau_known():
    w = Weights(tau_known=0.999)
    assert threshold(w, known=True, abbrev=True) == 0.999
    w = Weights(tau_known=0.999, tau_abbrev=0.5)
    assert threshold(w, known=True, abbrev=True) == 0.5
    assert threshold(w, known=True, abbrev=False) == 0.999


def _feat(ctx_gain):
    # identity "baa" vs candidate "baad": candidate posterior ~0.9
    return Features(["baa", "baad"], np.array([0.0, 2.2]), np.zeros(2), np.array([-10.0, -10.0 + ctx_gain]),
                    None, np.zeros(2))


def test_tau_abbrev_needs_context_margin():
    w = Weights(ctx=0.0, tau_known=0.999, tau_abbrev=0.5, abbrev_margin=8.0)
    assert choose(_feat(9.0), w, known=True, abbrev=True)[0] == "baad"
    assert choose(_feat(2.0), w, known=True, abbrev=True)[0] == "baa"   # LM does not support it: tau_known applies
    assert choose(_feat(9.0), w, known=True, abbrev=False)[0] == "baa"


def test_fw_bonus_off_by_default():
    f = Features(["kix", "kis", "ki"], np.array([0.0, 13.4, 4.3]), np.zeros(3), np.array([-14.0, -9.0, -2.5]),
                 None, np.zeros(3), np.array([0.0, 0.0, 1.0]), np.zeros(3))
    assert choose(f, Weights(ctx=1.0, tau_unknown=0.5), known=False)[0] == "kis"
    assert choose(f, Weights(ctx=1.0, tau_unknown=0.5, fw=4.0), known=False)[0] == "ki"


def test_learn_fit_prefers_feature_that_marks_the_clean_word():
    from src.engine.learn import LEARNED, fit
    from src.engine.rerank import EXTRA
    rng = np.random.default_rng(0)
    rows = []
    for _ in range(200):
        k = 4
        ed = np.zeros((k, len(EXTRA)))
        j = int(rng.integers(1, k))
        ed[j, EXTRA.index("ed1")] = 1.0          # the clean word is always the edit-distance-1 candidate
        f = Features([f"w{i}" for i in range(k)], rng.normal(size=k), np.zeros(k), np.zeros(k), None,
                     np.zeros(k), np.zeros(k), np.zeros(k), ed)
        rows.append((f"w{j}", f))
    w = fit(rows, l2=1e-3)
    assert set(w) == set(LEARNED) and w["ed1"] > 1.0
