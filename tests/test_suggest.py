"""Suggester: per-bucket N-gram blend, recent-words cache, and the validation tuning table."""
import numpy as np

from src.engine import tune_suggest as T
from src.engine.suggest import Suggester, blend_bucket
from src.eval import metrics as M
from src.models.ngram import NGramModel

from conftest import StubLM

SENTS = ["mein ghar ja raha hon", "mein ghar ja raha hon", "mein kal aaunga", "tum kya kar rahay ho",
         "mein kal jaunga", "mein kal aaunga"]


def _ngram(vocab):
    return NGramModel(vocab).fit(SENTS)


def test_context_counts_and_buckets(tiny_vocab):
    ng = _ngram(tiny_vocab)
    tri, bi = ng.context_counts(["mein", "kal"])
    assert tri == 3 and bi == 3
    assert ng.context_counts(["acha", "bara"]) == (0, 0)
    assert blend_bucket(ng, ["mein", "kal"]) == "c2_tri_lo"
    assert blend_bucket(ng, ["x", "y", "z", "mein", "kal"]) == "c3_tri_lo"   # previous words capped at 3
    assert blend_bucket(ng, ["acha", "bara"]) == "c2_uni"
    assert blend_bucket(ng, ["acha", "kal"]) == "c2_bi"


def test_bucket_alpha_overrides_global(tiny_vocab):
    ng = _ngram(tiny_vocab)
    lm = StubLM(tiny_vocab)
    s = Suggester(lm, ng, 0.0, alpha_by_bucket={"c2_tri_lo": 1.0})
    assert s.alpha_for(["mein", "kal"]) == 1.0
    assert s.alpha_for(["acha", "bara"]) == 0.0
    assert s.uses_ngram
    # alpha 1 = pure N-gram: 'aaunga' (2 of 3 continuations of 'mein kal') ranks first
    assert s.suggest(["mein", "kal"], "", 1)[0][0] == "aaunga"
    np.testing.assert_allclose(s.probs(["acha", "bara"]), Suggester(lm).probs(["acha", "bara"]))


def test_cache_boosts_words_already_typed(tiny_vocab):
    lm = StubLM(tiny_vocab)
    plain = Suggester(lm)
    cached = Suggester(lm, cache={"weight": 0.5, "decay": 1.0})
    ctx = ["bura", "zzzz"]  # only "bura" is a known previous word
    assert "bura" not in [w for w, _ in plain.suggest(ctx, "", 3)]
    assert cached.suggest(ctx, "", 1)[0][0] == "bura"
    assert cached.suggest(ctx, "b", 1)[0][0] == "bura"      # prefix completion sees the cache too
    assert abs(cached.probs(ctx).sum() - 1.0) < 1e-6
    np.testing.assert_allclose(cached.probs([]), plain.probs([]))          # empty text: cache off
    np.testing.assert_allclose(cached.probs(["zzzz"]), plain.probs(["zzzz"]))  # unknown words are not cached
    q = Suggester(lm, cache={"weight": 0.5, "decay": 0.5}).cache_dist(["bura", "acha"])
    assert q[tiny_vocab.stoi["acha"]] == 2 * q[tiny_vocab.stoi["bura"]]   # older words decay
    assert Suggester(lm, cache={"weight": 0.0, "decay": 1.0}).cache is None


def test_table_ranks_match_real_suggester(tiny_vocab):
    ng = _ngram(tiny_vocab)
    lm = StubLM(tiny_vocab)
    sents = SENTS + ["tum ghar ja raha ho", "mein kal ghar ja raha hon"]
    tab = T.build_table(lm, ng, sents, prefix_lengths=(0, 1), topn=5, C=24, log=lambda s: None)
    by_bucket = {b: 0.7 for b in tab.buckets[:2]}
    cache = {"weight": 0.2, "decay": 0.9}
    m = T.metrics(tab, T.ranks(tab, T.row_alphas(tab, 0.3, by_bucket), cache["weight"], cache["decay"]))
    sug = Suggester(lm, ng, 0.3, alpha_by_bucket=by_bucket, cache=cache)
    from src.eval import run_eval as R
    ex = R.nextword_examples(sents, set(tiny_vocab.itos[3:]))
    pred = lambda c, k, p: [w for w, _ in sug.suggest(c, p, k)]  # noqa: E731
    real = {**R.eval_nextword(pred, ex, (1, 3)), **R.eval_prefix(pred, ex, (1,))}
    for k in ("top1", "top3", "prefix1_top3"):
        assert abs(m[k] - real[k]) < 1e-9, (k, m[k], real[k])


def test_tuning_returns_valid_settings(tiny_vocab):
    ng = _ngram(tiny_vocab)
    tab = T.build_table(StubLM(tiny_vocab), ng, SENTS, topn=5, C=24, log=lambda s: None)
    alpha, by_bucket, rep = T.tune_blend(tab, min_bucket=1, log=lambda s: None)
    assert alpha in T.ALPHAS and all(a in T.ALPHAS for a in by_bucket.values())
    best_cache, grid = T.tune_cache(tab, T.row_alphas(tab, alpha, by_bucket), log=lambda s: None)
    assert (0.0, 1.0) in grid and best_cache["weight"] in T.CACHE_WEIGHTS
    # per-bucket weights never do worse than the global weight on the table they were tuned on
    glob = T.objective(T.metrics(tab, T.ranks(tab, np.full(len(tab.L), alpha))))
    per = T.objective(T.metrics(tab, T.ranks(tab, T.row_alphas(tab, alpha, by_bucket))))
    assert per >= glob - 1e-12


def test_keystroke_savings_passes_whole_sentence_context():
    seen = []

    def suggest(ctx, prefix, k):
        seen.append(list(ctx))
        return []
    M.keystroke_savings(["a b c d e f"], suggest, 3)
    assert ["a", "b", "c", "d", "e"] in seen
