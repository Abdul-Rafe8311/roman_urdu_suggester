"""Shared evaluation of the full engine (used by scripts/evaluate.py and src/eval/ablation.py)."""
from __future__ import annotations

import math
import random
from pathlib import Path

from src.data.typos import corrupt_word, make_short_pairs
from src.engine.engine import Engine
from src.eval import metrics as M
from src.eval import run_eval as R
from src.eval.variant_scoring import VariantScorer
from src.seed import resolve


def load_eval_data(cfg: dict) -> dict:
    P, E = cfg["paths"], cfg["eval"]
    proc, interim, vdir = resolve(P["processed_dir"]), resolve(P["interim_dir"]), resolve(P["vocab_dir"])
    n = E.get("typo_rows", 20000)
    d = {
        "typo": R.read_typo_rows(proc / "typo_test.tsv")[:n],
        "variant": R.read_variant_rows(proc / "variant_test.tsv"),
        "english_heldout": R.read_lines(vdir / "english_heldout.txt"),
        "english_common": R.read_lines(vdir / "english_common.txt"),
        "sentences": M.sample(R.read_lines(interim / "test.txt"), E["test_sentences"], cfg["seed"]),
        "test_all": R.read_lines(interim / "test.txt"),
        "sentences_low": M.sample(R.read_lines(interim / "test_lowoverlap.txt"), E["test_sentences"], cfg["seed"]),
    }
    return d


SHORT_TEST_ROWS = 2000


def short_rows(eng: Engine, sentences: list[str], seed: int) -> list[tuple[str, str, str, str]]:
    """2-letter function-word typos (kix -> ki) built from test sentences; typo_test.tsv has none (see typos.py).
    The seed differs from the validation set's (tune_engine.py uses cfg seed on val.txt)."""
    return make_short_pairs(sentences, eng.function_words, SHORT_TEST_ROWS, seed + 1)


def contexts(sentences: list[str], n: int, seed: int) -> list[list[str]]:
    rng = random.Random(seed)
    out = []
    for s in rng.sample(sentences, min(n, len(sentences))):
        w = s.split()
        out.append(w[: rng.randint(1, min(4, len(w)))])
    return out


def style_rows(variant_rows, seed: int, probs: dict[str, float], n: int = 500):
    """(noisy typo of a variant form v, v, canonical c, prev). A user who writes v (style {c: v}) expects v back."""
    rng = random.Random(seed)
    rows = []
    for v, c, prev in variant_rows:
        if v != c:
            r = corrupt_word(v, rng, probs)
            if r:
                rows.append((r[0], v, c, prev))
    return rows[:n]


def oov_tokens(sentences: list[str], vocab: set[str], n: int, seed: int):
    toks = []
    for s in sentences:
        w = s.split()
        for i, x in enumerate(w):
            if x not in vocab and x.isalpha() and len(x) >= 3:
                toks.append((x, w[max(0, i - 4):i]))
    return random.Random(seed).sample(toks, min(n, len(toks)))


def eval_engine(eng: Engine, d: dict, cfg: dict, quick: bool = False) -> dict[str, float]:
    """Correction-side metrics for the engine as currently flagged."""
    seed = cfg["seed"]
    typo = d["typo"][: 4000] if quick else d["typo"]
    memo: dict[tuple, str] = {}

    def pred(w, prev):   # memoised: the typo rows are scored twice (overall and by error type)
        k = (w, tuple(prev))
        if k not in memo:
            memo[k] = eng.correct_word(w, prev)
        return memo[k]
    # fixed cutoff (not the tuned rare_count) so the split does not move when the engine is re-tuned
    rw_min = cfg["eval"].get("real_word_min_count", 1000)
    res = R.eval_correction(pred, typo, d["variant"], real_word=lambda w: eng.freq.get(w, 0) >= rw_min)
    res.update(R.by_error_type(pred, typo))
    # variant-aware accuracy (src/eval/variant_scoring.py) next to the strict one; targets use the strict one
    typo_preds = [(n, c, pred(n, p.split())) for n, c, _, p in typo]
    va = VariantScorer.load(cfg).accuracy(typo_preds)
    res["accuracy_variant_aware"], res["variant_credited"] = va["accuracy_variant_aware"], va["variant_credited"]
    # handled: right, or a kept chat skeleton spelling (krna) that offers the intended word as a suggestion
    from src.engine.tune import handled
    tp = [r for r in typo_preds if r[0] != r[1]]
    res["accuracy_handled"] = sum(handled(eng, n, c, p) for n, c, p in tp) / max(1, len(tp))
    if not quick and d.get("test_all"):
        short = short_rows(eng, d["test_all"], seed)
        res["short_word_accuracy"] = sum(pred(n, p.split()) == c for n, c, _, p in short) / max(1, len(short))
        res["short_word_n"] = len(short)
    ctxs = contexts(d["sentences"], len(d["english_heldout"]), seed)
    held = d["english_heldout"]
    res["english_keep_rate"] = M.keep_rate(held, [pred(w, ctxs[i % len(ctxs)]) for i, w in enumerate(held)])
    common = d["english_common"][:1000]
    res["english_common_keep_rate"] = M.keep_rate(common, [pred(w, ctxs[i % len(ctxs)]) for i, w in enumerate(common)])
    vset = set(eng.vocab.itos[3:])
    oov = oov_tokens(d["sentences"], vset, 1500, seed)
    res["oov_change_rate"] = 1 - M.keep_rate([w for w, _ in oov], [pred(w, p) for w, p in oov])
    # style preservation: typo of the user's preferred variant should return that variant, not the canonical form
    srows = style_rows(d["variant"], seed, cfg["typos"]["error_probs"])
    from src.engine.style import StyleProfile
    ok = 0
    for noisy, v, c, prev in srows:
        st = StyleProfile({c: v}, eng.groups)
        ok += eng.correct_word(noisy, prev.split(), st) == v
    res["style_accuracy"] = ok / max(1, len(srows))
    res["style_n"] = len(srows)
    return res


def eval_suggest(eng: Engine, d: dict, cfg: dict) -> dict[str, float]:
    E = cfg["eval"]
    vset = set(eng.vocab.itos[3:])
    out = {}
    for name, key in (("test", "sentences"), ("test_lowoverlap", "sentences_low")):
        ex = R.nextword_examples(d[key], vset)
        predict = lambda c, k, p: [w for w, _ in eng.suggester.suggest(c, p, k)]  # noqa: E731
        for k, v in {**R.eval_nextword(predict, ex, tuple(E["top_k"])),
                     **R.eval_prefix(predict, ex, tuple(E["prefix_lengths"]))}.items():
            out[f"{k}@{name}"] = v
    return out
