"""M5: tune reranking weights and confidence thresholds on VALIDATION data only.

Features (char logits, frequency, LM context scores) are computed once per validation word and cached; the grid then
only re-scores them. Objective: maximise typo-correction accuracy subject to false-correction rate on unchanged words
+ valid-variant words <= 0.8 * target (a safety margin for generalisation). Writes artifacts/models/engine_config.json
and experiments/threshold_curve.csv.
"""
from __future__ import annotations

import csv
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.typos import make_short_pairs  # noqa: E402
from src.engine.learn import fit as learn_fit  # noqa: E402
from src.engine.tune import build_cache, evaluate, predict_cached  # noqa: E402
from src.engine.engine import Engine, Flags  # noqa: E402
from src.engine.rerank import Weights  # noqa: E402
from src.eval import metrics as M  # noqa: E402
from src.eval import run_eval as R  # noqa: E402
from src.seed import load_config, resolve, set_seed  # noqa: E402

SHORT_ROWS = 2000   # 2-letter function-word typos added to validation for stage 4
LEARN_ROWS = 40000   # training-split typo rows used to fit the v5 reranker weights
LEARN_L2 = 1e-4
FCR_TOLERANCE = 0.001   # stage 4 may add at most ~3 false corrections per 3,300 kept validation words


def main() -> None:
    cfg = load_config()
    set_seed(cfg["seed"])
    P = cfg["paths"]
    proc = resolve(P["processed_dir"])
    eng = Engine.load(cfg)
    target = cfg["engine"]["target_false_correction_rate"]
    t0 = time.time()
    typo = R.read_typo_rows(proc / "typo_val.tsv")
    typo = [(n, c, p) for n, c, _, p in typo][:12000]
    var = [(w, w, p) for w, _, p in R.read_variant_rows(proc / "variant_val.tsv")]
    cache = build_cache(eng, typo + var)
    print(f"cached {len(cache)} validation words in {time.time() - t0:.0f}s", flush=True)

    best, best_acc = None, -1.0
    grid = list(itertools.product((0.0, 0.2, 0.5), (0.0, 0.3, 0.6, 1.0), (0.5, 0.7, 0.8, 0.9, 0.95, 0.99),
                                  (0.9, 0.97, 0.99, 0.999), (20, 50, 200, 1000)))
    for wf, wc, tu, tk, rc in grid:
        w = Weights(1.0, wf, wc, 1.0, tu, tk, rc)
        m = evaluate(eng, cache, w)
        if m["false_correction_rate"] <= 0.8 * target and m["accuracy"] > best_acc:
            best, best_acc, best_m = w, m["accuracy"], m
    if best is None:
        raise SystemExit("no configuration met the false-correction constraint; inspect the grid")
    print("stage 1 best", best, {k: round(v, 4) for k, v in best_m.items()}, flush=True)

    # Stage 2 (v2): delete/drop_vowel options -- dropped-letters bonus, 2-letter words, abbreviation rule -- jointly
    # with the thresholds, keeping stage-1 feature weights and rare_count. The off values reproduce stage 1.
    grid2 = list(itertools.product((0.0, 0.5, 1.0, 2.0), (1.01, 0.5, 0.7, 0.9, 0.97), (0.0, 5.0, 10.0, 20.0, 50.0),
                                   (0.5, 0.7, 0.8, 0.9, 0.95, 0.99), (0.9, 0.97, 0.99, 0.999)))
    for wi, ts, ar, tu, tk in grid2:
        w = Weights.from_dict({**best.to_dict(), "ins": wi, "tau_short": ts, "abbrev_ratio": ar,
                               "tau_unknown": tu, "tau_known": tk})
        m = evaluate(eng, cache, w)
        if m["false_correction_rate"] <= 0.8 * target and m["accuracy"] > best_acc:
            best, best_acc, best_m = w, m["accuracy"], m
    print("stage 2 best", best, {k: round(v, 4) for k, v in best_m.items()}, flush=True)

    # Stage 3 (v3): LM-margin rule for configured real-word pairs (engine.context_pairs, e.g. nai -> nahi). These
    # words are also valid spellings, and the pair rows are too few to move the global FCR, so a margin is accepted
    # only if the rule itself changes none of the validation words that must be kept (unchanged + variant rows).
    stage2 = best
    for pm in (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0):
        w = Weights.from_dict({**stage2.to_dict(), "pair_margin": pm})
        preds = predict_cached(eng, cache, w)
        rule_fc = sum(n == c and p != n for (n, c, _, mg), (_, _, p) in zip(cache, preds) if mg is not None)
        m = M.correction_metrics(preds)
        print(f"  pair_margin={pm}: acc={m['accuracy']:.4f} fcr={m['false_correction_rate']:.4f} "
              f"rule_false_corrections={rule_fc}", flush=True)
        if rule_fc == 0 and m["false_correction_rate"] <= 0.8 * target and m["accuracy"] > best_acc:
            best, best_acc, best_m = w, m["accuracy"], m
    print("stage 3 best", best, {k: round(v, 4) for k, v in best_m.items()}, flush=True)

    # Stage 4 (v4): short function-word typos (kix -> ki, ku -> ko), dropped aspirate h (gar -> ghar) and truncated
    # rare words (baa -> baad, only with LM context support), then re-check the unknown/short thresholds.
    # typo_val.tsv has no 2-letter typos (corrupt_word skips them), so 2-letter function-word typos built from the
    # validation sentences are added for this stage. Stricter constraint: the validation false-correction rate may
    # rise at most FCR_TOLERANCE above stage 3's (and never above 0.8 * target); the off values reproduce stage 3.
    short_val = make_short_pairs(R.read_lines(resolve(P["interim_dir"]) / "val.txt"), eng.function_words,
                                 SHORT_ROWS, cfg["seed"])
    cache4 = cache + build_cache(eng, [(n, c, p) for n, c, _, p in short_val])
    n_main = len(cache)
    fcr_cap = min(0.8 * target, best_m["false_correction_rate"] + FCR_TOLERANCE)
    stage3 = best
    best_m = evaluate(eng, cache4, stage3)
    best_acc = best_m["accuracy"]
    print(f"stage 4 start: {len(short_val)} short-word val typos added; acc={best_acc:.4f}", flush=True)
    for fw, asp, ta, am in itertools.product((0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0), (0.0, 2.0, 4.0),
                                             (0.0, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99), (0.0, 4.0, 6.0, 8.0, 10.0, 12.0)):
        if ta == 0.0 and am > 0:
            continue
        w = Weights.from_dict({**stage3.to_dict(), "fw": fw, "asp": asp, "tau_abbrev": ta, "abbrev_margin": am})
        m = evaluate(eng, cache4, w)
        if m["false_correction_rate"] <= fcr_cap and m["accuracy"] > best_acc:
            best, best_acc, best_m = w, m["accuracy"], m
    stage4 = best
    for tu, ts in itertools.product((0.5, 0.6, 0.7, 0.8, 0.9), (0.5, 0.6, 0.7, 0.8, 0.9, 1.01)):
        w = Weights.from_dict({**stage4.to_dict(), "tau_unknown": tu, "tau_short": ts})
        m = evaluate(eng, cache4, w)
        if m["false_correction_rate"] <= fcr_cap and m["accuracy"] > best_acc:
            best, best_acc, best_m = w, m["accuracy"], m
    main_m = evaluate(eng, cache4[:n_main], best)
    short_m = evaluate(eng, cache4[n_main:], best)
    short_0 = evaluate(eng, cache4[n_main:], stage3)
    print(f"stage 4 best (fcr cap {fcr_cap:.4f})", best, {k: round(v, 4) for k, v in best_m.items()}, flush=True)
    print(f"  main val: acc={main_m['accuracy']:.4f} fcr={main_m['false_correction_rate']:.4f}; short-word val: "
          f"acc {short_0['accuracy']:.4f} -> {short_m['accuracy']:.4f}", flush=True)
    best_m = main_m   # keep val_metrics and the threshold curve on the main validation rows, as before

    # Stage 5 (v5): reranker feature weights fitted on TRAINING-split typo pairs (src/engine/learn.py), then the
    # thresholds and rule options re-tuned on validation. Objective: main validation accuracy. Constraints: the
    # stage-4 FCR cap on unchanged + variant rows, the unchanged-row FCR (what the test FCR measures) <= 0.8 * the
    # configured limit, and short-word validation accuracy at most 1 point below stage 4. Kept only if it beats stage 4.
    none_cap = 0.8 * cfg["engine"].get("none_fcr_limit", 0.02)
    is_none = [k < len(typo) and n == c for k, (n, c, _, _) in enumerate(cache)]

    def score(w):
        pm = predict_cached(eng, cache4, w)
        main, short = pm[:n_main], pm[n_main:]
        m = M.correction_metrics(main)
        nn = [p for p, keep in zip(main, is_none) if keep]
        none_fcr = sum(p != n for n, _, p in nn) / max(1, len(nn))
        s_acc = sum(p == c for _, c, p in short) / max(1, len(short))
        return m, none_fcr, s_acc

    m4, none4, short4 = score(stage4 := best)
    print(f"stage 5 start: stage-4 main acc={m4['accuracy']:.4f} none_fcr={none4:.4f} short acc={short4:.4f}",
          flush=True)
    t5 = time.time()
    train_rows = [(n, c, p) for n, c, _, p in R.read_typo_rows(proc / "typo_train.tsv")[:LEARN_ROWS]]
    tcache = build_cache(eng, train_rows)
    learned = learn_fit([(c, f) for _, c, f, _ in tcache], l2=LEARN_L2)
    print(f"  fitted reranker on {len(train_rows)} training rows in {time.time() - t5:.0f}s:", learned, flush=True)

    def ok(r):
        m, nf, sa = r
        return m["false_correction_rate"] <= fcr_cap and nf <= none_cap and sa >= short4 - 0.01

    best5, r5 = None, None
    for tu, tk, ts, rc in itertools.product((0.2, 0.3, 0.4, 0.5, 0.6, 0.7), (0.8, 0.9, 0.95, 0.99, 0.999),
                                            (0.3, 0.5, 0.7, 0.9), (200, 1000)):
        w = Weights.from_dict({**stage4.to_dict(), **learned, "tau_unknown": tu, "tau_known": tk, "tau_short": ts,
                               "rare_count": rc})
        r = score(w)
        if ok(r) and (r5 is None or r[0]["accuracy"] > r5[0]["accuracy"]):
            best5, r5 = w, r
    if best5 is not None:
        base5 = best5
        for fw, ta, am, tr, rm in itertools.product((0.0, 2.0, 4.0, 6.0), (0.0, 0.5, 0.8), (6.0, 8.0, 10.0),
                                                    (0.0, 0.5, 0.8), (4.0, 6.0, 8.0)):
            w = Weights.from_dict({**base5.to_dict(), "fw": fw, "tau_abbrev": ta, "abbrev_margin": am,
                                   "tau_rare_ctx": tr, "rare_margin": rm})
            r = score(w)
            if ok(r) and r[0]["accuracy"] > r5[0]["accuracy"]:
                best5, r5 = w, r
    if best5 is not None and r5[0]["accuracy"] > m4["accuracy"]:
        best, best_m = best5, r5[0]
        print(f"stage 5 best: main acc={r5[0]['accuracy']:.4f} fcr={r5[0]['false_correction_rate']:.4f} "
              f"none_fcr={r5[1]:.4f} short acc={r5[2]:.4f}", best, flush=True)
    else:
        print("stage 5: no configuration beat stage 4 under the constraints; keeping stage 4", flush=True)

    # threshold-vs-accuracy trade-off curve for unknown-word threshold at the chosen weights
    curve = []
    for tu in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98, 0.99, 0.999):
        w = Weights.from_dict({**best.to_dict(), "tau_unknown": tu})
        m = evaluate(eng, cache, w)
        curve.append({"tau_unknown": tu, "accuracy": round(m["accuracy"], 4), "precision": round(m["precision"], 4),
                      "false_correction_rate": round(m["false_correction_rate"], 4)})
    with open(resolve(P["experiments_dir"]) / "threshold_curve.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, list(curve[0]))
        wr.writeheader()
        wr.writerows(curve)

    # N-gram blend weight for suggestions (validation top-3)
    alpha = 0.0
    try:
        from src.engine.suggest import Suggester
        from src.models.ngram import NGramModel
        ng = NGramModel.load(resolve(P["models_dir"]) / "ngram.pkl")
        vset = set(eng.vocab.itos[3:])
        ex = R.nextword_examples(M.sample(R.read_lines(resolve(P["interim_dir"]) / "val.txt"), 1500, cfg["seed"]), vset)
        scores = {}
        for a in (0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
            sg = Suggester(eng.lm, ng, a)
            scores[a] = sum(t in [w for w, _ in sg.suggest(c, "", 3)] for c, t in ex) / len(ex)
        alpha = max(scores, key=scores.get)
        print("ngram blend alpha (val top3):", scores, "->", alpha, flush=True)
    except Exception as e:  # n-gram artifact is optional
        print("skipping blend tuning:", e)

    out = {"weights": best.to_dict(), "ngram_alpha": alpha, "tuned_on": "validation",
           "val_metrics": {k: round(v, 4) for k, v in best_m.items()}, "fcr_constraint": 0.8 * target}
    (resolve(P["models_dir"]) / "engine_config.json").write_text(json.dumps(out, indent=2))
    M.log_experiment(resolve(P["experiments_dir"]) / "log.csv", f"engine-tune-{time.strftime('%Y%m%d-%H%M')}", "engine",
                     best.to_dict(), cfg["data"]["dataset_version"], best_m, time.time() - t0, "validation-only tuning")


if __name__ == "__main__":
    main()
