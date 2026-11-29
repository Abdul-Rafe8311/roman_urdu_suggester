"""M6: evaluate the full engine on the untouched test data and write experiments/final_results.csv.

Real-typo accuracy is only computed if a human-labelled file data/gold/real_typos.tsv exists
(columns: noisy, intended, context, source, annotator). Otherwise a template is written and the metric is reported as
NOT MEASURED. Nothing is fabricated.
"""
from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.engine.engine import Engine  # noqa: E402
from src.eval import final_eval as F  # noqa: E402
from src.eval import metrics as M  # noqa: E402
from src.eval.variant_scoring import VariantScorer  # noqa: E402
from src.eval.latency import engine_latency  # noqa: E402
from src.seed import load_config, resolve, set_seed  # noqa: E402


def real_typo_eval(eng: Engine, gold_dir: Path) -> dict | None:
    path = gold_dir / "real_typos.tsv"
    if not path.exists():
        gold_dir.mkdir(parents=True, exist_ok=True)
        tpl = gold_dir / "real_typos_template.tsv"
        if not tpl.exists():
            tpl.write_text("noisy\tintended\tcontext\tsource\tannotator\n"
                           "ghr\tghar\tmein\texample row (delete me)\tyour_name\n", encoding="utf-8")
        return None
    with open(path, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f, delimiter="\t") if r["noisy"].strip() and r["intended"].strip()]
    if not rows:
        return None
    preds = [eng.correct_word(r["noisy"].lower(), r["context"].lower().split()) for r in rows]
    res = M.correction_metrics([(r["noisy"].lower(), r["intended"].lower(), p) for r, p in zip(rows, preds)])
    va = VariantScorer.load(load_config()).accuracy(
        [(r["noisy"].lower(), r["intended"].lower(), p) for r, p in zip(rows, preds)])
    res["accuracy_variant_aware"] = va["accuracy_variant_aware"]
    res["n"] = len(rows)
    return res


def main() -> None:
    cfg = load_config()
    set_seed(cfg["seed"])
    P = cfg["paths"]
    t0 = time.time()
    eng = Engine.load(cfg, with_ngram=True)
    d = F.load_eval_data(cfg)
    rows = []

    def add(task, metric, value, subset="", notes=""):
        rows.append({"model": "full_engine", "task": task, "metric": metric,
                     "value": round(value, 4) if isinstance(value, float) else value, "subset": subset, "notes": notes})

    res = F.eval_engine(eng, d, cfg)
    for k, v in res.items():
        add("correction", k, v, "synthetic_test", f"typo_test.tsv first {len(d['typo'])} rows; variants/English/OOV/style sets")
    real = real_typo_eval(eng, resolve(P["gold_dir"]))
    if real is None:
        add("correction", "real_typo_accuracy", "", "real", "NOT MEASURED: no human-labelled data/gold/real_typos.tsv")
    else:
        for k, v in real.items():
            add("correction", f"real_{k}", v, "real", "data/gold/real_typos.tsv")

    for k, v in F.eval_suggest(eng, d, cfg).items():
        metric, subset = k.split("@")
        add("next_word", metric, v, subset, "engine suggester (LM" + (" + n-gram blend" if eng.suggester.uses_ngram else "")
            + (" + recent-words cache" if eng.suggester.cache else "") + ")")

    sents = d["sentences"][:300]
    ks = M.keystroke_savings(sents, lambda c, p, k: [w for w, _ in eng.suggester.suggest(c, p, k)], 3)
    for k, v in ks.items():
        add("keystroke_savings", k, v, "test_300_sentences",
            "simulated: user accepts a correct top-3 suggestion with one tap; see src/eval/metrics.py")

    # Clean sentences alone skip the models almost entirely (see src/eval/latency.py), so time noisy text too.
    lat = engine_latency(eng, d["sentences"], d["typo"], n=200, seed=cfg["seed"])
    notes = {"correct_clean": "clean test sentence: mostly the known-word fast path, models rarely run",
             "correct_noisy": "test sentence with injected typos ({typos_per_sentence:.1f} typos / "
                              "{words_per_sentence:.1f} words), torch fp32 CPU",
             "correct_word": "one typo word that needs candidates (char scorer + LM)",
             "suggest": "varied test contexts, top-3, no prefix"}
    for name, r in lat.items():
        add("performance", f"{name}_median_latency_ms", r["median_ms"], "cpu", notes[name].format(**r))
        add("performance", f"{name}_p95_latency_ms", r["p95_ms"], "cpu")
    models = resolve(P["models_dir"])
    size = sum(M.dir_size_mb(models / f) for f in ("lm.pt", "char_scorer.pt"))
    add("performance", "model_size_mb", size, "fp32", "lm.pt + char_scorer.pt (vocab files extra)")
    import resource
    add("performance", "peak_rss_mb", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, "process", "macOS ru_maxrss (bytes)/1e6")

    out = resolve(P["experiments_dir"]) / "final_results.csv"
    M.write_results(out, rows)
    M.log_experiment(resolve(P["experiments_dir"]) / "log.csv", f"final-{time.strftime('%Y%m%d-%H%M')}", "full_engine",
                     eng.w.to_dict(), cfg["data"]["dataset_version"],
                     {k: v for k, v in res.items() if k in ("accuracy", "false_correction_rate", "english_keep_rate")},
                     time.time() - t0)
    for r in rows:
        print(r["task"], r["metric"], r["subset"], r["value"])


if __name__ == "__main__":
    main()
