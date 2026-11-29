"""Tune next-word suggestions on VALIDATION data: N-gram blend weight per context bucket, then the recent-words cache.

    python scripts/tune_suggest.py                 # tune for artifacts/models/lm.pt, update engine_config.json
    python scripts/tune_suggest.py --lm X.pt --no-write   # tune/report for another LM checkpoint only

Steps (each kept only if it improves the end-to-end validation objective of the real Suggester; the per-bucket
weights must also beat the single weight on held-out folds, since they are tuned on the same validation examples):
  0. current setting: one global N-gram weight (engine_config.json `ngram_alpha`)
  1. per-bucket N-gram weights (src/engine/suggest.py: blend_bucket)
  2. + recent-words cache
End-to-end check = next-word top-1/top-3 and prefix-1/2 top-3 on all validation examples plus simulated keystroke
savings on 300 validation sentences. Writes experiments/suggest_tuning.csv and, unless --no-write, the
`ngram_alpha`, `ngram_alpha_by_bucket` and `suggest_cache` keys of artifacts/models/engine_config.json (correction
weights untouched: correction does not use the suggester).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.engine import tune_suggest as T  # noqa: E402
from src.engine.suggest import Suggester  # noqa: E402
from src.eval import metrics as M  # noqa: E402
from src.eval import run_eval as R  # noqa: E402
from src.models.lm import NeuralLM  # noqa: E402
from src.models.ngram import NGramModel  # noqa: E402
from src.seed import load_config, resolve, set_seed  # noqa: E402
from src.utils.text import Vocab  # noqa: E402

MIN_HELDOUT_GAIN = 0.0005  # per-bucket weights must beat one weight by this on held-out folds (noise level ~1e-4)


def end_to_end(sug: Suggester, ex, ks_sents) -> dict[str, float]:
    pred = lambda c, k, p: [w for w, _ in sug.suggest(c, p, k)]  # noqa: E731
    m = {**R.eval_nextword(pred, ex, (1, 3)), **R.eval_prefix(pred, ex, (1, 2))}
    m["objective"] = float(np.mean([m["top1"], m["top3"], m["prefix1_top3"], m["prefix2_top3"]]))
    m["keystroke_savings_pct"] = M.keystroke_savings(ks_sents, lambda c, p, k: pred(c, k, p), 3)["savings_pct"]
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lm", type=Path, help="LM checkpoint (default artifacts/models/lm.pt)")
    ap.add_argument("--no-write", action="store_true")
    ap.add_argument("--models-dir", default=None, help="tune the engine in this directory (default: paths.models_dir)")
    ap.add_argument("--tag", default="", help="label for the CSV rows")
    ap.add_argument("--table", type=Path, help="cache file for the candidate table (loaded if it exists, else written)")
    ap.add_argument("--val-sents", type=int, default=0, help="use a sample of this many validation sentences (0 = all)")
    args = ap.parse_args()
    cfg = load_config()
    set_seed(cfg["seed"])
    P = cfg["paths"]
    if args.models_dir:
        P["models_dir"] = args.models_dir
    models = resolve(P["models_dir"])
    t0 = time.time()
    vocab = Vocab.from_tsv(resolve(P["vocab_dir"]) / "vocab.tsv")
    lm_path = args.lm or models / "lm.pt"
    lm = NeuralLM(lm_path, vocab, torch.device("cpu"))
    ng = NGramModel.load(models / "ngram.pkl")
    conf_path = models / "engine_config.json"
    conf = json.loads(conf_path.read_text())
    alpha0 = conf.get("ngram_alpha", 0.0)
    val = M.sample(R.read_lines(resolve(P["interim_dir"]) / "val.txt"), args.val_sents, cfg["seed"])
    print(f"LM {lm_path}; {len(val):,} validation sentences", flush=True)

    if args.table and args.table.exists():
        tab = T.load_table(args.table)
        print("loaded table", args.table)
    else:
        tab = T.build_table(lm, ng, val, log=lambda s: print(s, flush=True))
        if args.table:
            T.save_table(tab, args.table)
    print(f"table: {len(tab.L):,} rows, {tab.n_examples:,} next-word examples, buckets {tab.buckets} "
          f"({time.time() - t0:.0f}s)", flush=True)
    alpha, by_bucket, rep = T.tune_blend(tab)
    for b, r in sorted(rep["buckets"].items()):
        print(f"  {b:12s} {r}")
    cf = T.crossfit_blend(tab)
    print(f"held-out (2 folds): global {cf['global']:.4f}  per-bucket {cf['per_bucket']:.4f}  {cf['folds']}", flush=True)

    vset = set(vocab.itos[3:])
    ex = R.nextword_examples(val, vset)
    ks = M.sample(val, 300, cfg["seed"])
    e2e: dict[str, dict] = {}

    def run(name: str, sug: Suggester) -> dict:
        e2e[name] = end_to_end(sug, ex, ks)
        print(name, {k: round(v, 4) for k, v in e2e[name].items()}, flush=True)
        return e2e[name]

    def better(a: str, b: str) -> bool:  # higher validation objective and keystroke savings not lower
        return e2e[a]["objective"] > e2e[b]["objective"] and \
            e2e[a]["keystroke_savings_pct"] >= e2e[b]["keystroke_savings_pct"] - 1e-9

    # step 0: one global weight (current value, and retuned on the table)
    run("0_global_current", Suggester(lm, ng, alpha0))
    chosen, a_glob, buckets = "0_global_current", alpha0, {}
    if alpha != alpha0:
        run("0b_global_retuned", Suggester(lm, ng, alpha))
        if better("0b_global_retuned", chosen):
            chosen, a_glob = "0b_global_retuned", alpha
    # step 1: per-bucket weights
    run("1_per_bucket", Suggester(lm, ng, alpha, alpha_by_bucket=by_bucket))
    keep_bucket = better("1_per_bucket", chosen) and cf["per_bucket"] > cf["global"] + MIN_HELDOUT_GAIN
    if keep_bucket:
        chosen, a_glob, buckets = "1_per_bucket", alpha, by_bucket
    # step 2: recent-words cache on top of the blend kept so far
    cache, cache_grid = T.tune_cache(tab, T.row_alphas(tab, a_glob, buckets))
    keep_cache = False
    if cache["weight"] > 0:
        cache = {**cache, "max_words": 200}
        run("2_cache", Suggester(lm, ng, a_glob, alpha_by_bucket=buckets, cache=cache))
        keep_cache = better("2_cache", chosen)
        if keep_cache:
            chosen = "2_cache"
    print(f"kept: per-bucket blend = {keep_bucket}, cache = {keep_cache}  ->  {chosen}", flush=True)

    rows = []
    for name, m in e2e.items():
        for k, v in m.items():
            rows.append({"model": args.tag or lm_path.name, "task": "suggest_tuning", "metric": k,
                         "value": round(float(v), 4), "subset": "validation", "notes": name})
    for (lam, d), m in cache_grid.items():
        rows.append({"model": args.tag or lm_path.name, "task": "cache_grid", "metric": "objective",
                     "value": round(T.objective(m), 4), "subset": "validation_table",
                     "notes": f"weight={lam} decay={d}"})
    for b, r in sorted(rep["buckets"].items()):
        rows.append({"model": args.tag or lm_path.name, "task": "blend_bucket", "metric": "alpha", "value": r["alpha"],
                     "subset": "validation_table", "notes": f"{b}; n={r['n']}; gain={r.get('gain_vs_global', '')}"})
    out = resolve(P["experiments_dir"]) / (f"suggest_tuning_{args.tag}.csv" if args.tag else "suggest_tuning.csv")
    M.write_results(out, rows)
    print("wrote", out)

    result = {"ngram_alpha": a_glob, "ngram_alpha_by_bucket": buckets, "suggest_cache": cache if keep_cache else None,
              "suggest_val": {k: round(v, 4) for k, v in e2e[chosen].items()}, "suggest_val_config": chosen}
    print("result:", json.dumps(result), flush=True)
    if not args.no_write:
        conf.update(result)
        conf_path.write_text(json.dumps(conf, indent=2))
        print("updated", conf_path)
    M.log_experiment(resolve(P["experiments_dir"]) / "log.csv", f"suggest-tune-{time.strftime('%Y%m%d-%H%M')}",
                     "suggester", {"lm": str(lm_path.name), **{k: v for k, v in result.items() if k != "suggest_val"}},
                     cfg["data"]["dataset_version"], result["suggest_val"], time.time() - t0, "validation-only tuning")


if __name__ == "__main__":
    main()
