"""Quick engine latency check (no full evaluation): python scripts/bench_latency.py [--n 200] [--threads 1]

With --write, replaces the latency rows of experiments/final_results.csv (other rows untouched).
Prints median / p95 ms for clean sentences, noisy sentences, single typo words and next-word suggestion.
See src/eval/latency.py for why clean sentences alone under-report correction latency.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402

from src.engine.engine import Engine  # noqa: E402
from src.eval import final_eval as F  # noqa: E402
from src.eval import metrics as M  # noqa: E402
from src.eval.latency import engine_latency  # noqa: E402
from src.seed import load_config, resolve, set_seed  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = torch default)")
    ap.add_argument("--write", action="store_true", help="update the latency rows in experiments/final_results.csv")
    ap.add_argument("--models-dir", default=None, help="engine directory (default: paths.models_dir)")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    cfg = load_config()
    if a.models_dir:
        cfg["paths"]["models_dir"] = a.models_dir
    set_seed(cfg["seed"])
    eng = Engine.load(cfg, with_ngram=True)
    d = F.load_eval_data(cfg)
    lat = engine_latency(eng, d["sentences"], d["typo"], n=a.n, seed=cfg["seed"])
    for name, r in lat.items():
        extra = {k: round(v, 2) for k, v in r.items() if k not in ("median_ms", "p95_ms")}
        print(f"{name:14s} median {r['median_ms']:8.3f} ms   p95 {r['p95_ms']:8.3f} ms   {extra or ''}")
    if a.write:
        path = resolve(cfg["paths"]["experiments_dir"]) / "final_results.csv"
        with open(path, encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if not (r["task"] == "performance" and "latency" in r["metric"])]
        note = f"scripts/bench_latency.py, torch threads={a.threads or torch.get_num_threads()}"
        for name, r in lat.items():
            extra = ", ".join(f"{k}={v:.1f}" for k, v in r.items() if k not in ("median_ms", "p95_ms"))
            for stat in ("median", "p95"):
                rows.append({"model": "full_engine", "task": "performance", "metric": f"{name}_{stat}_latency_ms",
                             "value": round(r[f"{stat}_ms"], 4), "subset": "cpu",
                             "notes": note + (f"; {extra}" if extra else "")})
        M.write_results(path, rows)
        print("updated", path)


if __name__ == "__main__":
    main()
