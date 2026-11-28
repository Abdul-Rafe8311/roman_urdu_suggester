"""Stage 8: chat-skeleton bonus (bhot -> bohot, not bhoot), tuned on VALIDATION only on top of the deployed config.

    python scripts/tune_skeleton.py [--models-dir artifacts/models] [--out-dir artifacts/models_skel]

The learned frequency weight is negative, so for an unknown chat skeleton such as `bhot` the rarer candidate `bhoot`
(ghost; vowel lengthening) can beat `bohot` even when the char scorer and the LM context both prefer `bohot`. The
reranker gets a bonus `skel` for candidates the typed word is a chat skeleton of (rerank.splits_clusters: every
missing vowel between two consonants), applied only when the LM context supports that candidate: its context score
must beat every non-skeleton candidate's by >= skel_margin nats (rerank.skeleton_support).

Everything else stays as deployed (stage 1-7 weights, extra dictionary, kept chat skeleton spellings). Validation
rows, scoring and constraints are those of stage 7 (scripts/tune_fixes.py), with the deployed engine as the
no-regression reference. Objective: handled accuracy pooled over the main, chat and held-out extra-word typos.
Writes <out-dir>/engine_config.json (other files symlinked) and experiments/skeleton_tuning.csv.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from tune_fixes import MIN_GAIN, limits, passes, score, validation_sets  # noqa: E402

from src.engine import rerank  # noqa: E402
from src.engine.engine import Engine  # noqa: E402
from src.engine.rerank import Weights  # noqa: E402
from src.engine.tune import build_cache, predict_cached  # noqa: E402
from src.eval import metrics as M  # noqa: E402
from src.seed import load_config, resolve, set_seed  # noqa: E402

SKEL = (0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0)
MARGIN = (-1.0, -0.5, 0.0, 0.5, 1.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-dir", default=None)
    ap.add_argument("--out-dir", default="artifacts/models_skel")
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    cfg = load_config()
    if args.models_dir:
        cfg["paths"]["models_dir"] = args.models_dir
    set_seed(cfg["seed"])
    P = cfg["paths"]
    models = resolve(P["models_dir"])
    conf = json.loads((models / "engine_config.json").read_text())
    eng = Engine.load(cfg)   # deployed config: extra dictionary, chat skeleton spellings, stage-7 weights
    base = Weights.from_dict({**conf["weights"], "skel": 0.0, "skel_margin": 0.0})
    t0 = time.time()
    sets, n_typo = validation_sets(cfg, eng)
    caches = {k: build_cache(eng, v) for k, v in sets.items()}
    print({k: len(v) for k, v in sets.items()}, f"cached in {time.time() - t0:.0f}s", flush=True)
    lim = limits(conf, cfg["engine"])
    # diagnostic: typo rows whose noisy word is a chat skeleton of the intended word (what the bonus is for)
    sk = {k: [i for i, (n, c, _) in enumerate(v) if n != c and rerank.splits_clusters(n, c)]
          for k, v in sets.items() if k in ("main", "chat", "extra")}

    rows, ref, best = [], None, None
    for b, m in itertools.product(SKEL, MARGIN):
        if b == 0.0 and m != MARGIN[0]:
            continue
        w = Weights.from_dict({**base.to_dict(), "skel": b, "skel_margin": m})
        r = score(eng, caches, w, n_typo)
        for k, idx in sk.items():
            pr = predict_cached(eng, [caches[k][i] for i in idx], w, rules=True)
            r[f"{k}_skeleton_rows_right"] = sum(p == c for _, c, p in pr) / max(1, len(pr))
        if ref is None:
            ref = r
            print("deployed (skel off):", {k: round(v, 4) for k, v in r.items()},
                  {k: len(v) for k, v in sk.items()}, "skeleton rows", flush=True)
        ok = passes(r, ref, lim)
        rows.append({"skel": b, "skel_margin": m, **{k: round(v, 4) for k, v in r.items()}, "ok": ok})
        if ok and (best is None or r["pooled_handled"] > best[2]["pooled_handled"] + MIN_GAIN):
            best = (b, m, r)
    with open(resolve(P["experiments_dir"]) / "skeleton_tuning.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    b, m, r = best
    print("best:", {"skel": b, "skel_margin": m}, {k: round(v, 4) for k, v in r.items()}, flush=True)
    print("delta vs deployed:", {k: round(r[k] - ref[k], 4) for k in r}, flush=True)
    out = resolve(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for p in models.iterdir():
        if p.name != "engine_config.json" and not (out / p.name).exists():
            (out / p.name).symlink_to(p.resolve())
    new = {**conf, "weights": {**conf["weights"], "skel": b, "skel_margin": m},
           "val_skeleton": {k: round(v, 4) for k, v in r.items()},
           "val_skeleton_baseline": {k: round(v, 4) for k, v in ref.items()}}
    (out / "engine_config.json").write_text(json.dumps(new, indent=2))
    M.log_experiment(resolve(P["experiments_dir"]) / "log.csv", f"engine-skeleton-{time.strftime('%Y%m%d-%H%M')}",
                     "engine", {"skel": b, "skel_margin": m}, cfg["data"]["dataset_version"], r, time.time() - t0,
                     "stage 8, validation-only tuning")
    print("wrote", out / "engine_config.json")


if __name__ == "__main__":
    main()
