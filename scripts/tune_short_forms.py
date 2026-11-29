"""Right-context scoring for ambiguous short forms (k = ki / ke / ka): count pairs, tune on VALIDATION only.

    python scripts/tune_short_forms.py [--write] [--models-dir artifacts/models]

1. Counts how often each reading is followed by each word, and by each pair of words (the second one may be the end of
   the sentence), in the TRAINING text (data/interim/train.txt and the
   synthetic chat training split) -> data/vocab/short_form_next.tsv.
2. Validation rows: every reading (ki / ke / ka) that has a next word in data/interim/val.txt (a seeded sample of
   VAL_ROWS) and in the synthetic chat validation split; the reading actually written is the gold answer and the
   engine sees the previous words and the next two words (or the end of the sentence), as /correct does for `k`.
3. Grid over beta (weight of the right-context term; 0 = previous words only, the earlier ranking), mu (back-off to
   the prior) and mu2 (back-off from the next two words to the next word; 0 = next word only).
   Objective: top-1 accuracy pooled over formal + chat validation rows. A setting replaces the best only if it gains
   more than MIN_GAIN, so ties keep the smaller beta.
With --write, stores {"beta", "mu", "mu2"} under "short_form" in <models-dir>/engine_config.json. Corrections never use it.
Writes experiments/short_form_tuning.csv.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.engine import short_forms as S  # noqa: E402
from src.engine.engine import Engine  # noqa: E402
from src.eval import metrics as M  # noqa: E402
from src.eval import run_eval as R  # noqa: E402
from src.seed import load_config, resolve, set_seed  # noqa: E402

VAL_ROWS = 6000
BETAS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
MUS = (10.0, 100.0, 1000.0)
MU2S = (0.0, 1.0, 10.0, 100.0)
MIN_GAIN = 0.002


def reading_rows(lines: list[str], readings: set[str]) -> list[tuple[list[str], str, str, str]]:
    """(previous <= 4 words, gold reading, next word, word after it or END) for every reading with a next word."""
    out = []
    for s in lines:
        w = s.split()
        for i in range(len(w) - 1):
            if w[i] in readings:
                out.append((w[max(0, i - 4):i], w[i], w[i + 1], w[i + 2] if i + 2 < len(w) else S.END))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-dir", default=None)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--counts-file", default=None,
                    help=f"name of the counts file in the vocab dir (default {S.FILE_NAME}); stored in the config")
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    cfg = load_config()
    if args.models_dir:
        cfg["paths"]["models_dir"] = args.models_dir
    set_seed(cfg["seed"])
    P = cfg["paths"]
    syn = resolve(P.get("synthetic_dir", "data/synthetic"))
    eng = Engine.load(cfg)
    t0 = time.time()
    all_readings = {r for v in eng.short_forms.values() for r in v}
    counts = S.count_right([resolve(P["interim_dir"]) / "train.txt", syn / "chat_train.txt"], all_readings)
    out = resolve(P["vocab_dir"]) / (args.counts_file or S.FILE_NAME)
    S.save(out, counts)
    print(f"counted the right context of {sorted(all_readings)} in {time.time() - t0:.0f}s ->", out,
          {r: counts[(r, S.TOTAL, "")] for r in sorted(all_readings)}, flush=True)
    rc = S.RightContext.load(out)   # read back from the file, as Engine.load does
    for form, readings in eng.short_forms.items():
        rset = set(readings)
        formal = reading_rows(R.read_lines(resolve(P["interim_dir"]) / "val.txt"), rset)
        formal = random.Random(cfg["seed"]).sample(formal, min(VAL_ROWS, len(formal)))
        chat = reading_rows(R.read_lines(syn / "chat_val.txt"), rset)
        sets = {"formal": formal, "chat": chat}
        print({k: len(v) for k, v in sets.items()}, flush=True)

        left = {k: np.array([[float(lp[eng.vocab.stoi[o]]) for o in readings]
                             for lp in (eng.lm.log_probs(p) for p, _, _, _ in v)]) for k, v in sets.items()}
        gold = {k: np.array([readings.index(g) for _, g, _, _ in v]) for k, v in sets.items()}
        rows, best = [], None
        for mu, mu2 in itertools.product(MUS, MU2S):
            right = {k: [rc.log_ratio(readings, n1, n2, mu, mu2) for _, _, n1, n2 in v] for k, v in sets.items()}
            cover = {k: np.array([r is not None for r in v]) for k, v in right.items()}
            rmat = {k: np.array([r if r is not None else [0.0] * len(readings) for r in v]) for k, v in right.items()}
            for beta in BETAS:
                acc = {k: float(((left[k] + beta * rmat[k]).argmax(1) == gold[k]).mean()) for k in sets}
                n = {k: len(v) for k, v in sets.items()}
                pooled = sum(acc[k] * n[k] for k in sets) / sum(n.values())
                row = {"form": form, "beta": beta, "mu": mu, "mu2": mu2, **{f"{k}_top1": round(v, 4) for k, v in acc.items()},
                       "pooled_top1": round(pooled, 4),
                       **{f"{k}_next_seen": round(float(cover[k].mean()), 4) for k in sets}}
                rows.append(row)
                if best is None or pooled > best["pooled_top1"] + MIN_GAIN:
                    best = row
        base = next(r for r in rows if r["beta"] == 0.0)
        print("previous words only:", base, flush=True)
        print("best:", best, flush=True)
        with open(resolve(P["experiments_dir"]) / "short_form_tuning.csv", "w", newline="") as f:
            wr = csv.DictWriter(f, list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
        if args.write:
            path = resolve(P["models_dir"]) / "engine_config.json"
            conf = json.loads(path.read_text())
            conf["short_form"] = {"beta": best["beta"], "mu": best["mu"], "mu2": best["mu2"],
                                  **({"file": args.counts_file} if args.counts_file else {}),
                                  "val": {k: v for k, v in best.items() if k.endswith("top1")},
                                  "val_previous_words_only": {k: v for k, v in base.items() if k.endswith("top1")}}
            path.write_text(json.dumps(conf, indent=2))
            print("wrote", path, flush=True)
        M.log_experiment(resolve(P["experiments_dir"]) / "log.csv", f"short-form-{time.strftime('%Y%m%d-%H%M')}",
                         "engine", {"beta": best["beta"], "mu": best["mu"], "mu2": best["mu2"]}, cfg["data"]["dataset_version"],
                         {k: v for k, v in best.items() if k.endswith("top1")}, time.time() - t0,
                         "validation-only tuning")


if __name__ == "__main__":
    main()
