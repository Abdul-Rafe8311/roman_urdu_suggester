"""Ablation: full engine vs. one component removed at a time.

For the 'without contextual LM' variant the confidence thresholds are re-tuned on VALIDATION data (otherwise the
comparison would unfairly use thresholds tuned for a model that had context). Other variants keep the tuned weights.
"""
from __future__ import annotations

import copy
import itertools
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.engine.engine import Engine, Flags  # noqa: E402
from src.engine.rerank import Weights  # noqa: E402
from src.engine.tune import build_cache, evaluate  # noqa: E402
from src.eval import final_eval as F  # noqa: E402
from src.eval import metrics as M  # noqa: E402
from src.eval import run_eval as R  # noqa: E402
from src.seed import load_config, resolve, set_seed  # noqa: E402

METRICS = ["accuracy", "false_correction_rate", "precision", "variant_false_correction_rate", "english_keep_rate",
           "oov_change_rate", "style_accuracy"]


def retune_without_context(eng: Engine, cfg: dict) -> Weights:
    proc = resolve(cfg["paths"]["processed_dir"])
    typo = [(n, c, p) for n, c, _, p in R.read_typo_rows(proc / "typo_val.tsv")[:12000]]
    var = [(w, w, p) for w, _, p in R.read_variant_rows(proc / "variant_val.tsv")]
    cache = build_cache(eng, typo + var)
    limit = 0.8 * cfg["engine"]["target_false_correction_rate"]
    best, best_acc = copy.deepcopy(eng.w), -1.0
    for tu, tk, wf in itertools.product((0.5, 0.7, 0.8, 0.9, 0.95, 0.99), (0.9, 0.97, 0.99, 0.999), (0.0, 0.2, 0.5)):
        w = Weights.from_dict({**eng.w.to_dict(), "tau_unknown": tu, "tau_known": tk, "freq": wf})
        m = evaluate(eng, cache, w, use_ctx=False)
        if m["false_correction_rate"] <= limit and m["accuracy"] > best_acc:
            best, best_acc = w, m["accuracy"]
    return best


def main() -> None:
    cfg = load_config()
    set_seed(cfg["seed"])
    eng = Engine.load(cfg)
    d = F.load_eval_data(cfg)
    base_w = copy.deepcopy(eng.w)
    variants = {
        "full": (Flags(), base_w),
        "no_variant_protection": (Flags(use_variants=False), base_w),
        "no_style_preservation": (Flags(use_style=False), base_w),
        "no_codemix_protection": (Flags(use_codemix=False), base_w),
        "no_unknown_word_rules": (Flags(use_loanwords=False, use_long_vowels=False), base_w),
        "no_context_lm": (Flags(use_context=False), None),
    }
    rows = []
    for name, (flags, w) in variants.items():
        t0 = time.time()
        eng.flags = flags
        eng.w = w if w is not None else retune_without_context(eng, cfg)
        res = F.eval_engine(eng, d, cfg)
        rows.append({"variant": name, **{m: round(res[m], 4) for m in METRICS},
                     "tau_unknown": eng.w.tau_unknown, "tau_known": eng.w.tau_known})
        print(name, {m: rows[-1][m] for m in METRICS}, f"({time.time() - t0:.0f}s)", flush=True)
    out = resolve(cfg["paths"]["experiments_dir"]) / "ablation.csv"
    import csv
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", out)


if __name__ == "__main__":
    main()
