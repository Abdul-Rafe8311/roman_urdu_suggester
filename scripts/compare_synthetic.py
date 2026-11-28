"""Before/after comparison of two model directories with the same evaluation code (first written for the
synthetic-chat-data retrain; also used for the correction fixes of scripts/tune_fixes.py).

    python scripts/compare_synthetic.py --before artifacts/models_pre_synth --after artifacts/models

Each directory holds lm.pt, char_scorer.pt, engine_config.json and ngram.pkl (a symlink is fine). Measures, on test
data only (nothing here is used for training or tuning):
  * synthetic test typos + variant / English / unknown-word / short-word sets (src/eval/final_eval.py)
  * real typos (data/gold/real_typos.tsv)
  * generated set (data/gold/generated_typos.tsv, built by scripts/eval_generated.py), also split into rows whose
    (noisy, intended) pair does / does not occur among the synthetic chat training pairs
  * variant-aware accuracy next to the strict one (src/eval/variant_scoring.py; targets use the strict one), and for
    1-letter short forms (k) how often the top reading the engine suggests is the intended word
  * next-word top-1 / top-3 (engine suggester) and simulated keystroke savings
and checks the acceptance targets. Writes experiments/synthetic_comparison.csv.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluate import real_typo_eval  # noqa: E402

from src.engine.engine import Engine  # noqa: E402
from src.engine.tune import handled  # noqa: E402
from src.eval import final_eval as F  # noqa: E402
from src.eval import metrics as M  # noqa: E402
from src.eval import run_eval as R  # noqa: E402
from src.eval.variant_scoring import VariantScorer  # noqa: E402
from src.seed import load_config, resolve, set_seed  # noqa: E402

# (metric, target description, check) -- the acceptance table of docs/results_for_slides.md plus the engine's
# configured validation constraints (configs/default.yaml: engine.*)
TARGETS = {
    "synthetic_accuracy": (">= 0.80", lambda v: v >= 0.80),
    "false_correction_rate": ("< 0.03 (config: <= 0.02)", lambda v: v <= 0.02),
    "variant_false_correction_rate": ("< 0.03", lambda v: v < 0.03),
    "english_common_keep_rate": ("> 0.97", lambda v: v > 0.97),
    "english_keep_rate": (">= 0.82 (config english_keep_min)", lambda v: v >= 0.82),
    "oov_change_rate": ("<= 0.54 (config oov_change_max)", lambda v: v <= 0.54),
    "short_word_accuracy": (">= 0.52 (config short_word_min)", lambda v: v >= 0.52),
    "nextword_top3": ("> n-gram top-3 (0.2881)", lambda v: v > 0.2881),
}


def generated_eval(eng: Engine, rows: list[dict], seen: set[tuple[str, str]], rw_min: int, vs: VariantScorer) -> dict:
    groups: dict[str, list[bool]] = {"all": [], "seen_pair": [], "unseen_pair": [], "nonword": [], "realword": []}
    by_type: dict[str, list[bool]] = {}
    preds, short_hits = [], []
    for r in rows:
        pred = eng.correct_word(r["noisy"], r["context"].split())
        preds.append((r["noisy"], r["intended"], pred))
        ok = pred == r["intended"]
        if pred == r["noisy"] and r["noisy"] in eng.short_forms:
            opts = eng.short_form_suggestions(r["noisy"], r["context"].split()[-4:])
            short_hits.append(bool(opts) and opts[0]["word"] == r["intended"])
        groups["all"].append(ok)
        groups["seen_pair" if (r["noisy"], r["intended"]) in seen else "unseen_pair"].append(ok)
        groups["realword" if eng.freq.get(r["noisy"], 0) >= rw_min else "nonword"].append(ok)
        by_type.setdefault(r["error_type"], []).append(ok)
    out = {}
    for k, v in list(groups.items()) + [(f"type_{t}", v) for t, v in by_type.items()]:
        out[f"generated_{k}_accuracy"] = sum(v) / max(1, len(v))
        out[f"generated_{k}_n"] = len(v)
    va = vs.accuracy(preds)
    out["generated_all_accuracy_variant_aware"] = va["accuracy_variant_aware"]
    out["generated_all_accuracy_handled"] = sum(handled(eng, n, c, p) for n, c, p in preds) / max(1, len(preds))
    out["generated_short_form_top1_suggestion"] = sum(short_hits) / max(1, len(short_hits))
    out["generated_short_form_n"] = len(short_hits)
    return out


def evaluate_dir(cfg: dict, models: Path, d: dict, gen_rows: list[dict], seen: set) -> dict:
    c = copy.deepcopy(cfg)
    c["paths"]["models_dir"] = str(models)
    eng = Engine.load(c, with_ngram=True)
    out: dict[str, float] = {}
    res = F.eval_engine(eng, d, c)
    out.update({("synthetic_accuracy" if k == "accuracy" else k): v for k, v in res.items()})
    real = real_typo_eval(eng, resolve(c["paths"]["gold_dir"])) or {}
    out.update({f"real_{k}": v for k, v in real.items()})
    rp = resolve(c["paths"]["gold_dir"]) / "real_typos.tsv"
    if rp.exists():
        rr = [r for r in csv.DictReader(open(rp, encoding="utf-8"), delimiter="\t") if r["noisy"].strip()]
        out["real_accuracy_handled"] = sum(handled(eng, r["noisy"].lower(), r["intended"].lower(),
                                                   eng.correct_word(r["noisy"].lower(), r["context"].lower().split()))
                                           for r in rr) / max(1, len(rr))
    out.update(generated_eval(eng, gen_rows, seen, c["eval"].get("real_word_min_count", 1000), VariantScorer.load(c)))
    for k, v in F.eval_suggest(eng, d, c).items():
        metric, subset = k.split("@")
        out[f"nextword_{metric}" + ("" if subset == "test" else f"_{subset}")] = v
    ks = M.keystroke_savings(d["sentences"][:300], lambda cx, p, k: [w for w, _ in eng.suggester.suggest(cx, p, k)], 3)
    out["keystroke_savings_pct"] = ks["savings_pct"]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", type=Path, required=True)
    ap.add_argument("--after", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    cfg = load_config()
    set_seed(cfg["seed"])
    d = F.load_eval_data(cfg)
    with open(resolve(cfg["paths"]["gold_dir"]) / "generated_typos.tsv", encoding="utf-8") as f:
        gen_rows = list(csv.DictReader(f, delimiter="\t"))
    seen = {(n, c) for n, c, _, _ in R.read_typo_rows(resolve(cfg["char_scorer"]["chat_pairs"]))}
    res = {tag: evaluate_dir(cfg, p.resolve(), d, gen_rows, seen) for tag, p in (("before", args.before), ("after", args.after))}
    rows = []
    for k in res["before"]:
        b, a = res["before"][k], res["after"].get(k)
        t = TARGETS.get(k)
        rows.append({"metric": k, "before": round(b, 4), "after": round(a, 4), "delta": round(a - b, 4),
                     "target": t[0] if t else "", "before_ok": (t[1](b) if t else ""), "after_ok": (t[1](a) if t else "")})
    out = args.out or resolve(cfg["paths"]["experiments_dir"]) / "synthetic_comparison.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        if not r["metric"].endswith("_n"):
            print(f"{r['metric']:<40}{r['before']:>10}{r['after']:>10}{r['delta']:>+10.4f}  {r['target']} "
                  f"{'' if r['target'] == '' else ('OK' if r['after_ok'] else 'FAIL')}")
    print("wrote", out)
    print(json.dumps({"all_targets_hold_after": all(r["after_ok"] for r in rows if r["target"])}))


if __name__ == "__main__":
    main()
