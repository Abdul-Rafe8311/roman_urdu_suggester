"""Stage 7: tune the correction fixes on VALIDATION data only, on top of the stage-1..6 weights (tune_engine.py).

    python scripts/tune_fixes.py [--models-dir artifacts/models] [--out-dir artifacts/models_fixes]

Options searched (the first value of each reproduces the engine before the fixes):
  * extra correction dictionary (src/engine/dictionary.py): none / English list / synthetic-chat words / both, with
    pseudo-count `count`, and the context score `ctx` that replaces the LM log-probability for those words
  * max_cands: candidates kept per word (15 / 30)
  * tau_abbrev_weak (rerank.py): threshold for dropped-vowel chat forms (krna -> karna) when the LM context does not
    clear abbrev_margin; 0 = the old rule (tau_known)

Validation rows: the main typo + valid-variant rows and the short-word, English and unknown-word rows of stage 6, plus
data/synthetic/chat_typos_val.tsv (Claude-generated chat typos; chat words and dropped-vowel short forms, which the
formal-text validation set barely contains). Objective: typo accuracy pooled over the main and chat rows.
Constraints: the stage-6 limits (English keep, unknown-word change, short-word accuracy, unchanged-word and variant
FCR caps) and, against the engine without the fixes, main FCR and unchanged-word FCR at most FCR_TOLERANCE higher,
main accuracy at most MAIN_ACC_DROP lower and the FCR on unchanged chat words at most CHAT_FCR_TOLERANCE higher.
A setting replaces the current best only if it improves the objective by more than MIN_GAIN.

Writes <out-dir>/engine_config.json (other model files are symlinked from --models-dir) and
experiments/fixes_tuning.csv. Deploy only after the one-time test check (scripts/compare_synthetic.py --before
<models-dir> --after <out-dir>) shows every acceptance target holds.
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

from tune_engine import SHORT_ROWS, english_val_words  # noqa: E402

from src.data.typos import make_short_pairs  # noqa: E402
from src.engine.dictionary import load_extra_words  # noqa: E402
from src.engine.engine import MAX_CANDS, Engine  # noqa: E402
from src.engine.rerank import Weights  # noqa: E402
from src.engine.tune import build_cache, predict_cached  # noqa: E402
from src.eval import final_eval as F  # noqa: E402
from src.eval import metrics as M  # noqa: E402
from src.eval import run_eval as R  # noqa: E402
from src.seed import load_config, resolve, set_seed  # noqa: E402

DICTS = [(), ("english",), ("chat",), ("english", "chat")]
COUNTS = (3, 11, 50)
CANDS = (MAX_CANDS, 30)
CTXS = (-14.0, -12.0, -10.0, -8.0)
TAU_WEAK = (0.0, 0.5, 0.6, 0.7, 0.8)
FCR_TOLERANCE = 0.001
MAIN_ACC_DROP = 0.002
CHAT_FCR_TOLERANCE = 0.01   # ~1.7 of the 166 unchanged chat validation words
MIN_GAIN = 0.0005           # ~5 of ~10,900 pooled typo rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-dir", default=None)
    ap.add_argument("--out-dir", default="artifacts/models_fixes")
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    cfg = load_config()
    if args.models_dir:
        cfg["paths"]["models_dir"] = args.models_dir
    set_seed(cfg["seed"])
    P, E, seed = cfg["paths"], cfg["engine"], cfg["seed"]
    models, vdir, proc = resolve(P["models_dir"]), resolve(P["vocab_dir"]), resolve(P["processed_dir"])
    conf = json.loads((models / "engine_config.json").read_text())
    base = Weights.from_dict({**conf["weights"], "tau_abbrev_weak": 0.0})
    eng = Engine.load(cfg)
    eng.w = base
    t0 = time.time()

    # ---- validation rows (as tune_engine.py stage 6, plus the chat validation typos)
    typo = [(n, c, p) for n, c, _, p in R.read_typo_rows(proc / "typo_val.tsv")][:12000]
    var = [(w, w, p) for w, _, p in R.read_variant_rows(proc / "variant_val.tsv")]
    val_lines = R.read_lines(resolve(P["interim_dir"]) / "val.txt")
    short = [(n, c, p) for n, c, _, p in make_short_pairs(val_lines, eng.function_words, SHORT_ROWS, seed)]
    ev = english_val_words(vdir)
    ctxs = F.contexts(M.sample(val_lines, cfg["eval"]["test_sentences"], seed), len(ev), seed)
    english = [(x, x, " ".join(ctxs[i % len(ctxs)])) for i, x in enumerate(ev)]
    oov = [(x, x, " ".join(p)) for x, p in F.oov_tokens(val_lines, set(eng.vocab.itos[3:]), 1500, seed)]
    chat = [(n.lower(), c.lower(), p.lower()) for n, c, _, p in
            R.read_typo_rows(resolve(cfg["char_scorer"]["chat_val_pairs"]))]
    sets = {"main": typo + var, "short": short, "english": english, "oov": oov, "chat": chat}
    n_typo = len(typo)
    print({k: len(v) for k, v in sets.items()}, flush=True)

    none_cap = 0.8 * E.get("none_fcr_limit", 0.02)
    var_cap = E.get("variant_fcr_val_max", 0.8 * E.get("variant_fcr_limit", 0.03))
    eng_min, oov_max = conf.get("english_keep_constraint", 0.835), conf.get("oov_change_constraint", 0.5)
    short_min = conf.get("short_word_constraint", 0.0)

    def score(caches, w) -> dict:
        pr = {k: predict_cached(eng, c, w, rules=True) for k, c in caches.items()}
        main = pr["main"]
        m = M.correction_metrics(main)
        none = [p != n for n, c, p in main[:n_typo] if n == c]
        vv = [p != n for n, _, p in main[n_typo:]]
        ct = [p == c for n, c, p in pr["chat"] if n != c]
        cn = [p != n for n, c, p in pr["chat"] if n == c]
        typo_ok = sum(p == c for n, c, p in main[:n_typo] if n != c)
        return {"main_accuracy": m["accuracy"], "main_fcr": m["false_correction_rate"],
                "none_fcr": sum(none) / max(1, len(none)), "variant_fcr": sum(vv) / max(1, len(vv)),
                "short_accuracy": sum(p == c for _, c, p in pr["short"]) / max(1, len(pr["short"])),
                "english_keep_rate": sum(p == n for n, _, p in pr["english"]) / max(1, len(pr["english"])),
                "oov_change_rate": sum(p != n for n, _, p in pr["oov"]) / max(1, len(pr["oov"])),
                "chat_accuracy": sum(ct) / max(1, len(ct)), "chat_fcr": sum(cn) / max(1, len(cn)),
                "pooled_accuracy": (typo_ok + sum(ct)) / max(1, m["n_typos"] + len(ct))}

    def set_ctx(caches, v):
        for c in caches.values():
            for _, _, f, _ in c:
                if f is not None:
                    for i, w in enumerate(f.candidates):
                        if w in eng.extra:
                            f.ctx[i] = v

    rows, ref = [], None
    best = None
    for dic, count, cands in itertools.product(DICTS, COUNTS, CANDS):
        if not dic and count != COUNTS[0]:
            continue   # count is meaningless without extra words
        spec = {"sources": list(dic), "count": count, "min_len": 3} if dic else None
        extra = load_extra_words(spec, vdir, resolve(P.get("synthetic_dir", "data/synthetic")) / "chat_train.txt",
                                 set(eng.vocab.stoi))
        eng.configure_dictionary(extra, None, cands)
        t1 = time.time()
        caches = {k: build_cache(eng, v) for k, v in sets.items()}
        print(f"dictionary={'+'.join(dic) or 'none'} count={count} max_cands={cands}: {len(extra)} extra words, "
              f"cached in {time.time() - t1:.0f}s", flush=True)
        for ctx in (CTXS if dic else (None,)):
            if ctx is not None:
                set_ctx(caches, ctx)
            for tw in TAU_WEAK:
                w = Weights.from_dict({**base.to_dict(), "tau_abbrev_weak": tw})
                r = score(caches, w)
                if ref is None:
                    ref = r   # first setting = the engine without the fixes
                    print("baseline (no fixes):", {k: round(v, 4) for k, v in r.items()}, flush=True)
                ok = (r["english_keep_rate"] >= eng_min and r["oov_change_rate"] <= oov_max
                      and r["short_accuracy"] >= short_min and r["none_fcr"] <= none_cap and r["variant_fcr"] <= var_cap
                      and r["main_fcr"] <= max(0.8 * E["target_false_correction_rate"], ref["main_fcr"])
                      and r["main_fcr"] <= ref["main_fcr"] + FCR_TOLERANCE
                      and r["none_fcr"] <= ref["none_fcr"] + FCR_TOLERANCE
                      and r["main_accuracy"] >= ref["main_accuracy"] - MAIN_ACC_DROP
                      and r["chat_fcr"] <= ref["chat_fcr"] + CHAT_FCR_TOLERANCE)
                setting = {"dictionary": "+".join(dic) or "none", "count": count if dic else "", "max_cands": cands,
                           "ctx": ctx if dic else "", "tau_abbrev_weak": tw}
                rows.append({**setting, **{k: round(v, 4) for k, v in r.items()}, "ok": ok})
                if ok and (best is None or r["pooled_accuracy"] > best[2]["pooled_accuracy"] + MIN_GAIN):
                    best = (setting, (spec, ctx, cands, tw), r)
    if best is None:
        raise SystemExit("no setting met the constraints (not even the baseline): inspect experiments/fixes_tuning.csv")

    exp = resolve(P["experiments_dir"]) / "fixes_tuning.csv"
    with open(exp, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    setting, (spec, ctx, cands, tw), r = best
    print("best:", setting, {k: round(v, 4) for k, v in r.items()}, flush=True)
    print("delta vs baseline:", {k: round(r[k] - ref[k], 4) for k in r}, flush=True)

    out = resolve(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for p in models.iterdir():
        if p.name != "engine_config.json" and not (out / p.name).exists():
            (out / p.name).symlink_to(p.resolve())
    new = {**conf, "weights": {**conf["weights"], "tau_abbrev_weak": tw}, "max_cands": cands,
           "dictionary": ({**spec, "ctx": ctx} if spec else None),
           "val_fixes": {k: round(v, 4) for k, v in r.items()}, "val_fixes_baseline": {k: round(v, 4) for k, v in ref.items()}}
    (out / "engine_config.json").write_text(json.dumps(new, indent=2))
    M.log_experiment(resolve(P["experiments_dir"]) / "log.csv", f"engine-fixes-{time.strftime('%Y%m%d-%H%M')}",
                     "engine", setting, cfg["data"]["dataset_version"], r, time.time() - t0,
                     "stage 7, validation-only tuning")
    print("wrote", out / "engine_config.json", "and", exp)


if __name__ == "__main__":
    main()
