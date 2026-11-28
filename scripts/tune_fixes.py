"""Stage 7: tune the correction fixes on VALIDATION data only, on top of the stage-1..6 weights (tune_engine.py).

    python scripts/tune_fixes.py [--models-dir artifacts/models] [--out-dir artifacts/models_fixes]

Options searched (the first value of each reproduces the engine before the fixes):
  * extra correction dictionary (src/engine/dictionary.py): none / English list / synthetic-chat words / both, with
    pseudo-count `count`, the context score `ctx` that replaces the LM log-probability for those words, and
    tau_extra (rerank.py): the minimum confidence for changing a word INTO an extra word
  * chat skeleton spellings (Engine.set_short_spellings: krna, krta, bht): off, or kept-and-suggested for vocabulary
    words seen >= min_count times whose cluster-filling expansion is >= ratio times as frequent

Validation rows: the main typo + valid-variant rows and the short-word, English and unknown-word rows of stage 6;
data/synthetic/chat_typos_val.tsv; and HELD-OUT extra-word typos: one synthetic typo for each word of a seeded
EXTRA_VAL_FRAC slice of the English + chat extra words, excluding the char scorer's training targets and every word in
data/gold/ (src/engine/dictionary.py heldout_typo_rows). Without these rows validation cannot reward fix 1: every
other validation typo has its target in the vocabulary already.

Scoring: a row is HANDLED when the output is the intended word, or when a kept chat skeleton spelling offers the
intended word among its suggestions (src/engine/tune.py handled). Objective: handled accuracy pooled over the main,
chat and held-out extra typo rows. Constraints: English keep >= the stage-6 limit (0.835), unknown-word change,
short-word accuracy and the unchanged-word / variant FCR caps of stage 6; against the engine without the fixes, main
FCR and unchanged-word FCR at most FCR_TOLERANCE higher, handled main accuracy at most MAIN_ACC_DROP lower, chat FCR at
most CHAT_FCR_TOLERANCE higher; and STRICT main accuracy >= STRICT_FLOOR, so the >= 80% synthetic-accuracy test target
(strict scoring) keeps a margin. A setting replaces the current best only if it gains more than MIN_GAIN.

Writes <out-dir>/engine_config.json (other model files are symlinked from --models-dir) and
experiments/fixes_tuning.csv. Deploy only after the one-time test check (scripts/compare_synthetic.py --before
<models-dir> --after <out-dir>) shows every acceptance target holds.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import re
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from tune_engine import SHORT_ROWS, english_val_words  # noqa: E402

from src.data.typos import make_short_pairs  # noqa: E402
from src.engine.dictionary import heldout_typo_rows, load_extra_words  # noqa: E402
from src.engine.engine import MAX_CANDS, Engine  # noqa: E402
from src.engine.rerank import Weights  # noqa: E402
from src.engine.tune import build_cache, handled, predict_cached  # noqa: E402
from src.eval import final_eval as F  # noqa: E402
from src.eval import metrics as M  # noqa: E402
from src.eval import run_eval as R  # noqa: E402
from src.seed import load_config, resolve, set_seed  # noqa: E402

DICTS = [(), ("english",), ("chat",), ("english", "chat")]
COUNTS = (3, 11, 50)
CANDS = (MAX_CANDS,)              # 30 was tried in the first stage-7 run: -0.5 pts main validation accuracy
CTXS = (-14.0, -12.0, -10.0, -8.0)
TAU_EXTRA = (0.0, 0.5, 0.7, 0.9, 0.97)
SHORT = [(0, 0.0), (20, 5.0), (20, 20.0), (40, 5.0), (40, 20.0), (100, 20.0), (200, 20.0)]   # (min_count, ratio)
EXTRA_VAL_FRAC = 0.25
FCR_TOLERANCE = 0.001
MAIN_ACC_DROP = 0.002
CHAT_FCR_TOLERANCE = 0.01   # ~1.7 of the 166 unchanged chat validation words
STRICT_FLOOR = 0.803        # 0.80 test target + 0.002 (validation - test gap of the deployed engine) + 0.001
MIN_GAIN = 0.0005


def gold_words(gold_dir: Path) -> set[str]:
    """Every token of every file in data/gold/ (test / evaluation sets), excluded from the held-out extra-word rows."""
    tok = re.compile(r"[a-z]+")
    out: set[str] = set()
    for p in gold_dir.iterdir():
        if p.suffix in (".tsv", ".csv") and p.is_file():
            out |= set(tok.findall(p.read_text(encoding="utf-8", errors="ignore").lower()))
    return out


def validation_sets(cfg: dict, eng: Engine) -> tuple[dict, int]:
    """All stage-7 validation row sets (see the module docstring) and the number of main typo-file rows."""
    P, seed = cfg["paths"], cfg["seed"]
    vdir, proc = resolve(P["vocab_dir"]), resolve(P["processed_dir"])
    syn = resolve(P.get("synthetic_dir", "data/synthetic"))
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
    all_extra = set(load_extra_words({"sources": ["english", "chat"], "min_len": 3}, vdir, syn / "chat_train.txt",
                                     set(eng.vocab.stoi)))
    trained = {c for _, c, _, _ in R.read_typo_rows(resolve(cfg["char_scorer"]["chat_pairs"]))}
    chat_ctx: dict[str, list[str]] = {}
    for s in R.read_lines(syn / "chat_val.txt"):
        w = s.split()
        for i, x in enumerate(w):
            chat_ctx.setdefault(x, w[max(0, i - 4):i])
    extra_val = heldout_typo_rows(all_extra, trained | gold_words(resolve(P["gold_dir"])), EXTRA_VAL_FRAC, seed,
                                  cfg["typos"]["error_probs"], chat_ctx, ctxs)
    # the same held-out extra words typed correctly: must be kept (stage 9, tune_valid_forms.py)
    extra_none = [(c, c, p) for _, c, p in extra_val]
    sets = {"main": typo + var, "short": short, "english": english, "oov": oov, "chat": chat, "extra": extra_val,
            "extra_none": extra_none}
    return sets, len(typo)


def limits(conf: dict, E: dict) -> dict:
    """Absolute validation limits of stage 6 (configs/default.yaml engine.* and the stage-6 constraints)."""
    return {"none_cap": 0.8 * E.get("none_fcr_limit", 0.02),
            "var_cap": E.get("variant_fcr_val_max", 0.8 * E.get("variant_fcr_limit", 0.03)),
            "eng_min": conf.get("english_keep_constraint", 0.835), "oov_max": conf.get("oov_change_constraint", 0.5),
            "short_min": conf.get("short_word_constraint", 0.0)}


def passes(r: dict, ref: dict, lim: dict) -> bool:
    """Stage-6 limits, no regression against `ref` (the engine before this stage), and the strict floor."""
    return (r["english_keep_rate"] >= lim["eng_min"] and r["oov_change_rate"] <= lim["oov_max"]
            and r["short_accuracy"] >= lim["short_min"] and r["none_fcr"] <= lim["none_cap"]
            and r["variant_fcr"] <= lim["var_cap"]
            and r["main_fcr"] <= ref["main_fcr"] + FCR_TOLERANCE and r["none_fcr"] <= ref["none_fcr"] + FCR_TOLERANCE
            and r["main_handled"] >= ref["main_handled"] - MAIN_ACC_DROP and r["main_accuracy"] >= STRICT_FLOOR
            and r["chat_fcr"] <= ref["chat_fcr"] + CHAT_FCR_TOLERANCE)


def score(eng: Engine, caches: dict, w: Weights, n_typo: int) -> dict:
    pr = {k: predict_cached(eng, c, w, rules=True) for k, c in caches.items()}
    main = pr["main"]
    m = M.correction_metrics(main)
    mt = [(n, c, p) for n, c, p in main[:n_typo] if n != c]
    none = [p != n for n, c, p in main[:n_typo] if n == c]
    vv = [p != n for n, _, p in main[n_typo:]]
    ct = [(n, c, p) for n, c, p in pr["chat"] if n != c]
    cn = [p != n for n, c, p in pr["chat"] if n == c]
    xt = pr["extra"]
    xn = [p != n for n, _, p in pr.get("extra_none", [])]
    h = lambda rows: sum(handled(eng, n, c, p) for n, c, p in rows)   # noqa: E731
    # every main / chat / extra row: typos fixed (or handled), correct words and valid variants kept
    keep_ok = (len(none) - sum(none)) + (len(vv) - sum(vv)) + (len(cn) - sum(cn)) + (len(xn) - sum(xn))
    n_all = len(mt) + len(ct) + len(xt) + len(none) + len(vv) + len(cn) + len(xn)
    return {"main_accuracy": m["accuracy"], "main_handled": h(mt) / max(1, len(mt)),
            "main_fcr": m["false_correction_rate"],
            "none_fcr": sum(none) / max(1, len(none)), "variant_fcr": sum(vv) / max(1, len(vv)),
            "short_accuracy": sum(p == c for _, c, p in pr["short"]) / max(1, len(pr["short"])),
            "english_keep_rate": sum(p == n for n, _, p in pr["english"]) / max(1, len(pr["english"])),
            "oov_change_rate": sum(p != n for n, _, p in pr["oov"]) / max(1, len(pr["oov"])),
            "chat_accuracy": sum(p == c for _, c, p in ct) / max(1, len(ct)), "chat_handled": h(ct) / max(1, len(ct)),
            "chat_fcr": sum(cn) / max(1, len(cn)),
            "extra_accuracy": sum(p == c for _, c, p in xt) / max(1, len(xt)),
            "extra_fcr": sum(xn) / max(1, len(xn)),
            "pooled_all": (h(mt) + h(ct) + h(xt) + keep_ok) / max(1, n_all),
            "pooled_handled": (h(mt) + h(ct) + h(xt)) / max(1, len(mt) + len(ct) + len(xt))}


def set_extra_ctx(eng: Engine, caches: dict, v: float) -> None:
    """Set the context score of every extra-dictionary candidate in cached features to `v`."""
    for c in caches.values():
        for _, _, f, _ in c:
            if f is not None:
                for i, w in enumerate(f.candidates):
                    if w in eng.extra:
                        f.ctx[i] = v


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
    P, E = cfg["paths"], cfg["engine"]
    models, vdir = resolve(P["models_dir"]), resolve(P["vocab_dir"])
    syn = resolve(P.get("synthetic_dir", "data/synthetic"))
    conf = json.loads((models / "engine_config.json").read_text())
    # stage-8 / 9 knobs (tune_skeleton.py, tune_valid_forms.py, which run after this) are switched off here
    base = Weights.from_dict({**conf["weights"], "tau_abbrev_weak": 0.0, "tau_extra": 0.0, "skel": 0.0,
                              "skel_margin": 0.0, "distrust_extra_ctx": 0.0})
    eng = Engine.load(cfg)
    eng.w = base
    eng.configure_dictionary({})
    eng.set_short_spellings(0)
    eng.protected_extra, eng.extra_forms, eng.valid_form_min = set(), False, 0
    t0 = time.time()

    sets, n_typo = validation_sets(cfg, eng)
    print({k: len(v) for k, v in sets.items()}, flush=True)
    lim = limits(conf, E)

    rows, ref, best = [], None, None
    for dic, count, cands in itertools.product(DICTS, COUNTS, CANDS):
        if not dic and count != COUNTS[0]:
            continue   # count is meaningless without extra words
        spec = {"sources": list(dic), "count": count, "min_len": 3} if dic else None
        extra = load_extra_words(spec, vdir, syn / "chat_train.txt", set(eng.vocab.stoi))
        eng.configure_dictionary(extra, None, cands)
        eng.set_short_spellings(0)
        t1 = time.time()
        caches = {k: build_cache(eng, v) for k, v in sets.items()}
        print(f"dictionary={'+'.join(dic) or 'none'} count={count} max_cands={cands}: {len(extra)} extra words, "
              f"cached in {time.time() - t1:.0f}s", flush=True)
        for (minc, ratio), ctx in itertools.product(SHORT, CTXS if dic else (None,)):
            eng.set_short_spellings(minc, ratio)
            if ctx is not None:
                set_extra_ctx(eng, caches, ctx)
            for te in (TAU_EXTRA if dic else (0.0,)):
                w = Weights.from_dict({**base.to_dict(), "tau_extra": te})
                r = score(eng, caches, w, n_typo)
                if ref is None:
                    ref = r   # first setting = the engine without the fixes
                    print("baseline (no fixes):", {k: round(v, 4) for k, v in r.items()}, flush=True)
                ok = passes(r, ref, lim)
                setting = {"dictionary": "+".join(dic) or "none", "count": count if dic else "", "max_cands": cands,
                           "ctx": ctx if dic else "", "tau_extra": te, "short_min_count": minc,
                           "short_ratio": ratio if minc else "", "short_words": len(eng.short_spellings)}
                rows.append({**setting, **{k: round(v, 4) for k, v in r.items()}, "ok": ok})
                if ok and (best is None or r["pooled_handled"] > best[2]["pooled_handled"] + MIN_GAIN):
                    best = (setting, (spec, ctx, cands, te, minc, ratio), r)
    if best is None:
        raise SystemExit("no setting met the constraints (not even the baseline): inspect experiments/fixes_tuning.csv")

    exp = resolve(P["experiments_dir"]) / "fixes_tuning.csv"
    with open(exp, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    setting, (spec, ctx, cands, te, minc, ratio), r = best
    print("best:", setting, {k: round(v, 4) for k, v in r.items()}, flush=True)
    print("delta vs baseline:", {k: round(r[k] - ref[k], 4) for k in r}, flush=True)

    out = resolve(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for p in models.iterdir():
        if p.name != "engine_config.json" and not (out / p.name).exists():
            (out / p.name).symlink_to(p.resolve())
    new = {**conf, "weights": {**conf["weights"], "tau_abbrev_weak": 0.0, "tau_extra": te, "skel": 0.0,
                               "skel_margin": 0.0, "distrust_extra_ctx": 0.0}, "valid_forms": None, "max_cands": cands,
           "dictionary": ({**spec, "ctx": ctx} if spec else None),
           "short_spelling": ({"min_count": minc, "ratio": ratio, "min_len": 3} if minc else None),
           "val_fixes": {k: round(v, 4) for k, v in r.items()},
           "val_fixes_baseline": {k: round(v, 4) for k, v in ref.items()}}
    (out / "engine_config.json").write_text(json.dumps(new, indent=2))
    M.log_experiment(resolve(P["experiments_dir"]) / "log.csv", f"engine-fixes-{time.strftime('%Y%m%d-%H%M')}",
                     "engine", setting, cfg["data"]["dataset_version"], r, time.time() - t0,
                     "stage 7, validation-only tuning")
    print("wrote", out / "engine_config.json", "and", exp)


if __name__ == "__main__":
    main()
