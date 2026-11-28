"""Stage 9: never change a correct word into another valid form of itself; tuned on VALIDATION only.

    python scripts/tune_valid_forms.py [--models-dir artifacts/models] [--out-dir artifacts/models_forms]

Bug: `ye bohot mehnga hai` -> `mehngay`. `mehnga` is an extra correction-dictionary word (dictionary.py): it has a
pseudo-count instead of a corpus count, and the LM cannot score it, so its fixed context score (-14) makes the LM look
5 nats in favour of `mehngay`, which unlocks the rare-word-with-context threshold. Scanning every dictionary word typed
correctly in validation contexts: 2.9% of the extra words are changed (mehnga, achha -> acha, bhej -> bheja,
biryani, cat -> coat), and common vocabulary words are sometimes changed into another valid form of themselves
(aitbar -> aitbaar, afrad -> afraad).

Options (off = the deployed engine):
  * distrust_extra_ctx (rerank.Weights): the root cause. When the typed word is an extra word the LM cannot score,
    its context margin never lowers the threshold (the rare-word and truncation context rules)
and two guards (engine_config.json "valid_forms"):
  * protect_extra: "chat" / "all": extra-dictionary words of the synthetic-chat source / of both sources typed
    exactly are kept
  * min_count: a word seen >= min_count times is not changed into another valid form of itself (rerank.other_form:
    same spelling key, or same stem with another inflectional ending)

Validation rows, scoring and constraints are those of stage 7 (scripts/tune_fixes.py) plus the held-out extra words
typed correctly (`extra_none`); the reference is the deployed engine. Objective: all main / chat / extra rows decided
right (typos fixed or handled, correct words and valid variants kept), where keeping a typed word whose intended word
is only another valid form of it also counts as right (see STRICT_FLOOR). Writes <out-dir>/engine_config.json (other
files symlinked) and experiments/valid_forms_tuning.csv.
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

import tune_fixes  # noqa: E402
from tune_fixes import MIN_GAIN, limits, passes, score, validation_sets  # noqa: E402

from src.engine.engine import Engine  # noqa: E402
from src.engine.rerank import other_form  # noqa: E402
from src.engine.tune import build_cache, handled, predict_cached  # noqa: E402
from src.eval import metrics as M  # noqa: E402
from src.seed import load_config, resolve, set_seed  # noqa: E402

DISTRUST = (0.0, 1.0)   # rerank.Weights.distrust_extra_ctx
PROTECT = ("none", "chat", "all")   # which extra-dictionary words are kept when typed exactly
EXTRA_FORMS = (False, True)          # an extra word is never changed into another valid form of itself
MIN_COUNT = (0, 1000, 5000)          # ... nor any word seen >= min_count times (50 / 200 failed in the first run)
# Strict validation floor for this stage. The policy keeps a typed word that is another valid form of the intended
# word (jahaz for jahaaz), which strict scoring counts as a miss; such rows are credited in the objective (as the
# variant-aware score does) and the floor is the 80% test target + the measured validation-test gap of the deployed
# engine (80.39% vs 80.36%) + a margin, instead of stage 7's 80.3%. The test target itself is unchanged.
STRICT_FLOOR = 0.801


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-dir", default=None)
    ap.add_argument("--out-dir", default="artifacts/models_forms")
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
    eng = Engine.load(cfg)   # deployed config (stages 1-8)
    eng.protected_extra, eng.valid_form_min, eng.extra_forms = set(), 0, False
    from src.engine.dictionary import load_extra_words
    chat_words = eng.extra & set(load_extra_words({"sources": ["chat"], "min_len": 1}, resolve(P["vocab_dir"]),
                                                  resolve(P.get("synthetic_dir", "data/synthetic")) / "chat_train.txt",
                                                  set(eng.vocab.stoi)))
    protect_sets = {"none": set(), "chat": chat_words, "all": set(eng.extra)}
    t0 = time.time()
    sets, n_typo = validation_sets(cfg, eng)
    caches = {k: build_cache(eng, v) for k, v in sets.items()}
    print({k: len(v) for k, v in sets.items()}, f"cached in {time.time() - t0:.0f}s", flush=True)
    lim = limits(conf, cfg["engine"])

    n_all = sum(len(sets[k]) for k in ("main", "chat", "extra", "extra_none"))

    def forms_credit(w) -> tuple[int, int]:
        """Rows kept as typed whose intended word is only another valid form of the typed (dictionary) word; and how
        many of them are main-file typo rows."""
        tot = main = 0
        for k in ("main", "chat", "extra"):
            for i, (n, c, p) in enumerate(predict_cached(eng, caches[k], w, rules=True)):
                if n != c and p == n and not handled(eng, n, c, p) and n in eng.freq and other_form(n, c):
                    tot += 1
                    main += k == "main" and i < n_typo
        return tot, main

    rows, ref, best = [], None, None
    base = eng.w
    tune_fixes.STRICT_FLOOR = STRICT_FLOOR   # used by passes()
    n_main_typos = sum(n != c for n, c, _ in sets["main"][:n_typo])
    for dist, protect, xf, minc in itertools.product(DISTRUST, PROTECT, EXTRA_FORMS, MIN_COUNT):
        eng.protected_extra, eng.extra_forms, eng.valid_form_min = protect_sets[protect], xf, minc
        w = type(base).from_dict({**base.to_dict(), "distrust_extra_ctx": dist})
        r = score(eng, caches, w, n_typo)
        tot, main = forms_credit(w)
        r["pooled_forms"] = r["pooled_all"] + tot / n_all
        r["main_forms"] = r["main_handled"] + main / max(1, n_main_typos)
        if ref is None:
            ref = r
            print("deployed (guards off):", {k: round(v, 4) for k, v in r.items()}, flush=True)
        # stage-7 limits, with the form-aware main accuracy in place of the handled one
        ok = passes({**r, "main_handled": r["main_forms"]}, {**ref, "main_handled": ref["main_forms"]}, lim)
        rows.append({"distrust_extra_ctx": dist, "protect_extra": protect, "extra_forms": xf, "min_count": minc, **{k: round(v, 4) for k, v in r.items()}, "ok": ok})
        if ok and (best is None or r["pooled_forms"] > best[4]["pooled_forms"] + MIN_GAIN):
            best = (dist, protect, xf, minc, r)
    with open(resolve(P["experiments_dir"]) / "valid_forms_tuning.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    dist, protect, xf, minc, r = best
    print("best:", {"distrust_extra_ctx": dist, "protect_extra": protect, "extra_forms": xf, "min_count": minc}, {k: round(v, 4) for k, v in r.items()}, flush=True)
    print("delta vs deployed:", {k: round(r[k] - ref[k], 4) for k in r}, flush=True)
    out = resolve(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for p in models.iterdir():
        if p.name != "engine_config.json" and not (out / p.name).exists():
            (out / p.name).symlink_to(p.resolve())
    new = {**conf, "weights": {**conf["weights"], "distrust_extra_ctx": dist},
           "valid_forms": ({"protect_extra": protect, "extra_forms": xf, "min_count": minc}
                           if (protect != "none" or xf or minc) else None),
           "val_valid_forms": {k: round(v, 4) for k, v in r.items()},
           "val_valid_forms_baseline": {k: round(v, 4) for k, v in ref.items()}}
    (out / "engine_config.json").write_text(json.dumps(new, indent=2))
    M.log_experiment(resolve(P["experiments_dir"]) / "log.csv", f"engine-forms-{time.strftime('%Y%m%d-%H%M')}",
                     "engine", {"distrust_extra_ctx": dist, "protect_extra": protect, "extra_forms": xf, "min_count": minc}, cfg["data"]["dataset_version"], r,
                     time.time() - t0, "stage 9, validation-only tuning")
    print("wrote", out / "engine_config.json")


if __name__ == "__main__":
    main()
