"""M4: train the char-level BiGRU candidate scorer (resumable) and compare it with edit-distance ranking on val/test.

Comparison protocol: for every synthetic typo whose noisy form is NOT a vocabulary word, candidates are the
edit-distance (<=2) neighbours in the vocabulary. Each ranker picks one; a miss is counted when the intended word is
not among the candidates (identical candidate sets for all rankers).
"""
from __future__ import annotations

import argparse
import math
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402

from src.data.typos import drop_vowels  # noqa: E402
from src.data.vocab import read_vocab  # noqa: E402
from src.eval import metrics as M  # noqa: E402
from src.eval import run_eval as R  # noqa: E402
from src.models.char_scorer import build_training_set_parallel, load_scorer, train_scorer  # noqa: E402
from src.models.edit_corrector import SymSpell  # noqa: E402
from src.seed import get_device, load_config, resolve, set_seed  # noqa: E402


def rank_compare(model, sym, rows, w_freq: float):
    """Top-1 accuracy of edit ranking, char scorer, and char scorer + log-frequency over OOV typos."""
    res = {"edit": 0, "char": 0, "char_freq": 0, "n": 0, "recall": 0}
    for noisy, clean, t, _ in rows:
        if t == "none" or noisy in sym.freq:
            continue
        res["n"] += 1
        cands = sym.candidates(noisy, 2)
        if not cands:
            continue
        names = [c for c, _, _ in cands]
        if clean in names:
            res["recall"] += 1
        res["edit"] += names[0] == clean
        lg = model.score(noisy, names)
        res["char"] += names[int(lg.argmax())] == clean
        lf = lg + w_freq * torch.tensor([math.log(f) for _, _, f in cands])
        res["char_freq"] += names[int(lf.argmax())] == clean
    n = max(1, res["n"])
    return {"oov_typos": res["n"], "candidate_recall": res["recall"] / n, "edit_top1": res["edit"] / n,
            "char_top1": res["char"] / n, "char_freq_top1": res["char_freq"] / n}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--fresh-data", action="store_true", help="rebuild the cached candidate sets")
    ap.add_argument("--ckpt-dir", type=Path, help="checkpoint dir (default: paths.checkpoints_dir)")
    ap.add_argument("--out-model", type=Path, help="where char_best.pt is copied (default: models_dir/char_scorer.pt)")
    ap.add_argument("--no-test", action="store_true", help="report validation splits only (keep test for one final check)")
    args = ap.parse_args()
    cfg = load_config()
    set_seed(cfg["seed"])
    P, c = cfg["paths"], cfg["char_scorer"]
    proc, vdir, ck = resolve(P["processed_dir"]), resolve(P["vocab_dir"]), args.ckpt_dir or resolve(P["checkpoints_dir"])
    device = get_device(cfg["device"])
    sym = SymSpell(read_vocab(vdir / "vocab.tsv"), cfg["engine"]["max_edit_distance"])
    state = {"train_seconds": 0.0, "best": float("nan")}
    if not args.eval_only:
        t0 = time.time()
        import pickle
        over, n_multi = c.get("oversample_types", {}) or {}, c.get("multi_vowel_drop_pairs", 0)
        tag = f"{c['max_train_pairs']}_n{c['negatives']}" + "".join(f"_{t}{k}" for t, k in sorted(over.items())) + \
            (f"_mvd{n_multi}" if n_multi else "")
        cache = resolve(P["interim_dir"]) / f"char_examples_{tag}.pkl"
        if cache.exists() and not args.fresh_data:
            ex, vex = pickle.load(open(cache, "rb"))
            print(f"loaded cached listwise examples from {cache}", flush=True)
        else:
            tr = R.read_typo_rows(proc / "typo_train.tsv")[: c["max_train_pairs"]]
            va = R.read_typo_rows(proc / "typo_val.tsv")[:20000]
            rows_v = read_vocab(vdir / "vocab.tsv")
            pairs = [(n, cl) for n, cl, _, _ in tr]
            for t, k in over.items():   # extra copies of hard error types (negatives are re-sampled per copy)
                pairs += [(n, cl) for n, cl, et, _ in tr if et == t] * int(k)
            if n_multi:                 # SMS-style 2-vowel drops of train clean words (train split only)
                import random
                rng = random.Random(cfg["seed"] + 7)
                cleans = [cl for _, cl, et, _ in tr if et != "none" and len(cl) >= 4]
                extra = []
                while len(extra) < n_multi and cleans:
                    w = rng.choice(cleans)
                    nz = drop_vowels(w, rng, 2)
                    if nz != w:
                        extra.append((nz, w))
                pairs += extra
            print(f"{len(pairs):,} training pairs ({len(tr):,} base + oversampled {over} + {n_multi:,} multi-vowel-drop)",
                  flush=True)
            ex = build_training_set_parallel(pairs, rows_v, 2, c["negatives"], cfg["seed"])
            print(f"built {len(ex):,} train examples in {time.time() - t0:.0f}s", flush=True)
            vex = build_training_set_parallel([(n, cl) for n, cl, _, _ in va], rows_v, 2, c["negatives"], cfg["seed"] + 1,
                                              chunk=2500)
            pickle.dump((ex, vex), open(cache, "wb"))
        chat, rep = c.get("chat_pairs"), int(c.get("chat_repeat", 0) or 0)
        if chat and rep > 0:  # Claude-written chat-style typo pairs (data/synthetic, built by scripts/build_synthetic.py)
            cr = [(n, cl) for n, cl, _, _ in R.read_typo_rows(resolve(chat))]
            cv = [(n, cl) for n, cl, _, _ in R.read_typo_rows(resolve(c["chat_val_pairs"]))]
            rows_v = read_vocab(vdir / "vocab.tsv")
            ex = ex + build_training_set_parallel(cr * rep, rows_v, 2, c["negatives"], cfg["seed"] + 21, chunk=5000)
            vex = vex + build_training_set_parallel(cv, rows_v, 2, c["negatives"], cfg["seed"] + 22, chunk=1000)
            print(f"added {len(cr):,} chat pairs x{rep} and {len(cv):,} chat val pairs", flush=True)
        print(f"{len(ex):,} train / {len(vex):,} val listwise examples ready ({time.time() - t0:.0f}s)", flush=True)
        state = train_scorer(cfg, ex, vex, ck, device, resume=not args.fresh, log=lambda s: print(s, flush=True))
        dest = args.out_model or resolve(P["models_dir"]) / "char_scorer.pt"
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ck / "char_best.pt", dest)
    model = load_scorer(ck / "char_best.pt")
    rows = []
    # frequency weight chosen on VALIDATION only
    val = R.read_typo_rows(proc / "typo_val.tsv")[:5000]
    best_w, best_a = 0.0, -1
    for w in (0.0, 0.1, 0.2, 0.4, 0.8):
        a = rank_compare(model, sym, val, w)["char_freq_top1"]
        if a > best_a:
            best_w, best_a = w, a
    print("freq weight chosen on val:", best_w, flush=True)
    splits = {"val": proc / "typo_val.tsv"} if args.no_test else {"val": proc / "typo_val.tsv", "test": proc / "typo_test.tsv"}
    if c.get("chat_val_pairs"):
        splits["chat_val"] = resolve(c["chat_val_pairs"])
    for split, path in splits.items():
        r = rank_compare(model, sym, R.read_typo_rows(path)[:10000], best_w)
        print(split, r, flush=True)
        for k, v in r.items():
            rows.append({"model": "char_scorer_vs_edit", "task": "candidate_ranking", "metric": k,
                         "value": round(v, 4), "subset": f"synthetic_{split}",
                         "notes": f"OOV typos only; freq weight {best_w} (val-tuned)"})
    rows.append({"model": "char_scorer", "task": "performance", "metric": "model_size_mb",
                 "value": round(M.dir_size_mb(ck / "char_best.pt"), 2), "subset": "", "notes": "fp32 checkpoint"})
    M.write_results(resolve(P["experiments_dir"]) / ("char_results_val.csv" if args.no_test else "char_results.csv"), rows)
    M.log_experiment(resolve(P["experiments_dir"]) / "log.csv", f"char-{time.strftime('%Y%m%d-%H%M')}", "char_scorer", c,
                     cfg["data"]["dataset_version"], {"val_loss": state.get("best"), "freq_w": best_w},
                     state.get("train_seconds", 0), "eval-only" if args.eval_only else "")


if __name__ == "__main__":
    main()
