"""M4: train the GRU language model (resumable) and evaluate it on the same examples as the N-gram baseline.

Resume an interrupted run with the same command (continues from artifacts/checkpoints/lm_last.pt).
Use --fresh to ignore checkpoints.

A different architecture / data mix can be trained side by side without touching the deployed model:
    python scripts/train_lm.py --ckpt-dir artifacts/checkpoints/lm_big --set emb_dim=192 hidden_dim=512 layers=2 \
        --synthetic-repeat 20
With --ckpt-dir the checkpoint is not copied to artifacts/models/lm.pt and the results go to
experiments/lm_results_<dir name>.csv.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402

from src.eval import metrics as M  # noqa: E402
from src.eval import run_eval as R  # noqa: E402
from src.models.lm import NeuralLM, train_lm  # noqa: E402
from src.seed import get_device, load_config, resolve, set_seed  # noqa: E402
from src.utils.text import Vocab  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--ckpt-dir", type=Path, help="train/evaluate here instead of paths.checkpoints_dir (no install)")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override lm.* config values")
    ap.add_argument("--synthetic-repeat", type=int, default=0,
                    help="add data/synthetic/chat_train.txt this many times to the training sentences")
    args = ap.parse_args()
    cfg = load_config()
    for kv in args.set:
        k, v = kv.split("=", 1)
        cfg["lm"][k] = type(cfg["lm"][k])(float(v)) if isinstance(cfg["lm"][k], (int, float)) else v
    set_seed(cfg["seed"])
    P, E = cfg["paths"], cfg["eval"]
    interim, vdir = resolve(P["interim_dir"]), resolve(P["vocab_dir"])
    ck = resolve(str(args.ckpt_dir)) if args.ckpt_dir else resolve(P["checkpoints_dir"])
    install = args.ckpt_dir is None
    device = get_device(cfg["device"])
    print("device:", device)
    vocab = Vocab.from_tsv(vdir / "vocab.tsv")
    vset = set(vocab.itos[3:])
    state = {"train_seconds": 0.0, "best": float("nan")}
    if not args.eval_only:
        tr = R.read_lines(interim / "train.txt")
        cap = cfg["lm"]["max_train_samples"]
        # window builder shuffles and stops at `cap` windows; 0 = every sentence of the training split
        pool = tr if cap <= 0 else M.sample(tr, min(len(tr), cap // 4), cfg["seed"])
        del tr
        if args.synthetic_repeat > 0:
            pool = list(pool) + R.read_lines(resolve("data/synthetic") / "chat_train.txt") * args.synthetic_repeat
        state = train_lm(cfg, vocab, pool, R.read_lines(interim / "val.txt"), ck, device, resume=not args.fresh)
        curve = resolve(P["experiments_dir"]) / ("lm_training_curve.csv" if install else f"lm_training_curve_{ck.name}.csv")
        with open(curve, "w", encoding="utf-8") as f:
            f.write("epoch,train_loss,val_loss,val_ppl,lr,seconds\n")
            for h in state["history"]:
                f.write(f"{h['epoch']},{h['train_loss']:.4f},{h['val_loss']:.4f},{math.exp(h['val_loss']):.1f},"
                        f"{h.get('lr', '')},{h.get('seconds', '')}\n")
        print("wrote", curve)
        if install:
            import shutil
            resolve(P["models_dir"]).mkdir(parents=True, exist_ok=True)
            shutil.copy(ck / "lm_best.pt", resolve(P["models_dir"]) / "lm.pt")

    lm = NeuralLM(ck / "lm_best.pt", vocab, torch.device("cpu"))
    predict = lambda ctx, k, prefix: [w for w, _ in lm.predict(ctx, k, prefix)]  # noqa: E731
    rows = []
    for name, fn in {"test": "test.txt", "test_lowoverlap": "test_lowoverlap.txt", "val": "val.txt"}.items():
        sents = M.sample(R.read_lines(interim / fn), E["test_sentences"], cfg["seed"])
        ex = R.nextword_examples(sents, vset)
        acc = R.eval_nextword(predict, ex, tuple(E["top_k"]))
        pre = R.eval_prefix(predict, ex, tuple(E["prefix_lengths"]))
        lps, tgt = [], []
        for i in range(0, len(ex), 512):
            chunk = ex[i:i + 512]
            lp = lm.log_probs_batch([c for c, _ in chunk])
            for j, (_, t) in enumerate(chunk):
                lps.append(float(lp[j, vocab.stoi[t]]))
        ppl = M.perplexity(lps)
        for k, v in {**acc, **pre, "perplexity": ppl}.items():
            rows.append({"model": "gru_lm", "task": "next_word", "metric": k, "value": round(v, 4), "subset": name,
                         "notes": f"{len(ex)} examples; softmax over full vocab (normalised); same examples as ngram"})
        print(name, {k: round(v, 4) for k, v in {**acc, **pre, 'ppl': ppl}.items()})
    lat = M.latency_ms(lambda: lm.predict(["mein", "kal"], 3, ""))
    rows += [{"model": "gru_lm", "task": "performance", "metric": "median_latency_ms", "value": round(lat["median_ms"], 3)},
             {"model": "gru_lm", "task": "performance", "metric": "p95_latency_ms", "value": round(lat["p95_ms"], 3)},
             {"model": "gru_lm", "task": "performance", "metric": "model_size_mb",
              "value": round(M.dir_size_mb(ck / "lm_best.pt"), 2), "notes": "fp32 checkpoint"}]
    out = resolve(P["experiments_dir"]) / ("lm_results.csv" if install else f"lm_results_{ck.name}.csv")
    M.write_results(out, rows)
    M.log_experiment(resolve(P["experiments_dir"]) / "log.csv", f"lm-{time.strftime('%Y%m%d-%H%M')}", "gru_lm", cfg["lm"],
                     cfg["data"]["dataset_version"], {"val_loss": state.get("best")}, state.get("train_seconds", 0),
                     ("eval-only " if args.eval_only else "") + (f"{ck.name}; synthetic x{args.synthetic_repeat}"
                                                                 if not install else ""))
    print("wrote", out)


if __name__ == "__main__":
    main()
