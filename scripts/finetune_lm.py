"""Continue training the GRU LM from its best checkpoint on the training split + Claude-written chat sentences.

    python scripts/finetune_lm.py [--repeat 20] [--lr 0.0005] [--epochs 2]
                                  [--init BEST.pt --init-opt LAST.pt --out-dir DIR]

Starts from artifacts/checkpoints/lm_best_pre_synth.pt (the model before this change) and its optimizer state
(lm_last_pre_synth.pt), or from --init / --init-opt; the architecture is read from the starting checkpoint. Training data: data/interim/train.txt + data/synthetic/chat_train.txt (repeated).
Validation only: data/interim/val.txt and data/synthetic/chat_val.txt. Writes lm_ft_{best,last}.pt to --out-dir
(default artifacts/checkpoints) and experiments/lm_finetune_curve.csv (or --curve). It does not touch artifacts/models/lm.pt: compare with scripts/compare_lm.py and
copy the checkpoint there only if it is better.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.eval import metrics as M  # noqa: E402
from src.eval import run_eval as R  # noqa: E402
from src.models.lm import finetune_lm  # noqa: E402
from src.seed import get_device, load_config, resolve, set_seed  # noqa: E402
from src.utils.text import Vocab  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=20)
    ap.add_argument("--lr", type=float, default=0.0005)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--evals-per-epoch", type=int, default=4)
    ap.add_argument("--init", type=Path, help="starting weights (default: checkpoints/lm_best_pre_synth.pt)")
    ap.add_argument("--init-opt", type=Path, help="checkpoint holding the optimizer state (default: lm_last_pre_synth.pt)")
    ap.add_argument("--out-dir", type=Path, help="where lm_ft_{best,last}.pt go (default: checkpoints dir)")
    ap.add_argument("--curve", type=Path, help="loss-curve CSV (default: experiments/lm_finetune_curve.csv)")
    args = ap.parse_args()
    cfg = load_config()
    set_seed(cfg["seed"])
    P = cfg["paths"]
    interim, ck, syn = resolve(P["interim_dir"]), resolve(P["checkpoints_dir"]), resolve("data/synthetic")
    device = get_device(cfg["device"])
    print("device:", device, flush=True)
    vocab = Vocab.from_tsv(resolve(P["vocab_dir"]) / "vocab.tsv")
    state = finetune_lm(cfg, vocab, R.read_lines(interim / "train.txt"), R.read_lines(syn / "chat_train.txt"), args.repeat,
                        R.read_lines(interim / "val.txt"), R.read_lines(syn / "chat_val.txt"),
                        args.init or ck / "lm_best_pre_synth.pt", args.init_opt or ck / "lm_last_pre_synth.pt",
                        args.out_dir or ck, device, args.lr, args.epochs,
                        args.evals_per_epoch, log=lambda s: print(s, flush=True))
    out = args.curve or resolve(P["experiments_dir"]) / "lm_finetune_curve.csv"
    with open(out, "w", encoding="utf-8") as f:
        f.write("epoch,step,train_loss,val_loss,chat_val_loss,seconds\n")
        for h in state["history"]:
            f.write(f"{h['epoch']},{h['step']},{h['train_loss']:.4f},{h['val_loss']:.4f},{h['chat_val_loss']:.4f},"
                    f"{h.get('seconds', 0)}\n")
    print("best:", json.dumps(state["best"]), flush=True)
    M.log_experiment(resolve(P["experiments_dir"]) / "log.csv", f"lm-ft-{time.strftime('%Y%m%d-%H%M')}", "gru_lm_finetune",
                     {**cfg["lm"], "repeat": args.repeat, "ft_lr": args.lr, "ft_epochs": args.epochs},
                     cfg["data"]["dataset_version"], state["best"], state["train_seconds"],
                     "train + Claude-written chat sentences; selected on val + chat_val")
    print("wrote", out)


if __name__ == "__main__":
    main()
