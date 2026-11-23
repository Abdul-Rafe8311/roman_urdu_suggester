"""GRU next-word language model (context window of previous words) plus training and inference wrapper.

Architecture: Embedding(E) -> GRU(H) -> Dropout -> Linear(H->E) -> tied decoder (embedding matrix^T) + bias.
Weight tying keeps the model small (~4.5M params) so the exported model fits the 25 MB budget.
"""
from __future__ import annotations

import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils.text import Trie, Vocab

PAD, UNK, BOS = 0, 1, 2


class GRULM(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int = 128, hidden_dim: int = 256, layers: int = 1, dropout: float = 0.3):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        self.gru = nn.GRU(emb_dim, hidden_dim, layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.proj = nn.Linear(hidden_dim, emb_dim)
        self.bias = nn.Parameter(torch.zeros(vocab_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: [B, T] -> logits [B, V]
        h, _ = self.gru(self.drop(self.emb(x)))
        h = self.proj(self.drop(h[:, -1]))
        return h @ self.emb.weight.T + self.bias


def make_windows(sentences: list[str], vocab: Vocab, ctx_len: int, max_samples: int, seed: int,
                 skip_oov_targets: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Sliding windows (context padded on the left with BOS) predicting each next word.

    Training windows keep UNK targets out (the model never needs to predict <unk>); the same rule is used for evaluation.
    Sentences are shuffled and windows are taken in that order until `max_samples` (0 = no limit, the whole corpus).
    Vectorised and int32 so the full ~50M-window training split fits in memory (~1 GB).
    """
    rng = random.Random(seed)
    sents = list(sentences)
    rng.shuffle(sents)
    limit = max_samples if max_samples > 0 else None
    stoi, chunks, n = vocab.stoi, [], 0
    for s in sents:  # flat stream: BOS w1 w2 ... BOS w1 ...
        ids = [BOS] + [stoi.get(w, UNK) for w in s.split()]
        chunks.append(ids)
        n += sum(1 for i in ids[1:] if i != UNK) if skip_oov_targets else len(ids) - 1
        if limit is not None and n >= limit:
            break
    lens = np.fromiter((len(c) for c in chunks), dtype=np.int64, count=len(chunks))
    flat = np.fromiter((i for c in chunks for i in c), dtype=np.int32, count=int(lens.sum()))
    del chunks
    starts = np.repeat(np.cumsum(lens) - lens, lens)          # index of each token's sentence-initial BOS
    pos = np.arange(len(flat), dtype=np.int64)
    keep = pos != starts                                        # targets are every non-BOS token
    if skip_oov_targets:
        keep &= flat != UNK
    tpos, tstart = pos[keep], starts[keep]
    if limit is not None:
        tpos, tstart = tpos[:limit], tstart[:limit]
    offs = tpos[:, None] - np.arange(ctx_len, 0, -1)[None, :]  # the ctx_len positions before each target
    X = flat[np.maximum(offs, tstart[:, None])]                 # left of the sentence start -> its BOS (padding)
    return X.astype(np.int32), flat[tpos].astype(np.int32)


def _eval_loss(model, X, Y, device, bs=1024) -> float:
    model.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(X), bs):
            x = torch.from_numpy(X[i:i + bs]).long().to(device)
            y = torch.from_numpy(Y[i:i + bs]).long().to(device)
            logits = model(x)
            logits[:, :3] = -1e9
            tot += F.cross_entropy(logits, y, reduction="sum").item()
            n += len(y)
    return tot / n


def train_lm(cfg: dict, vocab: Vocab, train_sents: list[str], val_sents: list[str], ckpt_dir: Path, device,
             resume: bool = True, log=print) -> dict:
    """Train with Adam until validation loss stops improving.

    After every epoch: save lm_best.pt if val loss improved by more than `min_delta`; otherwise halve the learning rate
    (`lr_decay`). Stop after `patience` consecutive epochs without improvement, or at `epochs` (a safety cap).
    Checkpoints every epoch; `resume` continues from lm_last.pt.
    """
    c = cfg["lm"]
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    X, Y = make_windows(train_sents, vocab, c["context_len"], c["max_train_samples"], cfg["seed"])
    Xv, Yv = make_windows(val_sents, vocab, c["context_len"], c["val_samples"], cfg["seed"] + 1)
    log(f"LM windows: train={len(X):,} val={len(Xv):,}")
    # whole training set lives on the device (int32, ~1 GB at 50M windows): avoids a host->device copy per batch
    Xd, Yd = torch.from_numpy(X).to(device), torch.from_numpy(Y).to(device)
    n_train = len(X)
    del X, Y
    model = GRULM(len(vocab), c["emb_dim"], c["hidden_dim"], c["layers"], c["dropout"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=c["lr"])
    state = {"epoch": 0, "best": float("inf"), "bad": 0, "history": [], "lr": c["lr"]}
    last = ckpt_dir / "lm_last.pt"
    if resume and last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        state = ck["state"]
        state.setdefault("lr", opt.param_groups[0]["lr"])
        log(f"resumed from epoch {state['epoch']} (best val loss {state['best']:.4f}, lr {state['lr']:g})")
    for g in opt.param_groups:
        g["lr"] = state["lr"]
    bs, decay, min_delta = c["batch_size"], c.get("lr_decay", 0.5), c.get("min_delta", 0.002)
    t0 = time.time()
    for epoch in range(state["epoch"], c["epochs"]):
        model.train()
        perm = torch.from_numpy(np.random.RandomState(cfg["seed"] + epoch).permutation(n_train)).to(device)
        run = torch.zeros((), device=device)
        steps = 0
        for i in range(0, n_train, bs):
            idx = perm[i:i + bs]
            x, y = Xd[idx].long(), Yd[idx].long()
            loss = F.cross_entropy(model(x), y)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            run += loss.detach()
            steps += 1
            if steps % 10000 == 0:
                log(f"  epoch {epoch + 1} step {steps}/{-(-n_train // bs)} train loss {run.item() / steps:.4f} "
                    f"({time.time() - t0:.0f}s)")
        tl = run.item() / steps
        vl = _eval_loss(model, Xv, Yv, device)
        state["epoch"] = epoch + 1
        state["history"].append({"epoch": epoch + 1, "train_loss": tl, "val_loss": vl, "lr": state["lr"],
                                 "seconds": round(time.time() - t0)})
        log(f"epoch {epoch + 1}: train {tl:.4f} val {vl:.4f} val_ppl {np.exp(vl):.1f} lr {state['lr']:g}")
        if vl < state["best"] - min_delta:
            state["best"], state["bad"] = vl, 0
            torch.save({"model": model.state_dict(), "cfg": c, "vocab_size": len(vocab)}, ckpt_dir / "lm_best.pt")
        else:
            if vl < state["best"]:  # tiny gain: keep the better weights but count it as a plateau epoch
                state["best"] = vl
                torch.save({"model": model.state_dict(), "cfg": c, "vocab_size": len(vocab)}, ckpt_dir / "lm_best.pt")
            state["bad"] += 1
            state["lr"] *= decay
            for g in opt.param_groups:
                g["lr"] = state["lr"]
            log(f"  no improvement > {min_delta}: lr -> {state['lr']:g} ({state['bad']}/{c['patience']})")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "state": state}, last)
        if state["bad"] >= c["patience"]:
            log("early stopping: validation loss stopped improving")
            break
    state["train_seconds"] = time.time() - t0
    return state


class NeuralLM:
    """Inference wrapper: log-probabilities over the vocabulary for a context, top-k with optional prefix filter."""

    def __init__(self, ckpt: Path, vocab: Vocab, device=torch.device("cpu")):
        ck = torch.load(ckpt, map_location=device, weights_only=False)
        c = ck["cfg"]
        self.vocab, self.device, self.ctx_len = vocab, device, c["context_len"]
        self.model = GRULM(ck["vocab_size"], c["emb_dim"], c["hidden_dim"], c["layers"], c["dropout"]).to(device)
        self.model.load_state_dict(ck["model"])
        self.model.eval()
        self.trie = Trie(vocab.itos[3:])

    def _ids(self, context: list[str]) -> torch.Tensor:
        ids = self.vocab.encode(context[-self.ctx_len:])
        ids = [BOS] * (self.ctx_len - len(ids)) + ids
        return torch.tensor([ids], device=self.device)

    @torch.no_grad()
    def log_probs(self, context: list[str]) -> torch.Tensor:
        logits = self.model(self._ids(context))[0]
        logits[:3] = -1e9
        return torch.log_softmax(logits, -1)

    @torch.no_grad()
    def log_probs_batch(self, contexts: list[list[str]]) -> torch.Tensor:
        x = torch.cat([self._ids(c) for c in contexts])
        logits = self.model(x)
        logits[:, :3] = -1e9
        return torch.log_softmax(logits, -1)

    def predict(self, context: list[str], k: int = 5, prefix: str = "") -> list[tuple[str, float]]:
        lp = self.log_probs(context)
        if prefix:
            ids = torch.tensor(self.trie.ids_with_prefix(prefix), device=self.device) + 3
            if len(ids) == 0:
                return []
            sub = lp[ids]
            top = sub.topk(min(k, len(ids))).indices
            sel = ids[top]
        else:
            sel = lp.topk(k).indices
        return [(self.vocab.itos[int(i)], float(lp[i].exp())) for i in sel]
