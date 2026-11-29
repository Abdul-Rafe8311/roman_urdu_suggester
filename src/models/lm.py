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


def finetune_lm(cfg: dict, vocab: Vocab, train_sents: list[str], extra_sents: list[str], extra_repeat: int,
                val_sents: list[str], extra_val_sents: list[str], init: Path, init_opt: Path | None, out_dir: Path,
                device, lr: float, epochs: int, evals_per_epoch: int = 4, patience: int = 3, formal_tol: float = 0.002,
                log=print) -> dict:
    """Continue training an LM checkpoint on train + `extra_repeat` copies of extra (chat) sentences.

    Validation (never trained on): the original formal validation windows (same sample as train_lm, so the loss is
    comparable with the starting checkpoint) and the held-out chat sentences. Evaluated `evals_per_epoch` times per
    epoch; lm_ft_best.pt is the checkpoint with the lowest formal + chat validation loss among those whose formal loss
    is at most the starting loss + `formal_tol`. Stops after `patience` evaluations without a new best.
    """
    ck = torch.load(init, map_location=device, weights_only=False)
    c = {**cfg["lm"], **ck.get("cfg", {})}  # the starting checkpoint's architecture (e.g. a bigger LM than the config)
    out_dir.mkdir(parents=True, exist_ok=True)
    X, Y = make_windows(list(train_sents) + list(extra_sents) * extra_repeat, vocab, c["context_len"], 0, cfg["seed"] + 100)
    Xv, Yv = make_windows(val_sents, vocab, c["context_len"], c["val_samples"], cfg["seed"] + 1)
    Xc, Yc = make_windows(extra_val_sents, vocab, c["context_len"], 0, cfg["seed"] + 2)
    log(f"fine-tune windows: train={len(X):,} (extra x{extra_repeat}) val={len(Xv):,} chat_val={len(Xc):,}")
    Xd, Yd = torch.from_numpy(X).to(device), torch.from_numpy(Y).to(device)
    n_train = len(X)
    del X, Y
    model = GRULM(ck["vocab_size"], c["emb_dim"], c["hidden_dim"], c["layers"], c["dropout"]).to(device)
    model.load_state_dict(ck["model"])
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    if init_opt is not None and init_opt.exists():  # Adam moments of the starting run (same weights at its last save)
        opt.load_state_dict(torch.load(init_opt, map_location=device, weights_only=False)["opt"])
    for g in opt.param_groups:
        g["lr"] = lr

    def evaluate() -> tuple[float, float]:
        return _eval_loss(model, Xv, Yv, device), _eval_loss(model, Xc, Yc, device)

    v0, ch0 = evaluate()
    log(f"start: val {v0:.4f} chat_val {ch0:.4f}")
    hist = [{"epoch": 0, "step": 0, "train_loss": float("nan"), "val_loss": v0, "chat_val_loss": ch0}]
    best = {"score": v0 + ch0, "val_loss": v0, "chat_val_loss": ch0, "epoch": 0, "step": 0}
    torch.save({"model": model.state_dict(), "cfg": c, "vocab_size": len(vocab)}, out_dir / "lm_ft_best.pt")
    bs, bad, t0 = c["batch_size"], 0, time.time()
    steps_per_epoch = -(-n_train // bs)
    marks = {round(steps_per_epoch * k / evals_per_epoch) for k in range(1, evals_per_epoch + 1)}
    stop = False
    for epoch in range(epochs):
        model.train()
        perm = torch.from_numpy(np.random.RandomState(cfg["seed"] + 1000 + epoch).permutation(n_train)).to(device)
        run, n_run = torch.zeros((), device=device), 0
        for step, i in enumerate(range(0, n_train, bs), start=1):
            idx = perm[i:i + bs]
            loss = F.cross_entropy(model(Xd[idx].long()), Yd[idx].long())
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            run += loss.detach()
            n_run += 1
            if step % 10000 == 0:
                log(f"  epoch {epoch + 1} step {step}/{steps_per_epoch} train {run.item() / n_run:.4f} ({time.time() - t0:.0f}s)")
            if step in marks:
                vl, cl = evaluate()
                model.train()
                tl = run.item() / n_run
                hist.append({"epoch": epoch + 1, "step": step, "train_loss": tl, "val_loss": vl, "chat_val_loss": cl,
                             "seconds": round(time.time() - t0)})
                ok = vl <= v0 + formal_tol and vl + cl < best["score"]
                log(f"eval epoch {epoch + 1} step {step}: train {tl:.4f} val {vl:.4f} chat_val {cl:.4f}"
                    + ("  -> new best" if ok else ""))
                if ok:
                    best = {"score": vl + cl, "val_loss": vl, "chat_val_loss": cl, "epoch": epoch + 1, "step": step}
                    torch.save({"model": model.state_dict(), "cfg": c, "vocab_size": len(vocab)}, out_dir / "lm_ft_best.pt")
                    bad = 0
                else:
                    bad += 1
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "hist": hist}, out_dir / "lm_ft_last.pt")
                if bad >= patience:
                    log("stopping: no new best validation score")
                    stop = True
                    break
        if stop:
            break
    return {"history": hist, "best": best, "start": {"val_loss": v0, "chat_val_loss": ch0},
            "train_seconds": time.time() - t0}
