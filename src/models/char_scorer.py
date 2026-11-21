"""Character-level BiGRU candidate scorer.

Given a noisy word and a candidate word, the model returns a logit for "candidate is the intended spelling".
Both strings go through a shared BiGRU encoder (char embedding -> BiGRU -> concat of final fwd/bwd states);
a small MLP over [a, b, |a-b|, a*b] produces the score. Training is listwise: for each (noisy, clean) pair the
softmax runs over {clean, hard negatives from edit-distance candidates, the noisy form itself}, so the model
learns both to rank candidates and that the identity candidate is wrong for typos / right for unchanged words.
"""
from __future__ import annotations

import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence

CHARS = "abcdefghijklmnopqrstuvwxyz"
C2I = {c: i + 1 for i, c in enumerate(CHARS)}
MAXLEN = 24


def encode_batch(words: list[str], device) -> tuple[torch.Tensor, torch.Tensor]:
    lens = [max(1, min(len(w), MAXLEN)) for w in words]
    x = np.zeros((len(words), max(lens)), dtype=np.int64)
    for i, w in enumerate(words):
        ids = [C2I.get(c, 27) for c in w[:MAXLEN]] or [27]
        x[i, :len(ids)] = ids
    return torch.from_numpy(x).to(device), torch.tensor(lens)


class CharScorer(nn.Module):
    def __init__(self, emb_dim: int = 64, hidden: int = 128):
        super().__init__()
        self.emb = nn.Embedding(28, emb_dim, padding_idx=0)
        self.gru = nn.GRU(emb_dim, hidden, batch_first=True, bidirectional=True)
        d = 2 * hidden
        self.mlp = nn.Sequential(nn.Linear(4 * d, 128), nn.ReLU(), nn.Linear(128, 1))

    def encode(self, x: torch.Tensor, lens: torch.Tensor) -> torch.Tensor:
        packed = pack_padded_sequence(self.emb(x), lens.cpu(), batch_first=True, enforce_sorted=False)
        _, h = self.gru(packed)  # h: [2, B, H]
        return torch.cat([h[0], h[1]], dim=-1)

    def pair_logits(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return self.mlp(torch.cat([a, b, (a - b).abs(), a * b], dim=-1)).squeeze(-1)

    def score(self, noisy: str, candidates: list[str], device=torch.device("cpu")) -> torch.Tensor:
        """Logits for each candidate given one noisy word (inference)."""
        with torch.no_grad():
            x, l = encode_batch([noisy] + candidates, device)
            e = self.encode(x, l)
            return self.pair_logits(e[:1].expand(len(candidates), -1), e[1:])


def build_training_set(pairs: list[tuple[str, str]], sym, n_neg: int, seed: int) -> list[tuple[str, list[str]]]:
    """(noisy, [positive, neg1..negK]) with hard negatives from the edit-distance candidate generator.

    The negatives include the noisy string itself when it differs from the target (typos); for unchanged
    rows the positive is the word itself and negatives are its neighbours.
    """
    rng = random.Random(seed)
    out = []
    for noisy, clean in pairs:
        cands = [c for c, _, _ in sym.candidates(noisy, 2) if c != clean]
        negs = cands[: 2 * n_neg]
        rng.shuffle(negs)
        negs = negs[:n_neg]
        if noisy != clean:
            negs = [noisy] + negs[: n_neg - 1]
        while len(negs) < n_neg:  # pad with random vocabulary words
            negs.append(rng.choice(sym.words))
        out.append((noisy, [clean] + negs))
    return out


_W: dict = {}


def _init_worker(vocab_rows, max_ed):
    from src.models.edit_corrector import SymSpell
    _W["sym"] = SymSpell(vocab_rows, max_ed)


def _work(args):
    pairs, n_neg, seed = args
    return build_training_set(pairs, _W["sym"], n_neg, seed)


def build_training_set_parallel(pairs, vocab_rows, max_ed: int, n_neg: int, seed: int, workers: int = 8,
                                chunk: int = 20000):
    """Same as build_training_set, split over worker processes (each builds its own SymSpell index)."""
    import multiprocessing as mp
    chunks = [(pairs[i:i + chunk], n_neg, seed + i) for i in range(0, len(pairs), chunk)]
    with mp.get_context("spawn").Pool(workers, _init_worker, (vocab_rows, max_ed)) as pool:
        parts = pool.map(_work, chunks)
    return [x for part in parts for x in part]


def train_scorer(cfg: dict, examples: list[tuple[str, list[str]]], val_examples, ckpt_dir: Path, device,
                 resume: bool = True, log=print) -> dict:
    c = cfg["char_scorer"]
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model = CharScorer(c["emb_dim"], c["hidden_dim"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=c["lr"])
    state = {"epoch": 0, "best": float("inf"), "history": []}
    last = ckpt_dir / "char_last.pt"
    if resume and last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        state = ck["state"]
        log(f"resumed from epoch {state['epoch']}")
    bs, K = c["batch_size"], c["negatives"] + 1
    t0 = time.time()

    def batch_loss(batch):
        noisy = [b[0] for b in batch]
        cands = [w for b in batch for w in b[1]]
        x, l = encode_batch(noisy, device)
        cx, cl = encode_batch(cands, device)
        a = model.encode(x, l).repeat_interleave(K, 0)
        logits = model.pair_logits(a, model.encode(cx, cl)).view(len(batch), K)
        return F.cross_entropy(logits, torch.zeros(len(batch), dtype=torch.long, device=device)), logits

    for epoch in range(state["epoch"], c["epochs"]):
        model.train()
        order = list(range(len(examples)))
        random.Random(cfg["seed"] + epoch).shuffle(order)
        run, steps = 0.0, 0
        for i in range(0, len(order), bs):
            loss, _ = batch_loss([examples[j] for j in order[i:i + bs]])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            run += loss.item()
            steps += 1
            if steps % 500 == 0:
                log(f"  epoch {epoch + 1} step {steps} loss {run / steps:.4f} ({time.time() - t0:.0f}s)")
        model.eval()
        vl, va, n = 0.0, 0, 0
        with torch.no_grad():
            for i in range(0, len(val_examples), 512):
                b = val_examples[i:i + 512]
                loss, logits = batch_loss(b)
                vl += loss.item() * len(b)
                va += (logits.argmax(1) == 0).sum().item()
                n += len(b)
        vl, va = vl / n, va / n
        state["epoch"] = epoch + 1
        state["history"].append({"epoch": epoch + 1, "train_loss": run / steps, "val_loss": vl, "val_top1": va})
        log(f"epoch {epoch + 1}: train {run / steps:.4f} val {vl:.4f} val_top1 {va:.4f}")
        if vl < state["best"]:
            state["best"] = vl
            torch.save({"model": model.state_dict(), "cfg": c}, ckpt_dir / "char_best.pt")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "state": state}, last)
    state["train_seconds"] = time.time() - t0
    return state


def load_scorer(path: Path, device=torch.device("cpu")) -> CharScorer:
    ck = torch.load(path, map_location=device, weights_only=False)
    m = CharScorer(ck["cfg"]["emb_dim"], ck["cfg"]["hidden_dim"]).to(device)
    m.load_state_dict(ck["model"])
    m.eval()
    return m
