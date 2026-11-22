"""Fit reranker feature weights on TRAINING-split typo pairs (conditional logit over each word's candidate list).

The posterior in rerank.py is softmax(sum_k w_k * feature_k) over candidates (identity first). Given cached Features
for training rows whose clean word is among the candidates, this maximises log p(clean) with L2 regularisation.
Thresholds and the rule options (pair_margin, tau_abbrev, ...) are NOT learned here; scripts/tune_engine.py tunes them
on validation. `fw` is held fixed because typo_train.tsv has no 2-letter-word typos (corrupt_word skips them), so the
training data only ever shows function words as wrong candidates.
"""
from __future__ import annotations

import numpy as np
import torch

from src.engine.rerank import EXTRA, Features

LEARNED = ("char", "freq", "ctx", "ins", "asp") + EXTRA


def matrix(f: Features) -> np.ndarray:
    cols = [f.char, f.freq, f.ctx, f.ins, f.asp]
    return np.concatenate([np.stack(cols, 1), f.extra], 1)


def fit(rows: list[tuple[str, Features]], l2: float = 1e-4, max_iter: int = 300) -> dict[str, float]:
    """rows: (clean word, Features). Rows whose clean word is not a candidate are skipped. Returns {name: weight}."""
    data = [(matrix(f), f.candidates.index(c)) for c, f in rows if f is not None and c in f.candidates]
    if not data:
        raise ValueError("no training rows with the clean word among the candidates")
    k = max(x.shape[0] for x, _ in data)
    xb = torch.zeros(len(data), k, len(LEARNED))
    mask = torch.full((len(data), k), -1e9)
    for i, (x, _) in enumerate(data):
        xb[i, : x.shape[0]] = torch.from_numpy(x).float()
        mask[i, : x.shape[0]] = 0.0
    y = torch.tensor([j for _, j in data])
    th = torch.zeros(len(LEARNED), requires_grad=True)
    with torch.no_grad():   # start from the hand-tuned v4 weights
        th[LEARNED.index("char")], th[LEARNED.index("ctx")], th[LEARNED.index("ins")] = 1.0, 1.0, 2.0
    opt = torch.optim.LBFGS([th], max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(xb @ th + mask, y) + l2 * (th ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return {n: round(float(v), 4) for n, v in zip(LEARNED, th.detach())}
