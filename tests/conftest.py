"""Shared fixtures: a tiny vocabulary and stub models so engine logic is tested without trained artifacts."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.engine.engine import Engine, Flags  # noqa: E402
from src.engine.rerank import Weights  # noqa: E402
from src.models.edit_corrector import osa_distance  # noqa: E402
from src.utils.text import Trie, Vocab  # noqa: E402

VOCAB_ROWS = [("mein", 5000), ("ho", 4000), ("hai", 4500), ("ghar", 3000), ("ja", 2500), ("raha", 2000), ("hon", 1800),
              ("kya", 3500), ("kia", 300), ("tum", 1500), ("kar", 2200), ("rahay", 900), ("aaj", 1200), ("kal", 1100),
              ("aaunga", 400), ("jaunga", 350), ("acha", 800), ("ghr", 4), ("bara", 700), ("bura", 650)]


class StubScorer:
    """Scores candidates by negative edit distance (identity gets a mild penalty unless identical)."""

    def score(self, noisy: str, cands: list[str]) -> torch.Tensor:
        return torch.tensor([-3.0 * osa_distance(noisy, c, 5) + 2.0 for c in cands])


class StubLM:
    """Uniform-ish LM over the tiny vocabulary with a bump for words that follow 'mein'."""

    def __init__(self, vocab: Vocab):
        self.vocab = vocab
        self.trie = Trie(vocab.itos[3:])
        self.ctx_len = 4

    def log_probs(self, context: list[str]) -> torch.Tensor:
        p = torch.tensor(self.vocab.counts, dtype=torch.float64) + 1.0
        p[:3] = 0.0
        if context and context[-1] == "mein":
            p[self.vocab.stoi["ghar"]] *= 20
        return torch.log(p / p.sum() + 1e-12).float()

    def log_probs_batch(self, contexts: list[list[str]]) -> torch.Tensor:
        return torch.stack([self.log_probs(c) for c in contexts])


@pytest.fixture(scope="session")
def tiny_vocab():
    return Vocab([w for w, _ in VOCAB_ROWS], [n for _, n in VOCAB_ROWS])


@pytest.fixture()
def engine(tiny_vocab):
    english = {"i", "am", "going", "the", "school", "phone", "office"}
    trusted = {"kia": "kya", "rahay": "raha"}
    allv = {"kia": "kya", "rahay": "raha", "acha": "achha"}
    w = Weights(char=1.0, freq=0.2, ctx=0.5, style=1.0, tau_unknown=0.6, tau_known=0.97, rare_count=50)
    return Engine(VOCAB_ROWS, tiny_vocab, StubLM(tiny_vocab), StubScorer(), english, trusted, allv, w, flags=Flags())
