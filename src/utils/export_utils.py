"""ONNX-friendly wrappers. The char scorer's packed-sequence BiGRU cannot be exported directly, so this wrapper
reproduces it with two unidirectional GRUs (forward, and backward over a length-aware reversed sequence)."""
from __future__ import annotations

import torch
import torch.nn as nn

from src.models.char_scorer import CharScorer


class ExportScorer(nn.Module):
    """inputs: noisy [1,T] ids, cands [N,T] ids, noisy_len [1], cand_len [N]  ->  logits [N]."""

    def __init__(self, m: CharScorer):
        super().__init__()
        H = m.gru.hidden_size
        E = m.gru.input_size
        self.emb = m.emb
        self.fwd = nn.GRU(E, H, batch_first=True)
        self.bwd = nn.GRU(E, H, batch_first=True)
        g = m.gru
        with torch.no_grad():
            for dst, sfx in ((self.fwd, ""), (self.bwd, "_reverse")):
                dst.weight_ih_l0.copy_(getattr(g, "weight_ih_l0" + sfx))
                dst.weight_hh_l0.copy_(getattr(g, "weight_hh_l0" + sfx))
                dst.bias_ih_l0.copy_(getattr(g, "bias_ih_l0" + sfx))
                dst.bias_hh_l0.copy_(getattr(g, "bias_hh_l0" + sfx))
        self.mlp = m.mlp

    def encode(self, x: torch.Tensor, lens: torch.Tensor) -> torch.Tensor:
        T = x.shape[1]
        pos = torch.arange(T, device=x.device).unsqueeze(0)
        L = lens.unsqueeze(1)
        e = self.emb(x)
        of, _ = self.fwd(e)
        rev_idx = torch.where(pos < L, L - 1 - pos, pos)
        er = torch.gather(e, 1, rev_idx.unsqueeze(-1).expand_as(e))
        ob, _ = self.bwd(er)
        last = (lens - 1).view(-1, 1, 1).expand(-1, 1, of.shape[-1])
        hf = torch.gather(of, 1, last).squeeze(1)
        hb = torch.gather(ob, 1, last).squeeze(1)
        return torch.cat([hf, hb], -1)

    def forward(self, noisy, cands, noisy_len, cand_len):
        a = self.encode(noisy, noisy_len)
        b = self.encode(cands, cand_len)
        a = a.expand(b.shape[0], -1)
        return self.mlp(torch.cat([a, b, (a - b).abs(), a * b], -1)).squeeze(-1)
