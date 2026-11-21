"""The correction engine: decision flow over vocabulary, variants, English protection, candidates, and context.

Decision flow for each word (first match wins):
  1. empty / non-alphabetic / shorter than `min_len`        -> keep
  2. common English word or English-looking pattern          -> keep            (use_codemix)
  3. approved (reviewed=1) spelling variant                  -> keep            (use_variants)
  4. in-vocabulary and count >= rare_count                    -> keep
  5. otherwise generate edit-distance candidates and rerank (char scorer + frequency + LM context + style);
     change the word only if the best candidate's posterior clears the validation-tuned threshold
     (stricter threshold for rare in-vocabulary words than for unknown words).
Unknown words default to keep because the identity candidate competes in the posterior.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from src.data.vocab import load_variants, read_vocab
from src.engine import rerank
from src.engine.codemix import CodeMix
from src.engine.rerank import Features, Weights
from src.engine.style import StyleProfile
from src.engine.suggest import Suggester
from src.models.char_scorer import load_scorer
from src.models.edit_corrector import SymSpell
from src.models.lm import NeuralLM
from src.seed import get_device, load_config, resolve
from src.utils.text import Vocab

MAX_CANDS = 15


@dataclass
class Flags:
    use_variants: bool = True
    use_style: bool = True
    use_codemix: bool = True
    use_context: bool = True


@dataclass
class Decision:
    original: str
    output: str
    confidence: float
    reason: str


class MissingArtifactError(RuntimeError):
    pass


class Engine:
    def __init__(self, vocab_rows: list[tuple[str, int]], vocab: Vocab, lm: NeuralLM, scorer, english: set[str],
                 trusted_variants: dict[str, str], all_variants: dict[str, str], weights: Weights,
                 ngram=None, ngram_alpha: float = 0.0, max_ed: int = 2, min_len: int = 3, unk_ctx_logp: float = -14.0,
                 flags: Flags | None = None):
        self.vocab, self.lm, self.scorer = vocab, lm, scorer
        self.sym = SymSpell(vocab_rows, max_ed)
        self.freq = self.sym.freq
        self.total = float(sum(n for _, n in vocab_rows))
        self.codemix = CodeMix(english)
        self.trusted, self.groups = trusted_variants, all_variants
        self.w, self.min_len, self.unk_ctx = weights, min_len, unk_ctx_logp
        self.flags = flags or Flags()
        self.suggester = Suggester(lm, ngram, ngram_alpha, all_variants)

    # ------------------------------------------------------------------ loading
    @classmethod
    def load(cls, cfg: dict | None = None, flags: Flags | None = None, with_ngram: bool = False) -> "Engine":
        cfg = cfg or load_config()
        P = cfg["paths"]
        vdir, models, ck = resolve(P["vocab_dir"]), resolve(P["models_dir"]), resolve(P["checkpoints_dir"])
        lm_path = models / "lm.pt"
        sc_path = models / "char_scorer.pt"
        for p in (vdir / "vocab.tsv", lm_path, sc_path):
            if not p.exists():
                raise MissingArtifactError(f"missing artifact: {p}. Run scripts/train_all.py first.")
        rows = read_vocab(vdir / "vocab.tsv")
        vocab = Vocab([w for w, _ in rows], [n for _, n in rows])
        dev = torch.device("cpu")
        lm = NeuralLM(lm_path, vocab, dev)
        scorer = load_scorer(sc_path, dev)
        english = set()
        if (vdir / "english_common.txt").exists():
            english = {l.strip() for l in open(vdir / "english_common.txt", encoding="utf-8") if l.strip()}
        weights = Weights()
        wj = models / "engine_config.json"
        alpha = 0.0
        if wj.exists():
            d = json.loads(wj.read_text())
            weights = Weights.from_dict(d["weights"])
            alpha = d.get("ngram_alpha", 0.0)
        ng = None
        if with_ngram and (models / "ngram.pkl").exists() and alpha > 0:
            from src.models.ngram import NGramModel
            ng = NGramModel.load(models / "ngram.pkl")
        trusted = load_variants(vdir / "variants.tsv", trusted_only=True)
        allv = load_variants(vdir / "variants.tsv", trusted_only=False)
        return cls(rows, vocab, lm, scorer, english, trusted, allv, weights, ng, alpha,
                   cfg["engine"]["max_edit_distance"], flags=flags)

    # ------------------------------------------------------------------ features
    def features(self, word: str, prev: list[str], style: StyleProfile | None = None) -> Features:
        cands = [word] + [c for c, _, _ in self.sym.candidates(word, self.sym.max_ed)[:MAX_CANDS]]
        char = self.scorer.score(word, cands).numpy().astype(np.float64)
        floor = math.log(0.5 / self.total)
        freq = np.array([math.log(self.freq[c] / self.total) if c in self.freq else floor for c in cands])
        ctx = np.zeros(len(cands))
        if self.flags.use_context:
            lp = self.lm.log_probs(prev)
            for i, c in enumerate(cands):
                j = self.vocab.stoi.get(c)
                ctx[i] = float(lp[j]) if j is not None else self.unk_ctx
        pref = None
        if style is not None and self.flags.use_style:
            pref = np.array([1.0 if style.is_preferred(c) else 0.0 for c in cands])
        return Features(cands, char, freq, ctx, pref)

    # ------------------------------------------------------------------ decisions
    def needs_candidates(self, word: str, prev: list[str] | None = None) -> tuple[bool, str]:
        """Steps 1-4 of the decision flow. Returns (consider_correcting, reason_if_kept)."""
        if len(word) < self.min_len or not word.isalpha():
            return False, "short_or_nonalpha"
        if self.flags.use_codemix and self.codemix.is_english(word, prev[-1] if prev else None):
            return False, "english"
        if self.flags.use_variants and word in self.trusted:
            return False, "approved_variant"
        if word in self.freq and self.freq[word] >= self.w.rare_count:
            return False, "known"
        return True, ""

    def decide(self, word: str, prev: list[str], style: StyleProfile | None = None) -> Decision:
        go, why = self.needs_candidates(word, prev)
        if not go:
            return Decision(word, word, 1.0, why)
        known = word in self.freq
        f = self.features(word, prev, style)
        out, conf = rerank.choose(f, self.w, known, self.flags.use_context, self.flags.use_style)
        return Decision(word, out, conf, "corrected" if out != word else ("rare_known_kept" if known else "unknown_kept"))

    def correct(self, text: str, user_style: dict[str, str] | None = None) -> dict:
        style = StyleProfile(user_style, self.groups) if (user_style is not None and self.flags.use_style) else None
        words = text.split()
        out, changes = [], []
        for i, w in enumerate(words):
            lw = w.lower()
            d = self.decide(lw, out[-4:], style)
            out.append(d.output if d.output != lw else w)
            if d.output != lw:
                changes.append({"original": w, "suggested": d.output, "confidence": round(d.confidence, 4)})
            if style is not None:
                style.observe([lw])
        return {"original": text, "corrected": " ".join(out), "changes": changes}

    def correct_word(self, word: str, prev: list[str], style: StyleProfile | None = None) -> str:
        return self.decide(word, prev, style).output

    def suggest(self, context: str, prefix: str = "", top_k: int = 3, user_style: dict[str, str] | None = None):
        style = StyleProfile(user_style, self.groups) if (user_style is not None and self.flags.use_style) else None
        return self.suggester.suggest(context.lower().split(), prefix.lower(), top_k, style)
