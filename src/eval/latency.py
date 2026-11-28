"""Latency benchmark for the engine that exercises the real correction path.

Why this exists: the old benchmark timed `Engine.correct` on *clean* test sentences. Almost every clean word is a
frequent in-vocabulary word, so `Engine.needs_candidates` returns early ("known") and the char scorer and LM never
run. The median (~0.02 ms per sentence) was therefore the cost of a few dict lookups, not of correction; only the p95
(~5 ms) caught the rare sentence that reached the models. Here we time:

- `correct_clean`  : clean sentences (the fast path, reported for completeness)
- `correct_noisy`  : the same sentences with synthetic typos injected (what a user actually sends to /correct)
- `correct_word`   : one typo word that needs candidates (char scorer + LM context), from typo_test.tsv
- `suggest`        : next-word suggestion over varied real contexts (not one fixed context)
"""
from __future__ import annotations

import random
from collections import defaultdict

from src.eval import metrics as M


def inject_typos(sentences: list[str], typo_rows, rate: float = 0.25, seed: int = 0) -> tuple[list[str], float]:
    """Replace each word that has a known noisy form with probability `rate`. Returns (texts, typos per sentence)."""
    noisy = defaultdict(list)
    for n, c, _, _ in typo_rows:
        if n != c:
            noisy[c].append(n)
    rng, out, hits = random.Random(seed), [], 0
    for s in sentences:
        w = s.split()
        for i, t in enumerate(w):
            if t in noisy and rng.random() < rate:
                w[i] = rng.choice(noisy[t])
                hits += 1
        out.append(" ".join(w))
    return out, hits / max(1, len(sentences))


def engine_latency(eng, sentences: list[str], typo_rows, n: int = 200, seed: int = 0) -> dict[str, dict[str, float]]:
    sents = sentences[:n]
    noisy, typos_per_sent = inject_typos(sents, typo_rows, seed=seed)
    words = [(nz, pw.split()) for nz, c, _, pw in typo_rows[: 4 * n] if nz != c]
    words = [(w, p) for w, p in words if eng.needs_candidates(w, p)[0]][:n]
    ctxs = [s.split()[: max(1, len(s.split()) // 2)] for s in sents]

    def cyc(xs):
        it = iter(xs * 1000)
        return lambda: next(it)

    nc, nn, nw, nx = cyc(sents), cyc(noisy), cyc(words), cyc(ctxs)
    res = {
        "correct_clean": M.latency_ms(lambda: eng.correct(nc()), n=n),
        "correct_noisy": M.latency_ms(lambda: eng.correct(nn()), n=n),
        "correct_word": M.latency_ms(lambda: eng.decide(*nw()), n=len(words)),
        "suggest": M.latency_ms(lambda: eng.suggester.suggest(nx(), "", 3), n=n),
    }
    res["correct_noisy"]["typos_per_sentence"] = typos_per_sent
    res["correct_noisy"]["words_per_sentence"] = sum(len(s.split()) for s in sents) / max(1, len(sents))
    return res
