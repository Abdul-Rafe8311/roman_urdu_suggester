"""Validation tuning of the suggester: N-gram blend weight per context bucket, then the recent-words cache.

Tuning is done on a precomputed candidate table so a grid over weights takes seconds:
for every validation (context, target) example and typed-prefix length L in `prefix_lengths` (L = 0 is next-word
prediction, L > 0 completion after typing the first L letters), it keeps the LM probability, the normalised N-gram
score and the cache value of a candidate set: the top `topn` words of the LM and of the N-gram among the words
matching the prefix, every previous word of the sentence matching it, and the target. The rank of the target under a
mix is the number of candidates with a higher mixed probability. A word outside the candidate set could in principle
outrank the target, so the table is a (close) approximation; the chosen settings are re-checked end to end with the
real Suggester by the callers.

Objective = mean of next-word top-1, next-word top-3 and prefix-L top-3 (L >= 1), the quantities behind the
next-word accuracy and keystroke-savings metrics. Examples are disjoint across buckets, so each bucket's weight is
chosen independently; buckets with fewer than `min_bucket` next-word examples keep the global weight.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.engine.suggest import blend_bucket
from src.eval import run_eval as R

ALPHAS = tuple(round(float(a), 2) for a in np.arange(0.0, 1.0001, 0.05))
CACHE_WEIGHTS = (0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.2)
CACHE_DECAYS = (1.0, 0.9, 0.7, 0.5)


@dataclass
class Table:
    lm: np.ndarray          # [R, C] LM probability of each candidate (0 for padding)
    ng: np.ndarray          # [R, C] normalised N-gram score
    q: dict                 # decay -> [R, C] cache probability
    valid: np.ndarray       # [R, C] bool, candidate slot used
    sent: np.ndarray        # [R] index of the row's sentence (the target is always column 0)
    L: np.ndarray           # [R] prefix length of the row
    bucket: np.ndarray      # [R] bucket index
    buckets: list[str]
    n_examples: int


def build_table(lm, ngram, sentences: list[str], prefix_lengths=(0, 1, 2), topn: int = 40, C: int = 128,
                batch: int = 256, log=print) -> Table:
    vocab = lm.vocab
    vset = set(vocab.itos[3:])
    ex = R.nextword_examples(sentences, vset)
    ex_sent = [si for si, snt in enumerate(sentences) for i, w in enumerate(snt.split()) if i >= 1 and w in vset]
    assert len(ex_sent) == len(ex)
    stoi = vocab.stoi
    pref_ids: dict[str, np.ndarray] = {}

    def ids_for(prefix: str) -> np.ndarray:
        if prefix not in pref_ids:
            pref_ids[prefix] = np.array(lm.trie.ids_with_prefix(prefix), dtype=np.int64) + 3
        return pref_ids[prefix]

    rows_lm, rows_ng, rows_q, rows_t, rows_L, rows_b, rows_s = [], [], {d: [] for d in CACHE_DECAYS}, [], [], [], []
    bidx: dict[str, int] = {}
    for start in range(0, len(ex), batch):
        chunk = ex[start:start + batch]
        P = lm.log_probs_batch([c for c, _ in chunk]).exp().cpu().numpy().astype(np.float64)
        for j, (ctx, t) in enumerate(chunk):
            p = P[j]
            s = ngram.scores(ctx)
            s = s / max(s.sum(), 1e-12)
            b = bidx.setdefault(blend_bucket(ngram, ctx), len(bidx))
            hist = [stoi[w] for w in ctx if w in stoi]  # known previous words, oldest first
            qs = {}
            for d in CACHE_DECAYS:
                qv: dict[int, float] = {}
                w = 1.0
                for i in reversed(hist):
                    qv[i] = qv.get(i, 0.0) + w
                    w *= d
                tot = sum(qv.values())
                qs[d] = {i: v / tot for i, v in qv.items()} if tot > 0 else {}
            tid = stoi[t]
            for L in prefix_lengths:
                if L > 0 and len(t) <= L:
                    continue
                if L == 0:
                    top_lm = np.argpartition(-p, topn)[:topn]
                    top_ng = np.argpartition(-s, topn)[:topn]
                    hh = hist
                else:
                    ids = ids_for(t[:L])
                    k = min(topn, len(ids) - 1)
                    top_lm = ids[np.argpartition(-p[ids], k)[:k + 1]]
                    top_ng = ids[np.argpartition(-s[ids], k)[:k + 1]]
                    hh = [i for i in hist if vocab.itos[i].startswith(t[:L])]
                cand = [tid] + [i for i in dict.fromkeys([*top_lm.tolist(), *top_ng.tolist(), *hh]) if i != tid]
                cand = np.array(cand[:C], dtype=np.int64)
                n = len(cand)
                a_lm = np.zeros(C, np.float32); a_lm[:n] = p[cand]
                a_ng = np.zeros(C, np.float32); a_ng[:n] = s[cand]
                rows_lm.append(a_lm); rows_ng.append(a_ng)
                for d in CACHE_DECAYS:
                    a_q = np.zeros(C, np.float32)
                    a_q[:n] = [qs[d].get(int(i), 0.0) for i in cand]
                    rows_q[d].append(a_q)
                rows_t.append(n)  # temporarily the count of valid slots; target is always column 0
                rows_L.append(L)
                rows_b.append(b)
                rows_s.append(ex_sent[start + j])
        if (start // batch) % 40 == 0:
            log(f"  table: {start + len(chunk):,}/{len(ex):,} examples")
    nvalid = np.array(rows_t)
    valid = np.arange(C)[None, :] < nvalid[:, None]
    f32 = lambda rows: np.asarray(rows, dtype=np.float32)  # noqa: E731
    return Table(f32(rows_lm), f32(rows_ng), {d: f32(v) for d, v in rows_q.items()}, valid,
                 np.array(rows_s), np.array(rows_L), np.array(rows_b),
                 [k for k, _ in sorted(bidx.items(), key=lambda kv: kv[1])], len(ex))


def subset(tab: Table, mask: np.ndarray) -> Table:
    return Table(tab.lm[mask], tab.ng[mask], {d: q[mask] for d, q in tab.q.items()}, tab.valid[mask], tab.sent[mask],
                 tab.L[mask], tab.bucket[mask], tab.buckets, int(((tab.L == 0) & mask).sum()))


def save_table(tab: Table, path) -> None:
    np.savez(path, lm=tab.lm, ng=tab.ng, valid=tab.valid, sent=tab.sent, L=tab.L, bucket=tab.bucket,
             buckets=np.array(tab.buckets), n_examples=tab.n_examples, **{f"q_{d}": q for d, q in tab.q.items()})


def load_table(path) -> Table:
    z = np.load(path)
    q = {float(k[2:]): z[k] for k in z.files if k.startswith("q_")}
    return Table(z["lm"], z["ng"], q, z["valid"], z["sent"], z["L"], z["bucket"], [str(b) for b in z["buckets"]],
                 int(z["n_examples"]))


def crossfit_blend(tab: Table, folds: int = 2, block: int = 50, min_bucket: int = 500) -> dict:
    """Held-out check of per-bucket weights: sentences are split into `folds` folds by blocks of `block` consecutive
    sentences (neighbouring validation lines are often spelling variants of one sentence, so they stay together);
    weights are tuned on the other folds and scored on the held-out one. Returns mean held-out objectives."""
    fold = (tab.sent // block) % folds
    res = {"global": [], "per_bucket": []}
    for k in range(folds):
        tr, te = subset(tab, fold != k), subset(tab, fold == k)
        a, by_b, _ = tune_blend(tr, min_bucket, log=lambda s: None)
        res["global"].append(objective(metrics(te, ranks(te, np.full(len(te.L), a)))))
        res["per_bucket"].append(objective(metrics(te, ranks(te, row_alphas(te, a, by_b)))))
    return {k: float(np.mean(v)) for k, v in res.items()} | {"folds": {k: v for k, v in res.items()}}


def ranks(tab: Table, alpha: np.ndarray, lam: float = 0.0, decay: float = 1.0, rows: np.ndarray | None = None
          ) -> np.ndarray:
    """Rank (0 = first) of the target in each row under the mix; `alpha` is per row."""
    sl = slice(None) if rows is None else rows
    a = alpha[:, None]
    mix = (1 - a) * tab.lm[sl] + a * tab.ng[sl]
    if lam > 0:
        mix = (1 - lam) * mix + lam * tab.q[decay][sl]
    mix = np.where(tab.valid[sl], mix, -1.0)
    return (mix > mix[:, :1]).sum(1)


def metrics(tab: Table, r: np.ndarray, rows: np.ndarray | None = None) -> dict[str, float]:
    L = tab.L if rows is None else tab.L[rows]
    out = {}
    for l in np.unique(L):
        m = L == l
        if l == 0:
            out["top1"] = float((r[m] < 1).mean())
            out["top3"] = float((r[m] < 3).mean())
        else:
            out[f"prefix{l}_top3"] = float((r[m] < 3).mean())
    return out


def objective(m: dict[str, float]) -> float:
    return float(np.mean(list(m.values())))


def _row_weights(tab: Table) -> np.ndarray:
    """Per-row weight so that sum(weight * hit) = objective: each metric is a mean over its own rows."""
    w = np.ones(len(tab.L))  # L = 0 rows count twice (top-1 and top-3), see _bucket_score
    for l in np.unique(tab.L):
        w[tab.L == l] /= (tab.L == l).sum()
    return w


def _bucket_score(tab: Table, r: np.ndarray, rows: np.ndarray, w: np.ndarray) -> float:
    L = tab.L[rows]
    hit3 = (r < 3).astype(np.float64)
    hit1 = (r < 1).astype(np.float64)
    return float((w[rows] * (hit3 + np.where(L == 0, hit1, 0.0))).sum())


def tune_blend(tab: Table, min_bucket: int = 500, log=print) -> tuple[float, dict[str, float], dict]:
    """Global N-gram weight, then one weight per bucket. Returns (alpha, {bucket: alpha}, report)."""
    best_g, best_obj, grid = 0.0, -1.0, {}
    for a in ALPHAS:
        m = metrics(tab, ranks(tab, np.full(len(tab.L), a)))
        grid[a] = objective(m)
        if grid[a] > best_obj + 1e-12:
            best_g, best_obj = a, grid[a]
    log(f"global alpha: {best_g} (objective {best_obj:.4f})")
    w = _row_weights(tab)
    by_bucket, rep = {}, {}
    for bi, name in enumerate(tab.buckets):
        rows = np.flatnonzero(tab.bucket == bi)
        n0 = int((tab.L[rows] == 0).sum())
        if n0 < min_bucket:
            rep[name] = {"n": n0, "alpha": best_g, "note": "too few examples: global alpha"}
            continue
        scores = {a: _bucket_score(tab, ranks(tab, np.full(len(rows), a), rows=rows), rows, w) for a in ALPHAS}
        top = max(scores.values())
        a = min((a for a, v in scores.items() if v >= top - 1e-12), key=lambda x: abs(x - best_g))  # ties -> global
        by_bucket[name] = a
        rep[name] = {"n": n0, "alpha": a, "gain_vs_global": round(top - scores[best_g], 6)}
    alpha_rows = np.array([by_bucket.get(tab.buckets[b], best_g) for b in tab.bucket])
    m = metrics(tab, ranks(tab, alpha_rows))
    log(f"per-bucket alpha: objective {objective(m):.4f} {m}")
    return best_g, by_bucket, {"global_grid": grid, "buckets": rep, "per_bucket_metrics": m,
                               "global_metrics": metrics(tab, ranks(tab, np.full(len(tab.L), best_g)))}


def row_alphas(tab: Table, alpha: float, by_bucket: dict[str, float]) -> np.ndarray:
    return np.array([by_bucket.get(tab.buckets[b], alpha) for b in tab.bucket])


def tune_cache(tab: Table, alpha_rows: np.ndarray, log=print) -> tuple[dict, dict]:
    """Grid over cache weight x decay at fixed blend weights. Returns ({weight, decay}, {(lam, decay): metrics})."""
    res = {}
    for lam in CACHE_WEIGHTS:
        for d in (CACHE_DECAYS if lam > 0 else (1.0,)):
            res[(lam, d)] = metrics(tab, ranks(tab, alpha_rows, lam, d))
    best = max(res, key=lambda k: (round(objective(res[k]), 12), -k[0]))
    log(f"cache: best weight {best[0]} decay {best[1]} objective {objective(res[best]):.4f} "
        f"(no cache {objective(res[(0.0, 1.0)]):.4f})")
    return {"weight": best[0], "decay": best[1]}, res
