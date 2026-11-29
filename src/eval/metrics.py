"""Metric functions shared by all models and the final engine."""
from __future__ import annotations

import csv
import math
import random
import statistics
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterable, Sequence


def topk_accuracy(ranked: Sequence[Sequence[str]], targets: Sequence[str], ks=(1, 3, 5)) -> dict[str, float]:
    n = max(1, len(targets))
    return {f"top{k}": sum(t in r[:k] for r, t in zip(ranked, targets)) / n for k in ks}


def perplexity(logprobs: Iterable[float]) -> float:
    lp = list(logprobs)
    return math.exp(-sum(lp) / max(1, len(lp)))


def correction_metrics(rows: Sequence[tuple[str, str, str]],
                       real_word: Callable[[str], bool] | None = None) -> dict[str, float]:
    """rows: (noisy, clean, predicted).

    - accuracy: share of true typos (noisy != clean) whose prediction equals clean
    - false_correction_rate: share of already-correct words (noisy == clean) that were changed
    - precision: of all changes made, share that produced the clean word
    - recall: same as accuracy (typos fixed / typos present)

    With `real_word` (noisy -> bool), typos are also split into real-word typos (the typo is itself a frequent valid
    word, e.g. bhai -> bai, kar -> ka) and non-word typos, reported as accuracy_realword / accuracy_nonword.
    """
    typos = [(n, c, p) for n, c, p in rows if n != c]
    ok = [(n, c, p) for n, c, p in rows if n == c]
    fixed = sum(p == c for _, c, p in typos)
    changed = [(n, c, p) for n, c, p in rows if p != n]
    right_changes = sum(p == c for _, c, p in changed)
    res = {
        "accuracy": fixed / max(1, len(typos)),
        "false_correction_rate": sum(p != n for n, _, p in ok) / max(1, len(ok)),
        "precision": right_changes / max(1, len(changed)),
        "recall": fixed / max(1, len(typos)),
        "n_typos": len(typos), "n_unchanged": len(ok),
    }
    if real_word is not None:
        rw = [p == c for n, c, p in typos if real_word(n)]
        nw = [p == c for n, c, p in typos if not real_word(n)]
        res.update({"accuracy_nonword": sum(nw) / max(1, len(nw)), "accuracy_realword": sum(rw) / max(1, len(rw)),
                    "n_nonword_typos": len(nw), "n_realword_typos": len(rw)})
    return res


def keep_rate(words: Sequence[str], preds: Sequence[str]) -> float:
    return sum(w == p for w, p in zip(words, preds)) / max(1, len(words))


def keystroke_savings(sentences: Sequence[str], suggest: Callable[[list[str], str, int], list[str]],
                      k: int = 3) -> dict[str, float]:
    """Simulated typing. For each word the user types characters one by one; after each keystroke the engine
    shows top-k completions given the previous words. If the target is among them, the user accepts it with one
    keystroke (tap) and the rest of the word's characters are saved. Before typing anything, the next-word
    suggestions (empty prefix) are also checked. A space after each word costs one keystroke in both modes.
    Savings = 1 - keystrokes_with / keystrokes_without. Assumes the user always notices and accepts a correct suggestion.
    """
    base = used = 0
    for s in sentences:
        w = s.split()
        for i, tgt in enumerate(w):
            ctx = w[:i]  # whole sentence so far (models read their own window; the recent-words cache reads all)
            base += len(tgt) + 1
            typed = 0
            cost = len(tgt) + 1
            for p in range(0, len(tgt)):
                if tgt in suggest(ctx, tgt[:p], k):
                    cost = p + 1 + 1  # typed p chars + 1 tap (tap also inserts the trailing space)
                    break
            used += min(cost, len(tgt) + 1)
    return {"keystrokes_without": base, "keystrokes_with": used, "savings_pct": 100 * (1 - used / max(1, base))}


def latency_ms(fn: Callable[[], object], n: int = 200, warmup: int = 10) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t) * 1000)
    ts.sort()
    return {"median_ms": statistics.median(ts), "p95_ms": ts[int(0.95 * (len(ts) - 1))]}


def dir_size_mb(path: Path) -> float:
    p = Path(path)
    if p.is_file():
        return p.stat().st_size / 1e6
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e6


def write_results(path: Path, rows: list[dict]) -> None:
    """Write a results CSV with columns model, task, metric, value, subset, notes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = ["model", "task", "metric", "value", "subset", "notes"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in cols})


def log_experiment(path: Path, exp_id: str, model: str, hparams: dict, dataset: str, metrics: dict,
                   duration_s: float, notes: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["date", "experiment_id", "model", "hyperparameters", "dataset_version", "metrics",
                        "duration_s", "notes"])
        w.writerow([datetime.now().isoformat(timespec="seconds"), exp_id, model, repr(hparams), dataset,
                    repr({k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()}),
                    round(duration_s, 1), notes])


def sample(items: list, n: int, seed: int) -> list:
    if n <= 0 or n >= len(items):
        return list(items)
    return random.Random(seed).sample(items, n)
