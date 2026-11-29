"""One-command workflow: data -> vocab -> typos -> baselines -> neural models -> tuning -> evaluation -> ablation -> error analysis -> export.

Each step runs as a subprocess and a failure stops the pipeline (nothing is silently skipped).
Use --from STEP to resume at a later step, e.g. `python scripts/train_all.py --from tune`.
Neural training steps resume from their checkpoints automatically.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STEPS = [
    ("prepare", ["scripts/prepare_data.py"]),
    ("vocab", ["scripts/build_vocab.py"]),
    ("typos", ["scripts/generate_typos.py"]),
    ("baselines", ["scripts/train_baselines.py"]),
    ("lm", ["scripts/train_lm.py"]),
    ("char", ["scripts/train_char.py"]),
    ("tune", ["scripts/tune_engine.py"]),
    # stage 7 (correction fixes), in place: tune_engine.py rewrites engine_config.json without its keys
    ("fixes", ["scripts/tune_fixes.py", "--out-dir", "artifacts/models"]),
    ("skeleton", ["scripts/tune_skeleton.py", "--out-dir", "artifacts/models"]),   # stage 8: bhot -> bohot
    ("forms", ["scripts/tune_valid_forms.py", "--out-dir", "artifacts/models"]),   # stage 9: mehnga stays mehnga
    ("shortforms", ["scripts/tune_short_forms.py", "--write"]),   # k = ki / ke / ka readings (next-word counts)
    ("suggest", ["scripts/tune_suggest.py"]),
    ("evaluate", ["scripts/evaluate.py"]),
    ("ablation", ["-m", "src.eval.ablation"]),
    ("errors", ["-m", "src.eval.error_analysis"]),
    ("export", ["scripts/export.py"]),
    ("benchmark", ["scripts/benchmark.py"]),
    ("slides", ["scripts/make_slides.py"]),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", default=STEPS[0][0], choices=[s for s, _ in STEPS])
    ap.add_argument("--only", choices=[s for s, _ in STEPS])
    a = ap.parse_args()
    started = False
    for name, cmd in STEPS:
        started = started or name == a.start
        if not started or (a.only and name != a.only):
            continue
        print(f"\n===== {name}: python {' '.join(cmd)} =====", flush=True)
        r = subprocess.run([sys.executable, *cmd], cwd=ROOT)
        if r.returncode != 0:
            sys.exit(f"step '{name}' failed (exit {r.returncode}); fix and rerun with --from {name}")


if __name__ == "__main__":
    main()
