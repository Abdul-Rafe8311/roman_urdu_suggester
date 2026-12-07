"""Zip the runtime files a fresh clone needs to run the app: the same set build_space.py stages for the Space.

Contents (paths relative to the repo root, so unzip the archive in the repo root):
  artifacts/models/  lm.pt, char_scorer.pt, ngram.pkl, engine_config.json (chat_file -> chat_words_v1.txt)
  data/vocab/        vocab.tsv, english_common.txt, english_known.txt, short_form_next.tsv
                     (variants.tsv is also needed but is in git, so it is left out and unzipping never overwrites it)
  data/synthetic/    chat_words_v1.txt (the unique words of chat_train_v1.txt, which is all the engine uses)
No training text, gold/typo sets, chat sentences, checkpoints or older model versions.

Run:  python scripts/build_runtime_zip.py [--out likho_runtime.zip]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import zipfile
from pathlib import Path

from build_space import CHAT_WORDS, MODELS, ROOT, VOCAB


def build(out: Path) -> None:
    conf = json.loads((ROOT / "artifacts/models/engine_config.json").read_text())
    chat_src = ROOT / "data/synthetic" / conf["dictionary"]["chat_file"]
    words = sorted({w for line in open(chat_src, encoding="utf-8") for w in line.lower().split()})
    conf["dictionary"]["chat_file"] = CHAT_WORDS
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name in MODELS:
            if name == "engine_config.json":
                z.writestr(f"artifacts/models/{name}", json.dumps(conf, indent=2) + "\n")
            else:
                z.write(ROOT / "artifacts/models" / name, f"artifacts/models/{name}")
        tracked = set(subprocess.run(["git", "ls-files", "data/vocab"], cwd=ROOT, capture_output=True, text=True,
                                     check=True).stdout.split())
        for name in VOCAB:
            if f"data/vocab/{name}" in tracked:
                continue
            z.write(ROOT / "data/vocab" / name, f"data/vocab/{name}")
        z.writestr(f"data/synthetic/{CHAT_WORDS}", "\n".join(words) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "likho_runtime.zip")
    a = ap.parse_args()
    build(a.out)
    with zipfile.ZipFile(a.out) as z:
        for i in z.infolist():
            print(f"{i.file_size / 1e6:9.2f} MB  {i.filename}")
    print(f"wrote {a.out} ({a.out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
