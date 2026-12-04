"""Stage (and optionally upload) the Hugging Face Space: code plus the deployed runtime files, nothing else.

Copied: src/, configs/default.yaml, the Space files in space/ (Dockerfile, README.md, requirements.txt), the deployed
models (lm.pt, char_scorer.pt, engine_config.json, ngram.pkl) and the vocab files the engine reads.
Never copied: data/raw, the train/validation/test text, gold sets, typo sets, synthetic sentences, checkpoints, the
older model versions in artifacts/models/.

The deployed engine builds its chat dictionary from data/synthetic/chat_train_v1.txt, but it only uses the set of
words in it. So the Space gets data/vocab/chat_words_v1.txt (the unique words, one per line) in place of the
sentences, and its config points there. `--check` loads both engines and confirms they answer the same.

Run:  python scripts/build_space.py --out /tmp/likho_space --check [--upload abdulrafe8311/likho]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ["lm.pt", "char_scorer.pt", "engine_config.json", "ngram.pkl"]
VOCAB = ["vocab.tsv", "english_common.txt", "english_known.txt", "variants.tsv", "short_form_next.tsv"]
CHAT_WORDS = "chat_words_v1.txt"
CHECK_TEXTS = ["mjhe ap se baat krni hai", "kal k mtch ka kia scene hai", "wo bhot acha hai main ghr ja rha hon",
               "ali k ghar krna", "yr kal milty hain", "mere pas time nai hy", "kitchen me khana bana rhi hon"]


def stage(out: Path) -> None:
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(ROOT / "src", out / "src", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for name in ("Dockerfile", "README.md", "requirements.txt", ".dockerignore"):
        shutil.copy2(ROOT / "space" / name, out / name)

    conf = json.loads((ROOT / "artifacts/models/engine_config.json").read_text())
    chat_src = ROOT / "data/synthetic" / conf["dictionary"]["chat_file"]
    (out / "artifacts/models").mkdir(parents=True)
    for name in MODELS:
        shutil.copy2(ROOT / "artifacts/models" / name, out / "artifacts/models" / name)
    conf["dictionary"]["chat_file"] = CHAT_WORDS
    (out / "artifacts/models/engine_config.json").write_text(json.dumps(conf, indent=2) + "\n")

    (out / "data/vocab").mkdir(parents=True)
    for name in VOCAB:
        shutil.copy2(ROOT / "data/vocab" / name, out / "data/vocab" / name)
    # same word set load_extra_words builds from the sentences (lower-cased, whitespace-split, any count)
    words = sorted({w for line in open(chat_src, encoding="utf-8") for w in line.lower().split()})
    (out / "data/vocab" / CHAT_WORDS).write_text("\n".join(words) + "\n", encoding="utf-8")

    cfg = (ROOT / "configs/default.yaml").read_text()
    old = "synthetic_dir: data/synthetic"
    assert old in cfg, "configs/default.yaml no longer has the synthetic_dir line this script rewrites"
    (out / "configs").mkdir()
    (out / "configs/default.yaml").write_text(cfg.replace(old, "synthetic_dir: data/vocab", 1))


def answers(root: Path) -> tuple:
    """Load the engine from `root` in a clean interpreter state and collect its answers."""
    for m in [m for m in sys.modules if m == "src" or m.startswith("src.")]:
        del sys.modules[m]
    sys.path.insert(0, str(root))
    try:
        from src.engine.engine import Engine
        eng = Engine.load(with_ngram=True)
        out = [eng.correct(t, {}) for t in CHECK_TEXTS]
        out += [eng.suggest(t, "", 5, {}) for t in ("mein kal", "mujhe ye kaam", "kya haal")]
        return sorted(eng.extra), sorted(eng.protected_extra or []), out
    finally:
        sys.path.remove(str(root))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--check", action="store_true", help="confirm the staged engine answers like the local one")
    ap.add_argument("--upload", metavar="REPO_ID", help="upload the staged folder to this Space")
    a = ap.parse_args()
    stage(a.out)
    size = sum(p.stat().st_size for p in a.out.rglob("*") if p.is_file())
    print(f"staged {a.out} ({size / 1e6:.1f} MB)")
    if a.check:
        local, staged = answers(ROOT), answers(a.out)
        if local != staged:
            sys.exit("staged engine differs from the local engine")
        print(f"check ok: {len(local[0])} extra words, {len(local[2])} answers identical")
    if a.upload:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(a.upload, repo_type="space", space_sdk="docker", exist_ok=True)
        info = api.upload_folder(repo_id=a.upload, repo_type="space", folder_path=a.out,
                                 commit_message="Deploy Likho", delete_patterns=["src/**", "artifacts/**", "data/**", "configs/**"])
        print("uploaded:", info)


if __name__ == "__main__":
    main()
