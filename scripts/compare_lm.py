"""Compare two GRU LM checkpoints on identical test examples (before vs after a retrain).

For each checkpoint:
  * LM only (torch fp32):           next-word top-1/3/5, prefix top-3, perplexity
  * LM only (ONNX dynamic INT8):    top-1/3 and file size -- the deployable model (budget: 25 MB)
  * engine suggester (LM + n-gram blend, alpha from engine_config.json): top-1/3 and simulated keystroke savings
    (same 300 test sentences and same simulation as scripts/evaluate.py)
Writes experiments/lm_comparison.csv (or --out). --split val scores the validation split instead of test, for choosing
between models without touching test.

    python scripts/compare_lm.py --before artifacts/models/lm_run2_8M.pt --after artifacts/models/lm.pt
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
import torch  # noqa: E402
from onnxruntime.quantization import QuantType, quantize_dynamic  # noqa: E402

from src.engine.suggest import Suggester  # noqa: E402
from src.eval import metrics as M  # noqa: E402
from src.eval import run_eval as R  # noqa: E402
from src.models.lm import NeuralLM  # noqa: E402
from src.seed import load_config, resolve, set_seed  # noqa: E402
from src.utils.text import Vocab  # noqa: E402


def int8_eval(lm: NeuralLM, ex, tmp: Path, tag: str) -> dict[str, float]:
    fp32, int8 = tmp / f"{tag}.onnx", tmp / f"{tag}.int8.onnx"
    torch.onnx.export(lm.model, (torch.zeros(1, lm.ctx_len, dtype=torch.long),), str(fp32), input_names=["context"],
                      output_names=["logits"], dynamic_axes={"context": {0: "batch"}, "logits": {0: "batch"}},
                      opset_version=17, dynamo=False)
    quantize_dynamic(fp32, int8, weight_type=QuantType.QInt8)
    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(str(int8), so, providers=["CPUExecutionProvider"])
    hit1 = hit3 = 0
    for i in range(0, len(ex), 512):
        chunk = ex[i:i + 512]
        X = torch.cat([lm._ids(c) for c, _ in chunk]).numpy()
        logits = sess.run(None, {"context": X})[0]
        logits[:, :3] = -1e9
        top = np.argsort(-logits, 1)[:, :3]
        for j, (_, t) in enumerate(chunk):
            tid = lm.vocab.stoi[t]
            hit1 += top[j, 0] == tid
            hit3 += tid in top[j]
    return {"int8_top1": hit1 / len(ex), "int8_top3": hit3 / len(ex), "int8_size_mb": M.dir_size_mb(int8)}


def evaluate(path: Path, vocab: Vocab, ngram, alpha: float, d: dict, cfg: dict, tmp: Path, tag: str) -> dict:
    E = cfg["eval"]
    lm = NeuralLM(path, vocab, torch.device("cpu"))
    vset = set(vocab.itos[3:])
    out: dict[str, float] = {}
    ex = R.nextword_examples(d["sentences"], vset)
    lm_pred = lambda c, k, p: [w for w, _ in lm.predict(c, k, p)]  # noqa: E731
    out.update({f"lm_{k}": v for k, v in R.eval_nextword(lm_pred, ex, tuple(E["top_k"])).items()})
    out.update({f"lm_{k}": v for k, v in R.eval_prefix(lm_pred, ex, tuple(E["prefix_lengths"])).items()})
    lps = []
    for i in range(0, len(ex), 512):
        chunk = ex[i:i + 512]
        lp = lm.log_probs_batch([c for c, _ in chunk])
        lps += [float(lp[j, vocab.stoi[t]]) for j, (_, t) in enumerate(chunk)]
    out["lm_perplexity"] = M.perplexity(lps)
    out.update(int8_eval(lm, ex, tmp, tag))
    out["lm_keystroke_savings_pct"] = M.keystroke_savings(d["ks_sentences"], lambda c, p, k: lm_pred(c, k, p), 3)["savings_pct"]
    sug = Suggester(lm, ngram, alpha)
    eng_pred = lambda c, k, p: [w for w, _ in sug.suggest(c, p, k)]  # noqa: E731
    out.update({f"engine_{k}": v for k, v in R.eval_nextword(eng_pred, ex, (1, 3)).items()})
    out["engine_keystroke_savings_pct"] = M.keystroke_savings(d["ks_sentences"], lambda c, p, k: eng_pred(c, k, p), 3)["savings_pct"]
    out["n_examples"] = len(ex)
    print(tag, {k: round(v, 4) for k, v in out.items()}, flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", required=True, type=Path)
    ap.add_argument("--after", required=True, type=Path)
    ap.add_argument("--split", choices=("test", "val"), default="test")
    ap.add_argument("--out", type=Path, help="results CSV (default: experiments/lm_comparison.csv)")
    args = ap.parse_args()
    cfg = load_config()
    set_seed(cfg["seed"])
    P, E = cfg["paths"], cfg["eval"]
    vocab = Vocab.from_tsv(resolve(P["vocab_dir"]) / "vocab.tsv")
    models = resolve(P["models_dir"])
    alpha = json.loads((models / "engine_config.json").read_text()).get("ngram_alpha", 0.0)
    from src.models.ngram import NGramModel
    ngram = NGramModel.load(models / "ngram.pkl") if alpha > 0 else None
    sents = M.sample(R.read_lines(resolve(P["interim_dir"]) / f"{args.split}.txt"), E["test_sentences"], cfg["seed"])
    d = {"sentences": sents, "ks_sentences": sents[:300]}  # same sample and 300-sentence slice as evaluate.py
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for tag, path in (("before", args.before), ("after", args.after)):
            for k, v in evaluate(path, vocab, ngram, alpha, d, cfg, Path(tmp), tag).items():
                rows.append({"model": tag, "task": "next_word", "metric": k, "value": round(float(v), 4),
                             "subset": args.split, "notes": f"{path.name}; engine = LM + n-gram alpha {alpha}"})
    out = args.out or resolve(P["experiments_dir"]) / "lm_comparison.csv"
    M.write_results(out, rows)
    print("wrote", out)


if __name__ == "__main__":
    main()
