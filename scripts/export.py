"""M7: export the LM and char scorer to ONNX, apply dynamic INT8 quantization, and compare outputs with PyTorch.

Writes artifacts/export/{lm.onnx, lm.int8.onnx, char_scorer.onnx, char_scorer.int8.onnx, export_report.json}.
Parity is checked on >= 100 representative inputs (real test contexts / typo pairs).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
import torch  # noqa: E402
from onnxruntime.quantization import QuantType, quantize_dynamic  # noqa: E402

from src.eval import metrics as M  # noqa: E402
from src.eval import run_eval as R  # noqa: E402
from src.models.char_scorer import MAXLEN, encode_batch, load_scorer  # noqa: E402
from src.models.lm import NeuralLM  # noqa: E402
from src.seed import load_config, resolve  # noqa: E402
from src.utils.export_utils import ExportScorer  # noqa: E402
from src.utils.text import Vocab  # noqa: E402


def session(path: Path) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.log_severity_level = 3
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def export(model: torch.nn.Module, args: tuple, path: Path, names_in, names_out, dyn) -> None:
    torch.onnx.export(model, args, str(path), input_names=names_in, output_names=names_out, dynamic_axes=dyn,
                      opset_version=17, dynamo=False)


def main() -> None:
    cfg = load_config()
    P = cfg["paths"]
    out = resolve(P["export_dir"])
    out.mkdir(parents=True, exist_ok=True)
    vocab = Vocab.from_tsv(resolve(P["vocab_dir"]) / "vocab.tsv")
    models = resolve(P["models_dir"])
    report: dict = {}

    # ---------------- LM ----------------
    lm = NeuralLM(models / "lm.pt", vocab)
    export(lm.model, (torch.zeros(1, lm.ctx_len, dtype=torch.long),), out / "lm.onnx", ["context"], ["logits"],
           {"context": {0: "batch"}, "logits": {0: "batch"}})
    quantize_dynamic(out / "lm.onnx", out / "lm.int8.onnx", weight_type=QuantType.QInt8)
    sents = R.read_lines(resolve(P["interim_dir"]) / "test.txt")
    ctxs = []
    for s in sents[:400]:
        w = s.split()
        if len(w) > 2:
            ctxs.append(w[: min(len(w) - 1, 4)])
    ctxs = ctxs[:200]
    X = torch.cat([lm._ids(c) for c in ctxs])
    with torch.no_grad():
        ref = lm.model(X).numpy()
    for tag in ("lm.onnx", "lm.int8.onnx"):
        got = session(out / tag).run(None, {"context": X.numpy()})[0]
        ref_top = np.argsort(-ref[:, 3:], 1)[:, :3]
        got_top = np.argsort(-got[:, 3:], 1)[:, :3]
        report[tag] = {"n_inputs": len(ctxs), "max_abs_logit_diff": float(np.abs(ref - got).max()),
                       "mean_abs_logit_diff": float(np.abs(ref - got).mean()),
                       "top1_agreement": float((ref_top[:, 0] == got_top[:, 0]).mean()),
                       "top3_set_agreement": float(np.mean([set(a) == set(b) for a, b in zip(ref_top, got_top)])),
                       "size_mb": M.dir_size_mb(out / tag)}

    # ---------------- char scorer ----------------
    sc = load_scorer(models / "char_scorer.pt")
    ex = ExportScorer(sc).eval()
    rows = R.read_typo_rows(resolve(P["processed_dir"]) / "typo_test.tsv")[:200]
    from src.models.edit_corrector import SymSpell
    from src.data.vocab import read_vocab
    sym = SymSpell(read_vocab(resolve(P["vocab_dir"]) / "vocab.tsv"), 2)

    def prep(noisy: str, cands: list[str]):
        x, l = encode_batch([noisy], torch.device("cpu"))
        cx, cl = encode_batch(cands, torch.device("cpu"))
        pad = lambda t: torch.nn.functional.pad(t, (0, MAXLEN - t.shape[1]))  # noqa: E731
        return pad(x), pad(cx), l, cl

    n0, c0, l0, cl0 = prep("ghr", ["ghar", "gher", "ghr"])
    export(ex, (n0, c0, l0, cl0), out / "char_scorer.onnx", ["noisy", "cands", "noisy_len", "cand_len"], ["logits"],
           {"cands": {0: "n"}, "cand_len": {0: "n"}, "logits": {0: "n"}})
    quantize_dynamic(out / "char_scorer.onnx", out / "char_scorer.int8.onnx", weight_type=QuantType.QInt8)
    cases = []
    for noisy, clean, _, _ in rows:
        cands = [noisy] + [c for c, _, _ in sym.candidates(noisy, 2)[:10]]
        if len(cands) > 1:
            cases.append((noisy, cands))
    wrapper_diff = 0.0
    diffs = {"char_scorer.onnx": [], "char_scorer.int8.onnx": []}
    agree = {"char_scorer.onnx": [], "char_scorer.int8.onnx": []}
    sess = {t: session(out / t) for t in diffs}
    for noisy, cands in cases:
        ref = sc.score(noisy, cands).numpy()
        n, c, l, cl = prep(noisy, cands)
        with torch.no_grad():
            wrapper_diff = max(wrapper_diff, float(np.abs(ex(n, c, l, cl).numpy() - ref).max()))
        for t, s in sess.items():
            got = s.run(None, {"noisy": n.numpy(), "cands": c.numpy(), "noisy_len": l.numpy(), "cand_len": cl.numpy()})[0]
            diffs[t].append(np.abs(ref - got).max())
            agree[t].append(int(np.argmax(ref[1:]) == np.argmax(got[1:])) if len(ref) > 1 else 1)
    report["char_scorer_wrapper_vs_packed_max_abs_diff"] = wrapper_diff
    for t in diffs:
        report[t] = {"n_inputs": len(cases), "max_abs_logit_diff": float(np.max(diffs[t])),
                     "mean_abs_logit_diff": float(np.mean(diffs[t])), "best_candidate_agreement": float(np.mean(agree[t])),
                     "size_mb": M.dir_size_mb(out / t)}
    report["total_fp32_mb"] = report["lm.onnx"]["size_mb"] + report["char_scorer.onnx"]["size_mb"]
    report["total_int8_mb"] = report["lm.int8.onnx"]["size_mb"] + report["char_scorer.int8.onnx"]["size_mb"]
    (out / "export_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
