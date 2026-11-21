import torch

from src.models.char_scorer import CharScorer, encode_batch
from src.models.edit_corrector import EditCorrector, SymSpell, osa_distance
from src.models.lm import GRULM, NeuralLM, make_windows
from src.models.ngram import NGramModel
from src.utils.export_utils import ExportScorer

from conftest import VOCAB_ROWS


def tiny_ngram(tiny_vocab):
    sents = ["mein ghar ja raha hon", "mein ghar ja raha hon", "mein kal aaunga", "tum kya kar rahay ho",
             "mein kal jaunga", "mein kal aaunga"]
    return NGramModel(tiny_vocab).fit(sents)


def test_ngram_ranking_and_prefix(tiny_vocab):
    ng = tiny_ngram(tiny_vocab)
    top = [w for w, _ in ng.predict(["mein", "kal"], 3)]
    assert top[0] == "aaunga"
    pre = [w for w, _ in ng.predict(["mein", "kal"], 3, prefix="aa")]
    assert pre == ["aaunga"] or pre[0] == "aaunga"
    assert all(w.startswith("aa") for w in pre)
    assert ng.predict(["mein"], 3, prefix="zzz") == []
    assert ng.predict(["unseenword", "another"], 3)        # unknown context still returns suggestions
    assert 0 < ng.prob(["mein", "kal"], "aaunga") < 1


def test_osa_distance():
    assert osa_distance("ghar", "ghar") == 0 and osa_distance("ghr", "ghar") == 1 and osa_distance("ghra", "ghar") == 1


def test_edit_corrector_policy():
    ed = EditCorrector(VOCAB_ROWS, 2, protected={"hello"})
    assert ed.correct_word("ghar") == "ghar"            # known words untouched
    assert ed.correct_word("hello") == "hello"          # protected
    assert ed.correct_word("rahaa") == "raha"
    assert ed.correct_word("zzzzzzzz") == "zzzzzzzz"    # no candidates -> unchanged
    assert [c for c, _, _ in SymSpell(VOCAB_ROWS).candidates("jaunge", 1)] == ["jaunga"]


def test_neural_lm_inference(tmp_path, tiny_vocab):
    c = {"emb_dim": 16, "hidden_dim": 32, "layers": 1, "dropout": 0.0, "context_len": 4}
    m = GRULM(len(tiny_vocab), 16, 32, 1, 0.0)
    torch.save({"model": m.state_dict(), "cfg": c, "vocab_size": len(tiny_vocab)}, tmp_path / "lm.pt")
    lm = NeuralLM(tmp_path / "lm.pt", tiny_vocab)
    out = lm.predict(["mein", "kal"], 5)
    assert len(out) == 5 and all(w in tiny_vocab.stoi and not w.startswith("<") for w, _ in out)
    assert abs(float(lm.log_probs(["mein"]).exp().sum()) - 1.0) < 1e-3
    pre = lm.predict(["mein"], 3, prefix="aa")
    assert {w for w, _ in pre} <= {"aaj", "aaunga"}
    assert lm.predict([], 3)                      # empty context handled
    assert lm.predict(["neverseen"], 3)           # unknown word -> <unk> context


def test_windows_never_target_unk(tiny_vocab):
    X, Y = make_windows(["mein ghar xyzzy ja"], tiny_vocab, 4, 100, 0)
    assert (Y != 1).all() and X.shape[1] == 4


def test_char_scorer_and_export_wrapper_parity():
    torch.manual_seed(0)
    sc = CharScorer(16, 24).eval()
    ex = ExportScorer(sc).eval()
    noisy, cands = "ghr", ["ghr", "ghar", "gher", "kar"]
    ref = sc.score(noisy, cands)
    assert ref.shape == (4,)
    from src.models.char_scorer import MAXLEN
    pad = lambda t: torch.nn.functional.pad(t, (0, MAXLEN - t.shape[1]))  # noqa: E731
    x, l = encode_batch([noisy], torch.device("cpu"))
    cx, cl = encode_batch(cands, torch.device("cpu"))
    with torch.no_grad():
        got = ex(pad(x), pad(cx), l, cl)
    assert torch.allclose(ref, got, atol=1e-5)


def test_onnx_export_compat(tmp_path):
    """The LM exports to ONNX and matches PyTorch outputs."""
    import numpy as np
    import onnxruntime as ort
    m = GRULM(50, 16, 32, 1, 0.0).eval()
    x = torch.randint(0, 50, (3, 4))
    torch.onnx.export(m, (x,), str(tmp_path / "m.onnx"), input_names=["context"], output_names=["logits"],
                      dynamic_axes={"context": {0: "b"}, "logits": {0: "b"}}, opset_version=17, dynamo=False)
    got = ort.InferenceSession(str(tmp_path / "m.onnx")).run(None, {"context": x.numpy()})[0]
    assert np.abs(got - m(x).detach().numpy()).max() < 1e-4
