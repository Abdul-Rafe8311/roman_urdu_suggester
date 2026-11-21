"""M2: fit the N-gram model, build the edit-distance corrector, evaluate both, write baseline_results.csv."""
from __future__ import annotations

import pickle
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.vocab import read_vocab  # noqa: E402
from src.eval import metrics as M  # noqa: E402
from src.eval import run_eval as R  # noqa: E402
from src.models.edit_corrector import EditCorrector  # noqa: E402
from src.models.ngram import NGramModel  # noqa: E402
from src.seed import load_config, resolve, set_seed  # noqa: E402
from src.utils.text import Vocab  # noqa: E402


def main() -> None:
    cfg = load_config()
    set_seed(cfg["seed"])
    P, E = cfg["paths"], cfg["eval"]
    interim, proc, vdir = resolve(P["interim_dir"]), resolve(P["processed_dir"]), resolve(P["vocab_dir"])
    models = resolve(P["models_dir"])
    vocab = Vocab.from_tsv(vdir / "vocab.tsv")
    vset = set(vocab.itos[3:])
    rows: list[dict] = []

    # ---------- N-gram ----------
    t0 = time.time()
    n_max = cfg["ngram"]["max_train_sentences"]
    train = R.read_lines(interim / "train.txt")
    if n_max and n_max < len(train):
        train = random.Random(cfg["seed"]).sample(train, n_max)
    ng = NGramModel(vocab, cfg["ngram"]["backoff"]).fit(train)
    train_s = time.time() - t0
    ng.save(models / "ngram.pkl")
    size = M.dir_size_mb(models / "ngram.pkl")

    def predict(ctx, k, prefix):
        return [w for w, _ in ng.predict(ctx, k, prefix)]

    subsets = {"test": "test.txt", "test_lowoverlap": "test_lowoverlap.txt", "val": "val.txt"}
    for name, fn in subsets.items():
        sents = M.sample(R.read_lines(interim / fn), E["test_sentences"], cfg["seed"])
        ex = R.nextword_examples(sents, vset)
        acc = R.eval_nextword(predict, ex, tuple(E["top_k"]))
        pre = R.eval_prefix(predict, ex, tuple(E["prefix_lengths"]))
        import math
        lp = [math.log(ng.prob(c, t)) for c, t in ex]
        ppl = M.perplexity(lp)
        for k, v in {**acc, **pre, "perplexity": ppl}.items():
            rows.append({"model": "ngram", "task": "next_word", "metric": k, "value": round(v, 4), "subset": name,
                         "notes": f"{len(ex)} examples; targets restricted to in-vocab; OOV target rate "
                                  f"{R.oov_rate(sents, vset):.3f}; ppl is interpolated (tri/bi/uni)"})
        if name == "test":
            ng_acc = acc
    lat = M.latency_ms(lambda: ng.predict(["mein", "kal"], 3, ""))
    rows += [{"model": "ngram", "task": "performance", "metric": "median_latency_ms", "value": round(lat["median_ms"], 3)},
             {"model": "ngram", "task": "performance", "metric": "p95_latency_ms", "value": round(lat["p95_ms"], 3)},
             {"model": "ngram", "task": "performance", "metric": "model_size_mb", "value": round(size, 2)}]
    M.log_experiment(resolve(P["experiments_dir"]) / "log.csv", "baseline-ngram", "ngram", cfg["ngram"],
                     cfg["data"]["dataset_version"], {"top3_test": ng_acc["top3"]}, train_s, "stupid backoff ranking")

    # ---------- Edit-distance ----------
    t0 = time.time()
    v_list = read_vocab(vdir / "vocab.tsv")
    english = set(R.read_lines(vdir / "english_common.txt"))
    ed = EditCorrector(v_list, cfg["engine"]["max_edit_distance"], protected=english)
    build_s = time.time() - t0
    with open(models / "symspell.pkl", "wb") as f:
        pickle.dump({"vocab": v_list, "max_ed": ed.sym.max_ed}, f)  # index is rebuilt on load (fast); stores vocab only
    correct = lambda w, prev: ed.correct_word(w)  # noqa: E731
    variant = R.read_variant_rows(proc / "variant_test.tsv")
    held = R.read_lines(vdir / "english_heldout.txt")
    rng = random.Random(cfg["seed"])
    for split in ("val", "test"):
        trows = R.read_typo_rows(proc / f"typo_{split}.tsv")
        res = R.eval_correction(correct, trows, variant, held)
        res.update(R.by_error_type(correct, trows))
        for k, v in res.items():
            rows.append({"model": "edit_distance", "task": "correction", "metric": k, "value": round(v, 4),
                         "subset": f"synthetic_{split}", "notes": "typo_%s.tsv; variants & English held-out words" % split})
    rows.append({"model": "edit_distance", "task": "correction", "metric": "real_typo_accuracy", "value": "",
                 "subset": "real", "notes": "NOT MEASURED: no human-labelled gold set yet (data/gold/)"})
    sample_words = [r[0] for r in R.read_typo_rows(proc / "typo_test.tsv")[:500]]
    it = iter(sample_words * 100)
    lat = M.latency_ms(lambda: ed.correct_word(next(it)), n=500)
    rows += [{"model": "edit_distance", "task": "performance", "metric": "median_latency_ms", "value": round(lat["median_ms"], 3)},
             {"model": "edit_distance", "task": "performance", "metric": "p95_latency_ms", "value": round(lat["p95_ms"], 3)},
             {"model": "edit_distance", "task": "performance", "metric": "model_size_mb",
              "value": round(M.dir_size_mb(models / "symspell.pkl"), 2), "notes": "vocab only; deletion index rebuilt at load"}]
    M.log_experiment(resolve(P["experiments_dir"]) / "log.csv", "baseline-edit", "edit_distance",
                     {"max_ed": ed.sym.max_ed}, cfg["data"]["dataset_version"], {"acc_test": res["accuracy"]}, build_s)
    M.write_results(resolve(P["experiments_dir"]) / "baseline_results.csv", rows)
    for r in rows:
        print(r["model"], r["subset"] if "subset" in r else "", r["metric"], r["value"])


if __name__ == "__main__":
    main()
