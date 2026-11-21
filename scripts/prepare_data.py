"""M1: validate raw splits, clean them, quantify leakage, write interim files and docs/data_report.md."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import inspect as insp  # noqa: E402
from src.data import split  # noqa: E402
from src.seed import load_config, resolve, set_seed  # noqa: E402


def main() -> None:
    cfg = load_config()
    set_seed(cfg["seed"])
    P, D = cfg["paths"], cfg["data"]
    raw: dict = {}
    train = split.clean_split(resolve(P["raw_train"]), D["min_words"], raw)
    val = split.clean_split(resolve(P["raw_val"]), D["min_words"], raw)
    test = split.clean_split(resolve(P["raw_test"]), D["min_words"], raw)

    overlap = {}
    test_set, val_set = set(test), set(val)
    val, n = split.remove_overlap(val, test_set)
    overlap["validation sentences removed because they also occur in test"] = n
    held = set(val) | test_set
    train, n = split.remove_overlap(train, held)
    overlap["train sentences removed because they occur verbatim in validation/test"] = n

    interim = resolve(P["interim_dir"])
    for name, lines in (("train", train), ("val", val), ("test", test)):
        split.write_lines(interim / f"{name}.txt", lines)

    leak = {}
    for name, lines in (("val", val), ("test", test)):
        cov = split.trigram_coverage(lines, train)
        low = [s for s, c in zip(lines, cov) if c < 0.5]
        split.write_lines(interim / f"{name}_lowoverlap.txt", low)
        leak[name] = {"n": len(lines), "ge80": sum(c >= 0.8 for c in cov),
                      "ge50": sum(c >= 0.5 for c in cov), "lt50": len(low)}

    clean = {}
    for name, lines in (("train", train), ("val", val), ("test", test)):
        s = insp.split_stats(lines)
        s.pop("counter")
        clean[name] = s

    limitations = [
        "Text appears machine-transliterated from Urdu (e.g. Wikipedia-style sentences); informal chat spelling "
        "(`kia`, `hy`, `nai`) is present but rare relative to the formal spellings.",
        "No English words occur in the data, so code-mix protection must rely on an external English word list.",
        "The train file contains clusters of near-copies of the same source sentence and no source IDs, so group-aware "
        "splitting is impossible; near-duplicate leakage into val/test is measured above rather than eliminated.",
        "Exact-duplicate sentences were removed from train for frequency statistics and training (counts above).",
        "Val/test are far smaller than train (about 8.6k sentences each after dedup) and contain many short, fragmentary lines.",
        "No human-labelled real typo data exists yet; real-world correction accuracy is unmeasured.",
    ]
    report = insp.render_report(raw, overlap, clean, leak, limitations)
    docs = resolve("docs")
    docs.mkdir(exist_ok=True)
    (docs / "data_report.md").write_text(report, encoding="utf-8")
    (interim / "prep_stats.json").write_text(json.dumps(
        {"raw": raw, "overlap": overlap, "clean": clean, "leak": leak}, indent=2, default=list), encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
