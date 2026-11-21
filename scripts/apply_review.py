"""Apply human decisions from data/vocab/variants_review.tsv to data/vocab/variants.tsv.

Rows with decision `approve` get reviewed=1; `reject` rows are removed. Undecided rows stay reviewed=0
(and are ignored by the engine).
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.vocab import write_tsv  # noqa: E402
from src.seed import load_config, resolve  # noqa: E402


def main() -> None:
    vdir = resolve(load_config()["paths"]["vocab_dir"])
    decisions = {}
    with open(vdir / "variants_review.tsv", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            d = r["decision(approve/reject)"].strip().lower()
            if d in ("approve", "reject"):
                decisions[(r["variant"], r["canonical"])] = d
    out, ok, rej = [], 0, 0
    with open(vdir / "variants.tsv", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            d = decisions.get((r["variant"], r["canonical"]))
            if d == "reject":
                rej += 1
                continue
            if d == "approve":
                r["reviewed"] = "1"
                ok += 1
            out.append((r["variant"], r["canonical"], r["count"], r["reviewed"]))
    write_tsv(vdir / "variants.tsv", ["variant", "canonical", "count", "reviewed"], out)
    print(f"approved={ok} rejected={rej} total_rows={len(out)}")


if __name__ == "__main__":
    main()
