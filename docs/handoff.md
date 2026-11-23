# Handoff Guide

Everything below is run from the repo root. Each step names its inputs, outputs and the check that it worked.

## 1. Environment
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q          # expect all pass; tests/test_pipeline_real.py is skipped until step 7
```
Developed on Python 3.14 / torch 2.13 / Apple-silicon MPS. CPU-only works (slower training). Some GPU/MPS GRU kernels are
nondeterministic; seeds are fixed (`seed: 42`) but bit-exact reruns are not guaranteed on GPU.

## 2. Prepare the dataset
Put `train_set.txt`, `validation_set.txt`, `test_set.txt` in the repo root (or change `paths.raw_*` in `configs/default.yaml`).
```bash
python scripts/prepare_data.py       # -> data/interim/*.txt, docs/data_report.md
```
Check: `docs/data_report.md` lists raw lines, duplicates, leakage numbers. Raw files are never modified.

## 3. Build the vocabulary
```bash
python scripts/build_vocab.py        # -> data/vocab/{vocab.tsv,variants.tsv,variants_review.tsv,english_*.txt}
```
Needs network once for `wordfreq` (English list). **Human step:** review `variants_review.tsv`, then `python scripts/apply_review.py`.

## 4. Train the baselines
```bash
python scripts/generate_typos.py     # typo + variant sets (needed for baseline correction metrics)
python scripts/train_baselines.py    # -> experiments/baseline_results.csv, artifacts/models/ngram.pkl
```

## 5. Synthetic typos
Already produced by `generate_typos.py` (probabilities in `typos.error_probs`; train/val/test seeds in `typos.seeds`).
Check: `data/processed/typo_{train,val,test}.tsv`; every file is built only from its own split.

## 6. Train neural models (resumable)
```bash
python scripts/train_lm.py           # GRU LM; rerun the same command to resume; --fresh restarts; --eval-only re-evaluates
python scripts/train_char.py         # char scorer; same resume behaviour
```
Checkpoints: `artifacts/checkpoints/{lm,char}_{last,best}.pt`; deployable copies in `artifacts/models/`. Training logs go to stdout;
the scripts are long-running — start them with `nohup python3 -u ... > logs/x.log &`. The LM uses the whole training split by
default (~50M windows, ~1 h/epoch on Apple-silicon MPS, ~1 GB of device memory, early stopping on validation loss); to compare two
LM checkpoints on identical test examples run `scripts/compare_lm.py --before A.pt --after B.pt`. Limited machine? set `lm.max_train_samples`
(e.g. 8000000),
`char_scorer.max_train_pairs`, `epochs` in the config.

## 7. Train / tune the final correction engine
The engine has no gradient training of its own; its reranking weights and confidence thresholds are tuned on **validation** data:
```bash
python scripts/tune_engine.py        # -> artifacts/models/engine_config.json, experiments/threshold_curve.csv
```

## 8. Evaluate everything
```bash
python scripts/evaluate.py           # experiments/final_results.csv
python -m src.eval.ablation          # experiments/ablation.csv
python -m src.eval.error_analysis    # docs/error_analysis.md
python scripts/make_slides.py        # docs/results_for_slides.md (reads the CSVs)
```
`experiments/log.csv` accumulates one row per training/tuning/evaluation run.

## 9. Export and benchmark
```bash
python scripts/export.py             # artifacts/export/*.onnx + export_report.json (parity on 200 inputs)
python scripts/benchmark.py          # docs/performance.md
```

## 10. Run the API
```bash
uvicorn src.api.app:app --port 8000
```
See README for example requests. Start-up loads `artifacts/models/*`; it never trains.

## Whole pipeline in one command
```bash
python scripts/train_all.py          # --from STEP to resume, --only STEP for one step
```

## Open items for a human
1. Review the variant map (`variants_review.tsv`) — until then the engine trusts **no** variants (it still keeps all frequent vocabulary words).
2. Collect >= 300 real typos (`docs/data_sources.md`) — until then real-world correction accuracy is unknown.
3. Document the dataset's provenance/license in `docs/data_sources.md`.
4. Re-measure latency on target mobile hardware in Phase 2.
