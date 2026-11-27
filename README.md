# Roman Urdu Intelligent Typing Assistant — Phase 1

Next-word suggestions, prefix completion and **conservative** spelling correction for Roman Urdu
(Urdu written in the Latin alphabet). The engine distinguishes valid spelling variants (`kya`/`kia`),
English words in code-mixed text, unknown words/names, and genuine typos, and prefers leaving a word alone
over making a wrong correction.

**Phase 1 scope**: models, engine, evaluation, ONNX export, and a local HTTP API with a minimal browser demo page. No Android keyboard or full web app (Phase 2).

## Features
- N-gram and edit-distance **baselines** (trained and evaluated first).
- GRU next-word language model + trie prefix completion + optional N-gram blend.
- Character-level BiGRU candidate scorer trained on synthetic typos (incl. "do not change" examples).
- Correction engine: variant / English / known-word protection, candidate reranking (char score + frequency + LM context),
  validation-tuned confidence threshold, optional per-request spelling style (`user_style`).
- Evaluation: next-word, prefix, correction, false-correction, code-mix, keystroke-savings simulation, latency, ablations, error analysis.
- ONNX export with dynamic INT8 quantization and parity checks; FastAPI service.

## Architecture
```
text ─> per word: [short/non-alpha?] -> keep
                  [English list/pattern?] -> keep         (codemix.py)
                  [approved variant (reviewed=1)?] -> keep (variants.tsv)
                  [in vocab and count >= rare_count?] -> keep
                  else: SymSpell candidates (edit dist <= 2)         (edit_corrector.py)
                        score = char logit + w*log freq + w*LM context (+ style)   (char_scorer.py, lm.py, rerank.py)
                        posterior over {original, candidates}; change only if >= tuned threshold   (engine.py)
```
Suggestions: GRU LM (+ N-gram mix) -> trie prefix filter -> style swap (`suggest.py`).

## Repository layout
```
configs/default.yaml     all paths, seeds, hyperparameters
src/data/                inspect, split, vocab (+variant map), typos
src/models/              ngram, edit_corrector, lm, char_scorer
src/engine/              engine, suggest, rerank, style, codemix, tune
src/eval/                metrics, run_eval, final_eval, ablation, error_analysis
src/api/app.py           FastAPI app (+ demo.html served at /demo)
scripts/                 prepare_data, build_vocab, generate_typos, train_*, evaluate, export, benchmark, make_slides, apply_review
data/ artifacts/ experiments/ docs/ tests/ logs/
```
`data/`, `artifacts/`, `logs/` and the raw text files are git-ignored (large / regenerable).

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
CPU is enough; CUDA or Apple MPS is used automatically when available (`device:` in `configs/default.yaml`).

## Dataset
Raw files stay untouched in the repo root (paths in `configs/default.yaml`): `train_set.txt`, `validation_set.txt`, `test_set.txt`
(one lowercase ASCII sentence per line). `scripts/prepare_data.py` validates and cleans them into `data/interim/` and writes
`docs/data_report.md` (see it for duplicate/leakage statistics).

## One-command workflow
```bash
python scripts/train_all.py            # everything, in order; stops on the first failure
python scripts/train_all.py --from lm  # resume from a step (neural steps also resume from checkpoints)
```
Individual steps:
```bash
python scripts/prepare_data.py     # M1 data validation + report
python scripts/build_vocab.py      # vocab.tsv, draft variants.tsv, review file, English lists
python scripts/generate_typos.py   # typo_train/val/test.tsv, variant_val/test.tsv
python scripts/train_baselines.py  # N-gram + edit-distance, experiments/baseline_results.csv
python scripts/train_lm.py         # GRU LM (resumable; --fresh to restart)
python scripts/train_char.py       # char scorer (resumable)
python scripts/tune_engine.py      # weights + thresholds on VALIDATION data only
python scripts/evaluate.py         # experiments/final_results.csv
python -m src.eval.ablation        # experiments/ablation.csv
python -m src.eval.error_analysis  # docs/error_analysis.md
python scripts/export.py           # ONNX + INT8 into artifacts/export/
python scripts/benchmark.py        # docs/performance.md
python scripts/make_slides.py      # docs/results_for_slides.md
```

## Human review (required, not automated)
- **Spelling variants**: edit `data/vocab/variants_review.tsv` (`decision` = approve/reject, top-3000 words first), then
  `python scripts/apply_review.py`. The engine only trusts `reviewed=1` rows.
- **Real typos**: fill `data/gold/real_typos.tsv` (template: `data/gold/real_typos_template.tsv`, see `docs/data_sources.md`);
  `scripts/evaluate.py` picks it up automatically. Never fabricate rows.

## API
```bash
uvicorn src.api.app:app --port 8000
curl -s localhost:8000/suggest -H 'content-type: application/json' -d '{"context":"mein kal","prefix":"aa","top_k":3}'
# or send the raw typed text: a trailing space means "suggest the next word", otherwise the last word is the prefix
curl -s localhost:8000/suggest -H 'content-type: application/json' -d '{"text":"main gh","top_k":3,"user_style":{}}'
curl -s localhost:8000/correct -H 'content-type: application/json' -d '{"text":"mein ghr ja raha hon","user_style":{}}'
curl -s localhost:8000/health
```
Artifacts are loaded at startup from `artifacts/models/`; if missing, endpoints return 503 with an explanation.

### Demo page
With the server running, open <http://localhost:8000/demo>: type Roman Urdu in the box and the page shows the
corrected text with changed words highlighted (hover one to see the original), plus 3 next-word suggestions as
buttons — clicking one completes the word you're typing, or adds the next word. It is a single static page
(`src/api/demo.html`) that calls `/correct` and `/suggest`; no build step.

## Tests
```bash
python -m pytest -q      # tests/test_pipeline_real.py is skipped until models are trained
```

## Docs
`docs/data_report.md`, `data_sources.md`, `model_card.md`, `error_analysis.md`, `performance.md`, `handoff.md`, `results_for_slides.md`.
