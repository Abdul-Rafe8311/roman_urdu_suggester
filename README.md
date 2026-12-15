# Roman Urdu Intelligent Typing Assistant — Phase 1

## What it does
A typing assistant for **Roman Urdu** (Urdu written in the Latin alphabet, as in chat: `mein ghar ja raha hun`).
It runs locally and offers two things over a small HTTP API:

- **Next-word suggestions and prefix completion** (`/suggest`): given what you have typed so far, the 3 most likely
  next words, or completions of the word you are typing (`gh` -> `ghar`, `ghalat`, ...).
- **Conservative spelling correction** (`/correct`): fixes genuine typos (`ghr` -> `ghar`) but leaves alone valid
  spelling variants (`kya`/`kia`), English words in code-mixed text, and unknown words/names. When unsure it
  makes no change: a missed fix is cheaper than a wrong one.

A browser demo page (`/demo`) shows both live as you type.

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

## Install
Requires Python 3.10+ (developed on 3.14, macOS). CPU is enough; CUDA or Apple MPS is used automatically when available
(`device:` in `configs/default.yaml`).
```bash
git clone <this repo> && cd roman_urdu_suggester
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
The trained models are **not** in git (`artifacts/` is ignored). Either unzip the runtime bundle (below), or train them
yourself: put `train_set.txt`, `validation_set.txt`, `test_set.txt` in the repo root and run
`python scripts/train_all.py` (see [One-command workflow](#one-command-workflow)).

### Runtime bundle (`likho_runtime.zip`)
`likho_runtime.zip` (~63 MB) holds only the files the app needs at runtime, the same set staged for the Hugging Face
Space. It has no training data and no checkpoints:
```
artifacts/models/lm.pt  char_scorer.pt  ngram.pkl  engine_config.json
data/vocab/vocab.tsv  english_common.txt  english_known.txt  short_form_next.tsv
data/synthetic/chat_words_v1.txt          (unique chat words; engine_config.json points here)
```
`data/vocab/variants.tsv` is also needed but is already in git. **Unzip it in the repo root** (the folder that
contains `src/` and `configs/`). The paths inside the zip already start at `artifacts/` and `data/`:
```bash
cd roman_urdu_suggester                 # repo root of the fresh clone
unzip -n /path/to/likho_runtime.zip     # -n: never overwrite existing files
ls artifacts/models                     # char_scorer.pt  engine_config.json  lm.pt  ngram.pkl
uvicorn src.api.app:app --port 8000     # then open http://localhost:8000/demo
```
To rebuild the zip from a trained checkout: `python scripts/build_runtime_zip.py` (writes `likho_runtime.zip` in the
repo root; the zip file and `data/synthetic/chat_words_v1.txt` are git-ignored).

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
python scripts/tune_short_forms.py --write  # k = ki/ke/ka readings: next-word counts + weight on validation
python scripts/tune_fixes.py       # stage 7: extra dictionary + chat skeleton spellings on validation (writes artifacts/models_fixes)
python scripts/tune_skeleton.py    # stage 8: chat-skeleton bonus (bhot -> bohot) on validation (writes artifacts/models_skel)
python scripts/tune_valid_forms.py # stage 9: keep correct chat words (mehnga) on validation (writes artifacts/models_forms)
python scripts/evaluate.py         # experiments/final_results.csv
python -m src.eval.ablation        # experiments/ablation.csv
python -m src.eval.error_analysis  # docs/error_analysis.md
python scripts/export.py           # ONNX + INT8 into artifacts/export/
python scripts/benchmark.py        # docs/performance.md (PyTorch vs ONNX per-model latency/size)
python scripts/bench_latency.py    # end-to-end engine latency (--write updates final_results.csv)
python scripts/make_slides.py      # docs/results_for_slides.md
```

## Human review (required, not automated)
- **Spelling variants**: edit `data/vocab/variants_review.tsv` (`decision` = approve/reject, top-3000 words first), then
  `python scripts/apply_review.py`. The engine only trusts `reviewed=1` rows.
- **Real typos**: fill `data/gold/real_typos.tsv` (template: `data/gold/real_typos_template.tsv`, see `docs/data_sources.md`);
  `scripts/evaluate.py` picks it up automatically. Never fabricate rows.

## Run the API
```bash
uvicorn src.api.app:app --port 8000          # add --reload while developing
curl -s localhost:8000/health                # {"ready": true, "error": null}
```
Models are loaded once at startup from `artifacts/models/`. If they are missing, `/health` reports the error and
`/correct` / `/suggest` return **503** with an explanation. Interactive API docs: <http://localhost:8000/docs>.

### Demo page
With the server running, open <http://localhost:8000/demo>: type Roman Urdu in the box and the page shows the
corrected text with changed words highlighted (hover one to see the original), plus 3 next-word suggestions as
buttons — clicking one completes the word you're typing, or adds the next word. It is a single static page
(`src/api/demo.html`) that calls `/correct` and `/suggest`; no build step. `/` redirects to `/demo`.

### Deploy as a Hugging Face Space
`space/` holds the Docker Space files (Dockerfile with CPU-only torch on port 7860, `requirements.txt`, the Space
`README.md`). `scripts/build_space.py` stages only what the app needs: code, the deployed models, the n-gram file
and the vocab files. The chat dictionary ships as a word list (`chat_words_v1.txt`), not the chat sentences. No
training, gold, typo or synthetic sentence files and no checkpoints are included. `--check` confirms the staged
engine answers the same as the local one.
```bash
python scripts/build_space.py --out /tmp/likho_space --check --upload <user>/likho
```
Docker Spaces on free CPU need a Hugging Face PRO account.

### `POST /correct`
Request: `text` (up to 5,000 chars) and optional `user_style` (`{"variant": "preferred spelling"}`, applied to this
request only; nothing is stored).
```bash
curl -s localhost:8000/correct -H 'content-type: application/json' \
  -d '{"text": "mein ghr ja raha hon", "user_style": {}}'
```
```json
{"original": "mein ghr ja raha hon",
 "corrected": "mein ghar ja raha hon",
 "changes": [{"original": "ghr", "suggested": "ghar", "confidence": 0.9887}]}
```
Only changed words appear in `changes`; original capitalisation of unchanged words is kept.

Chat skeleton spellings such as `krna`, `krta`, `bht`, `agr` are kept as typed, and their full spelling (`karna`, `karta`, `bohat`, `agar`) comes back in `suggestions` (`engine_config.json` "short_spelling").
Ambiguous 1-letter chat short forms (`k` = ki / ke / ka) are **never** changed automatically. Instead they come back
in `suggestions`, with the readings ranked by the LM given the previous words (the list is
`engine.short_form_options` in `configs/default.yaml`). The demo page shows them as clickable chips:
```bash
curl -s localhost:8000/correct -H 'content-type: application/json' -d '{"text": "pakistan k log"}'
```
```json
{"original": "pakistan k log", "corrected": "pakistan k log", "changes": [],
 "suggestions": [{"index": 1, "original": "k",
                  "options": [{"word": "ke", "probability": 0.7486}, {"word": "ki", "probability": 0.2513},
                              {"word": "ka", "probability": 0.0002}]}]}
```
`index` is the word's position in `text.split()`. The ranking combines the LM (previous words) with how often each
reading precedes the next one or two words in the training text (`ali k kitaab` → `ki`, `ali k saath` → `ke`,
`ali k ghar hai` → `ka`, `ali k ghar mein` → `ke`; counts: `data/vocab/short_form_next.tsv`, built and tuned by
`python scripts/tune_short_forms.py --write`). It is right about 80% of the time on test sentences, so it is offered,
not applied.

### `POST /suggest`
Send **either** `context` (finished words) + `prefix` (the partly typed word, may be empty), **or** `text` (the raw
typed text: a trailing space means "suggest the next word", otherwise the last word is the prefix). `top_k` is 1–20
(default 3); `user_style` as above. Unknown fields are rejected with 422.
```bash
# context + prefix: words after "mein kal" that start with "aa"
curl -s localhost:8000/suggest -H 'content-type: application/json' \
  -d '{"context": "mein kal", "prefix": "aa", "top_k": 3}'
# {"suggestions": [{"word": "aap", "score": 0.007032}, {"word": "aaya", "score": 0.002368}, {"word": "aaj", "score": 0.00145}]}

# raw text: "main gh" = context "main", prefix "gh"
curl -s localhost:8000/suggest -H 'content-type: application/json' \
  -d '{"text": "main gh", "top_k": 3}'
# {"suggestions": [{"word": "ghar", "score": 0.000213}, {"word": "ghalat", "score": 0.000208}, {"word": "ghalti", "score": 0.000136}]}

# raw text with a trailing space: next word after "main ghar"
curl -s localhost:8000/suggest -H 'content-type: application/json' -d '{"text": "main ghar ", "top_k": 3}'
```
`score` is the model probability of the word (blended LM + N-gram); exact values depend on the trained models.

### Latency
Measured with `python scripts/bench_latency.py` (CPU, 1 torch thread, see `experiments/final_results.csv`):
`/correct` on a ~9-word sentence with ~2 typos ≈ 10 ms median; `/suggest` ≈ 1.5 ms median. Clean text is much
faster (≈ 0.05 ms) because known words skip the models entirely — which is why an earlier benchmark that used only
clean sentences reported a misleading 0.02 ms.

## Tests
```bash
python -m pytest -q      # tests/test_pipeline_real.py is skipped until models are trained
```

## Docs
`docs/data_report.md`, `data_sources.md`, `model_card.md`, `error_analysis.md`, `performance.md`, `handoff.md`, `results_for_slides.md`.

Live demo: https://romanurdusuggester-frontend.vercel.app/
