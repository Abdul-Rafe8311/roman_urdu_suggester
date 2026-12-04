# Final report: Roman Urdu correction and next-word suggestion

**Submitted models:** the deployed set in `artifacts/models/`:
- the small GRU LM, fine-tuned on Claude-written chat sentences;
- the char scorer;
- the n-gram model;
- the validation-tuned `engine_config.json`, at stage 9.

These are the last models checked on the test set. That check was a single run, on 28 Nov 2026 (commit `79e4a68`, `experiments/valid_forms_comparison.csv`, column `after`). The models have not changed since.

**Not submitted (future work):** `artifacts/models_r3/`, which holds the fine-tuned big LM. It is better on validation (table 3), but its engine was never retuned and it was never run on the test set. Training was stopped before that.

## 1. Models and training

| | Small LM (**deployed**) | Big LM (`models_r3`, not deployed) | Char scorer (**deployed**) |
|---|---|---|---|
| Architecture | Embedding 128, GRU 256 × 1 layer, output layer shares the embedding weights | Embedding 192, GRU 512 × 2 layers, output layer shares the embedding weights | Char embedding 64, two-directional GRU 128 per direction, scoring layer |
| Parameters | **4,199,731** | **8,549,427** | **282,113** |
| Training data | Train split: 3,425,033 sentences / 50,436,064 words (~50.4M 4-word windows). Then fine-tuned on train plus 4,735 chat sentences (30,578 words) ×20. | Train split plus 4,735 chat sentences ×20 (50.9M windows). Then fine-tuned on train plus 19,191 chat sentences (103,464 words) ×20 (52.2M windows). | 1,000,000 synthetic typo pairs (delete and drop-vowel pairs ×2) plus 26,293 chat typo pairs, about 1.63M training examples |
| Epochs | 7 (stopped in epoch 8; best = epoch 7), then 2 fine-tune epochs | 10.5 (stopped in epoch 11; best = epoch 9), then 1.25 fine-tune epochs | 4 |
| Training time | 6.7 h (24,280 s) plus 2.3 h fine-tune (8,248 s) | About 21.6 h wall clock to the end of epoch 9, of which about 5 h the Mac was asleep and training was paused. Fine-tune about 7.2 h wall clock, of which about 2.8 h was compute. | 66 min (3,958 s) |
| Best validation loss | 5.6444; after fine-tune 5.6304 (chat validation 5.674) | 5.5306; after fine-tune 5.5306 (chat validation 5.2993) | 0.2866 |
| File size | 16.80 MB fp32; INT8 ONNX 9.03 MB | 34.20 MB fp32; INT8 ONNX 22.39 MB | 1.13 MB |

- **Training hardware:** Apple-silicon Mac (MPS), with the batch size and learning-rate schedule in `configs/default.yaml`.
- **Training logs:** `experiments/lm_training_curve.csv`, `experiments/lm_finetune_curve.csv`, `experiments/log.csv`, and `logs/lm_big*.log` (local only).
- **Char scorer retrain on all 86,503 chat pairs:** tried, then **rejected** because it was worse on validation (0.855 vs 0.877 top-1 on formal typos). Results in `experiments/char_results_val_r3_rejected.csv`.

## 2. Test results: deployed engine (single test check)

| Metric | Result | Target | Met |
|---|---|---|---|
| Typo accuracy: synthetic test typos (16,288) | **80.11%** | ≥ 80% | yes |
| ↳ non-word typos / real-word typos | 87.06% / 35.02% | – | |
| Typo accuracy: generated set (`generated_typos.tsv`, 2,067 rows) | **67.25%** | – | |
| Typo accuracy: corpus misspellings (`real_typos.tsv`, 54 rows) | **51.85%** (0% false corrections) | ≥ 300 rows needed for a reliable number | |
| False-correction rate (unchanged words) | **1.62%** | < 3% (config ≤ 2%) | yes |
| False-correction rate (valid spelling variants) | 2.30% | < 3% | yes |
| Common English words kept / all English words kept | 98.5% / 83.47% | > 97% / ≥ 82% | yes |
| Unknown words changed | 46.05% | ≤ 54% | yes |
| Short-word typo accuracy | 63.95% | ≥ 52% | yes |
| Next-word top-1 | **18.78%** | – | |
| Next-word top-3 | **30.80%** | > n-gram top-3 (28.81%) | yes |
| Next-word top-5 | 37.23% | – | |
| Keystroke savings (300 test sentences, 3 suggestions) | **33.27%** | – | |
| Model size: LM + char scorer | **17.94 MB** fp32 (LM INT8 9.03 MB) | INT8 LM < 25 MB | yes |
| ↳ n-gram model used for the suggestion blend | 203.6 MB (`ngram.pkl`) | – | |
| Latency: correcting a sentence with typos (1.7 typos, 9.5 words) | **3.89 ms** median, 10.36 ms p95 | < 50 ms | yes |
| Latency: correcting one typo word / a clean sentence | 1.70 ms / 0.03 ms median | – | |
| Latency: next-word suggestion | **0.61 ms** median, 0.81 ms p95 | – | |

- **Where the latency numbers come from:** measured on 4 Dec 2026 with `python scripts/bench_latency.py --n 200 --threads 1`, on CPU with 1 torch thread, using the deployed models. The earlier run of 28 Nov measured 9.88 ms for a sentence with typos and 1.49 ms for a suggestion, on a busier machine.
- **Where the accuracy numbers come from:** `experiments/valid_forms_comparison.csv`.

## 3. Big LM vs small LM (validation only, not test)

These numbers come from `experiments/lm_comparison_big_val.csv`, which compares the base big LM, before fine-tuning, with the deployed small LM. Both run in the same engine, with the deployed settings, on validation sentences.

| Metric | Small LM (deployed) | Big LM | Δ |
|---|---|---|---|
| LM top-1 / top-3 | 16.45% / 27.79% | 17.54% / 29.55% | +1.09 / +1.76 pts |
| Perplexity | 234.0 | 207.9 | −26.2 |
| Engine top-1 / top-3 (LM + n-gram) | 18.75% / 30.96% | 19.16% / 31.33% | +0.41 / +0.37 pts |
| Engine keystroke savings | 34.50% | 35.03% | +0.53 pts |
| INT8 size | 9.03 MB | 22.39 MB (< 25 MB) | |

The fine-tuned big LM in `artifacts/models_r3/lm.pt` also lowers chat-validation loss from 5.7101 to 5.2993. It does this without hurting formal validation loss.

## 4. Future work

To evaluate `models_r3`, follow the commands in `NEXT_STEPS.md`:
1. Retune the engine on validation (a few hours).
2. Run the latency check.
3. Run the single test comparison, `scripts/compare_synthetic.py --before artifacts/models --after artifacts/models_r3`.
4. Deploy the new models only if every target in section 2 still holds.

Two other open items:
- **Real typos:** collect at least 300 for a reliable real-typo score.
- **Char scorer retrain:** try again with fewer of the chat typo pairs that drop several vowels.
