# Next steps (stopped Sun 29 Nov 2026, 23:30)

> **Update 4 Dec 2026:** the deployed models are final for submission (see `docs/final_report.md`). A second retune
> attempt on 4 Dec was stopped in stage 5 of tune_engine; nothing was written. `models_r3` is future work: the steps
> below still apply unchanged. Note: `python3` on PATH is now Homebrew 3.15 without the project packages; use
> `/Library/Frameworks/Python.framework/Versions/3.14/bin/python3`.

## Where we stopped

The **deployed models are unchanged** (`artifacts/models/`: small LM + char scorer, config reads `chat_train_v1.txt`).
A candidate engine is half-built in `artifacts/models_r3/`. **It has not been tuned or tested yet.**

| Step | Status |
|---|---|
| Round-2 synthetic data (20,210 sentences) | done, committed |
| Big LM (192 emb / 512 hidden / 2 layers, 8,549,427 params) | stopped in epoch 11; best = epoch 9, val 5.5306 (small LM 5.644) |
| Big LM vs small LM on **validation** | big wins on every metric; INT8 22.4 MB (< 25 MB) — `experiments/lm_comparison_big_val.csv` |
| Fine-tune big LM on train + all synthetic | stopped in epoch 2; best checkpoint: val 5.5306, chat_val 5.2993 (from 5.7101) |
| Char scorer retrain (all chat pairs) | done, **rejected** (worse on val: 0.855 vs 0.877; chat_val 0.714 vs 0.722) |
| Engine retune on validation for `models_r3` | **stopped in stage 4 of tune_engine; nothing written — rerun from the start** |
| One before/after test comparison | not run |
| Latency check (< 50 ms target) | not run |

## Local files (gitignored, keep them)

- `artifacts/models_r3/lm.pt` = fine-tuned big LM (copy of `artifacts/checkpoints/lm_big_ft/lm_ft_best.pt`)
- `artifacts/models_r3/engine_config.json` = copy of the deployed config with `dictionary.chat_file` removed (so the
  new engine reads the full `chat_train.txt`); `char_scorer.pt`, `ngram.pkl`, `symspell.pkl` are symlinks to
  `artifacts/models/` (the deployed char scorer is kept)
- `artifacts/checkpoints/lm_big/` (big LM, `lm_best.pt` = epoch 9), `artifacts/checkpoints/lm_big_ft/` (fine-tune),
  `artifacts/checkpoints/char_r3/` (rejected char scorer)
- logs: `logs/lm_big.log`, `logs/lm_big_ft.log`, `logs/train_char_r3.log`, `logs/retune_r3.log`

## What to run on Wednesday

Keep the Mac awake and on the charger (`caffeinate -i` in another terminal). Run one job at a time.

**1. Retune `models_r3` on validation only.** It takes a few hours. Each stage writes `artifacts/models_r3/engine_config.json`.

```sh
D=artifacts/models_r3
export OMP_NUM_THREADS=2
nice -n 19 python3 scripts/tune_engine.py      --models-dir $D                && \
nice -n 19 python3 scripts/tune_fixes.py       --models-dir $D --out-dir $D   && \
nice -n 19 python3 scripts/tune_skeleton.py    --models-dir $D --out-dir $D   && \
nice -n 19 python3 scripts/tune_valid_forms.py --models-dir $D --out-dir $D   && \
nice -n 19 python3 scripts/tune_short_forms.py --models-dir $D --write --counts-file short_form_next_r3.tsv && \
nice -n 19 python3 scripts/tune_suggest.py     --models-dir $D --tag r3
```

These scripts rewrite some tracked CSVs in `experiments/` (threshold_curve, fixes_tuning, skeleton_tuning,
valid_forms_tuning, short_form_tuning). If the new engine is rejected in step 3, restore them with
`git checkout -- experiments/`.

**2. Latency:**

```sh
python3 scripts/bench_latency.py --models-dir artifacts/models_r3
```

The target is under 50 ms median for a sentence with typos; the deployed engine takes 9.88 ms.

**3. The one test comparison:**

```sh
python3 scripts/compare_synthetic.py --before artifacts/models --after artifacts/models_r3
```

It reports typo accuracy, false corrections, next-word top-1/top-3 and keystroke savings, and checks all targets.

**4. Decide:**

- **Keep `models_r3`** only if it is better and every target holds. Back up `artifacts/models/`, copy `lm.pt`,
  `engine_config.json` and `data/vocab/short_form_next_r3.tsv` (the config already names it) into place, and run
  `python3 scripts/evaluate.py`. Then update the README, `docs/model_card.md` (still marked "to be updated after
  the big LM") and `docs/results_for_slides.md`.
- **Otherwise**, leave `artifacts/models/` as it is and record the result.

**5. Finish:** run `python3 -m pytest -q`, then commit and push.

## Open ideas

- The char scorer got worse with 3.3 times more chat pairs. They include about 9,000 typos with several vowels
  dropped, which is the known failure noted in `configs/default.yaml` (`multi_vowel_drop_pairs`). To try: drop or
  downsample the `drop_vowels` chat pairs, then retrain.
- The 30,000-sentence goal was cut to about 16,000 new sentences by your choice (repetition pass instead).
