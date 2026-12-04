---
title: Likho
emoji: ✍️
colorFrom: green
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
short_description: Roman Urdu typo correction and next-word suggestion
---

# Likho: type Roman Urdu faster and correctly

Likho fixes typos in Roman Urdu as you type, suggests the next word, and offers the readings of ambiguous short
forms (k: ka, ki or ke) without changing them for you. It is a small GRU language model plus a character-level
spelling scorer and an n-gram model, served by FastAPI on CPU.

- **Demo:** the Space opens at `/demo`.
- **API:** `POST /correct`, `POST /suggest`, with interactive docs at `/docs`.
- **Source:** <https://github.com/Abdul-Rafe8311/roman_urdu_suggester>

```bash
curl -s -X POST https://abdulrafe8311-likho.hf.space/correct \
  -H 'content-type: application/json' -d '{"text": "mjhe ap se baat krni hai"}'
curl -s -X POST https://abdulrafe8311-likho.hf.space/suggest \
  -H 'content-type: application/json' -d '{"text": "mujhe ye kaam ", "top_k": 3}'
```

## Results

From a single run on the held-out test set (`docs/final_report.md` in the source repo).

| Metric | Result | Target | Met |
|---|---|---|---|
| Typo accuracy: synthetic test typos (16,288) | **80.11%** | ≥ 80% | yes |
| ↳ non-word typos / real-word typos | 87.06% / 35.02% | – | |
| Typo accuracy: generated set (2,067 rows) | **67.25%** | – | |
| Typo accuracy: corpus misspellings (54 rows) | **51.85%** (0% false corrections) | ≥ 300 rows needed for a reliable number | |
| False-correction rate (unchanged words) | **1.62%** | < 3% | yes |
| False-correction rate (valid spelling variants) | 2.30% | < 3% | yes |
| Common English words kept / all English words kept | 98.5% / 83.47% | > 97% / ≥ 82% | yes |
| Unknown words changed | 46.05% | ≤ 54% | yes |
| Short-word typo accuracy | 63.95% | ≥ 52% | yes |
| Next-word top-1 / top-3 / top-5 | 18.78% / **30.80%** / 37.23% | top-3 > n-gram (28.81%) | yes |
| Keystroke savings (300 test sentences, 3 suggestions) | **33.27%** | – | |
| Model size: LM + char scorer | **17.94 MB** fp32 (LM INT8 9.03 MB) | INT8 LM < 25 MB | yes |
| ↳ n-gram model used for the suggestion blend | 203.6 MB | – | |
| Latency: correcting a sentence with typos (1.7 typos, 9.5 words) | **3.89 ms** median, 10.36 ms p95 | < 50 ms | yes |
| Latency: next-word suggestion | **0.61 ms** median, 0.81 ms p95 | – | |

Latency was measured on a laptop CPU with one torch thread. The shared CPU of a free Space is slower, and the
network round trip adds more.

## Limitations

- **Real-word typos are hard.** A typo that is itself a valid word is fixed only 35% of the time, against 87% for
  typos that are not words.
- **Real chat is harder than synthetic typos.** Accuracy is 67% on generated chat-style typos and 52% on real
  corpus misspellings. The real-typo set has only 54 rows, so that last number is not reliable.
- **Unknown words still get changed.** 46% of words outside the vocabulary (names, rare slang) are changed.
- **Spelling is not standard.** Roman Urdu has many valid spellings (hai / hy, bohot / bahut). The engine keeps
  common variants, but it can still move a valid spelling to the more frequent one.
- **Training data.** The models learned from a formal Roman Urdu corpus plus a few thousand Claude-written chat
  sentences, not from real user messages.
- **Short forms are never auto-applied.** k, ky and similar are shown as choices because context alone often can't
  decide between ka, ki and ke.
- **The larger language model is not deployed.** It scored better on validation but was never retuned or tested.
