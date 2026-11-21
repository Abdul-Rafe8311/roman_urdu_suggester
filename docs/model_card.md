# Model Card — Roman Urdu Typing Assistant (Phase 1)

All measured numbers live in `experiments/*.csv` and are tabulated in `docs/results_for_slides.md` (generated, not typed).
This card describes the models and states limitations; read the tables there for figures.

## Components
| component | architecture | trained on |
|---|---|---|
| N-gram baseline | bigram/trigram counts, stupid-backoff ranking, trie prefix completion | all deduplicated train sentences |
| Edit-distance baseline | SymSpell deletion index (max ED 2), frequency ranking | train vocabulary (count >= 3, <= 30,000 words) |
| Next-word LM | Embedding 128 -> GRU 256 (1 layer, dropout 0.3) -> projection tied to the embedding matrix; 4-word context; Adam, early stopping on validation loss | 8M random windows from train (run 1: 2M windows, 3 epochs, kept in `experiments/lm_results_run1_2M.csv`) |
| Char scorer | char embedding 64 -> shared BiGRU 128/direction over noisy word and candidate -> MLP pair score; listwise loss with hard negatives (edit-distance neighbours + the unchanged form) | 500k synthetic typo pairs (of 1M generated), 15% unchanged words |
| Engine | decision flow + reranker (char score + log frequency + LM context + optional style) -> posterior -> validation-tuned thresholds | weights/thresholds tuned on validation only (`artifacts/models/engine_config.json`) |
| Suggester | GRU LM probabilities mixed with N-gram probabilities (mix weight tuned on validation) + trie prefix filter | — |

Architectural decisions: tied output embeddings keep the LM small enough to export under 25 MB; the identity ("keep") candidate competes in the
reranker's softmax, so uncertainty yields "no change"; known frequent words are never candidates for change; spelling variants are only trusted
once a human sets `reviewed=1`.

## Training data
Provided pre-cleaned Roman Urdu (lowercase ASCII) train/validation/test text. See `docs/data_report.md` for sizes, duplication (43% of train lines were exact
duplicates and were removed) and measured leakage (about 6% of val/test sentences have >= 0.8 trigram coverage in a single train sentence).
Typo data is synthetic (rule-based: deletion, insertion, swap, keyboard-neighbour, doubling, vowel drop, phonetic slips).

## Intended use
Local suggestions and conservative correction for Roman Urdu typing aids, as the backend of a future Phase 2 keyboard or web app via the local API.

## Out of scope
Urdu-script text, transliteration, voice, emoji, other languages, safety-critical or legal text, and any claim about on-device (phone) speed.

## Known weaknesses (measured or observed)
- **Real-world typo accuracy is unmeasured.** No human-labelled data exists; all correction numbers are on synthetic single-error typos.
- **GRU LM does not beat the N-gram on its own** (top-3 and perplexity: see `experiments/baseline_results.csv` vs `lm_results.csv`). Only the GRU+N-gram blend beats the N-gram on top-3.
  Hypotheses, *not verified by experiment*: the N-gram sees all ~50M training words (including near-duplicate clusters) while the GRU saw 8M windows, and the GRU's validation
  loss was still improving at the end of training.
- Correction accuracy is below the 80% target; typos that produce another valid frequent word (about 1 in 5 synthetic typos) are deliberately not touched.
- Unknown (OOV) tokens are changed far more often than is desirable for names (`oov_change_rate` in `final_results.csv`); part of those tokens are real misspellings in the corpus, so this is an upper bound.
- English protection generalises imperfectly to English words outside the 5,000-word list (`english_keep_rate` vs `english_common_keep_rate`).
- Variant protection currently rests on an unreviewed draft map; the engine trusts only `reviewed=1` rows, which is zero until a human reviews.
- The corpus is formal/transliterated-looking text; informal chat spelling and slang are under-represented. Provenance and license are undocumented.

## Ethical considerations
- Auto-correction can silently alter names and dialect spellings; the design favours leaving words unchanged, but names are still at risk (see above).
- Do not standardise users' spelling: variants are valid; style preferences are per-request only and nothing is stored.
- Real typing data collected for the gold set must be consented and de-identified.
- The training corpus may contain personal names and sensitive web text; it is not redistributed in this repository.
