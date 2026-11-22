# Data Sources

## Provided dataset
`train_set.txt`, `validation_set.txt`, `test_set.txt` in the repo root: pre-cleaned, lowercase, ASCII Roman Urdu, one sentence
per line, no source identifiers. Their provenance is **not documented in the repository**; record it here when known:

- Original corpus / collection method: _unknown — to be filled in by the dataset owner_
- License: _unknown_

Observed properties (see `docs/data_report.md`): formal/transliterated-looking text with few chat spellings; no English words;
heavy exact duplication in train; clusters of near-copies of the same source sentence.

## Derived data (all generated, never committed)
| file | produced by | notes |
|---|---|---|
| `data/interim/{train,val,test}.txt` | `prepare_data.py` | deduplicated; val/test lines removed from train |
| `data/interim/{val,test}_lowoverlap.txt` | `prepare_data.py` | sentences with < 0.5 trigram overlap with any train sentence |
| `data/vocab/vocab.tsv` | `build_vocab.py` | train only, count >= 3, <= 30,000 words |
| `data/vocab/variants.tsv` | `build_vocab.py` | **unreviewed draft** (`reviewed=0`) |
| `data/vocab/english_common.txt` | `build_vocab.py` | 5,000 words from the `wordfreq` package (English); `english_heldout.txt` = next 3,000, for evaluation only |
| `data/processed/typo_{train,val,test}.tsv` | `generate_typos.py` | synthetic; each file made only from the matching split, different seeds |
| `data/processed/variant_{val,test}.tsv` | `generate_typos.py` | built from the DRAFT variant map plus a short seed list; expected action `keep` |

## Real typo gold set (human input required)
No human-labelled real typos exist. Create `data/gold/real_typos.tsv` (tab-separated, header row required):

```
noisy	intended	context	source	annotator
ghr	ghar	mein	whatsapp chat (consented)	annotator_1
```
- `noisy`: what the person actually typed; `intended`: what they meant; `context`: up to 4 preceding words.
- Collect from real messages with the author's consent; remove personal information; do **not** write typos yourself —
  that would measure synthetic, not real, behaviour. Target >= 300 rows.
- `python scripts/evaluate.py` evaluates it automatically and reports `real_*` metrics.

## Generated typo set (evaluation only)
`data/gold/roman_urdu_new.csv` and `data/gold/roman_urdu_sentence_pairs_all.csv` are generated `wrong,correct` sentence
pairs. `python scripts/eval_generated.py` aligns them word by word, writes deduplicated rows to
`data/gold/generated_typos.tsv` (`source` = `generated set`) and reports accuracy by typo type plus the top failures.
These rows are **not** real typos: they are kept apart from `real_typos.tsv` and must never be used for training.

## Variant review (human input required)
Open `data/vocab/variants_review.tsv` (sorted by priority; top-3000-word pairs first). Fill the `decision(approve/reject)` column.
Approve only pairs that are the *same word* spelled differently (`acha`/`achha`); reject grammatical forms and different words
(`gaya`/`gaye`, `bara`/`bura`). Then run `python scripts/apply_review.py`.
