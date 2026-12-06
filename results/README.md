# results/

Outputs of `src/robustness.py` (checks that need the raw CSV files) and of the validation of the automatic labels.
All of them were computed on the four-community table from HW#2 (see `data/README.md`).

## robustness/ (`python src/robustness.py run ...`)

| File | What it holds |
| --- | --- |
| `robustness_summary.json` | thread / author bootstrap intervals for findings A, E, F, H; number of automation candidates |
| `event_random_date_baseline.csv` | mean size of event reactions vs random dates, permutation p-value per community |
| `event_effects_observed.csv` | observed log2 change in daily comments (3 days after vs 14 before), 13 events x 4 communities |
| `event_cells_pvalues_bh.csv` | p-value and Benjamini-Hochberg q-value for each of the 52 event-by-community cells |
| `headlines_without_bots.csv` | headline numbers with and without the 8 automation candidates |
| `aiwars_growth_decomposition.csv`, `aiwars_share_by_month.csv` | monthly counts, authors and new authors of r/aiwars; its share of all comments |

## validation/ (`python src/robustness.py sample` then `score`)

Samples: 200 comments for VADER (drawn evenly by predicted class), and 100 flagged + 100 unflagged comments per keyword lexicon.
`label_*_for_annotator.csv` hold the labels, `label_*_key_DO_NOT_OPEN.csv` hold the automatic predictions that are scored against them.

**The labels in this repository are machine labels** (written by a language model, Claude), not human labels. The labeller had seen
the predictions before labelling and there is one annotator, so the scores are a screening check, not a gold standard. The threat and
slop lexicons were not labelled. To replace them with human labels, fill the `label` column in the same files and run
`python src/robustness.py score --out results/validation`.
