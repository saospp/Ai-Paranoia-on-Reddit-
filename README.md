# AI Paranoia on Reddit

Research on how people talk about AI in seven Reddit communities between 1 September 2024 and 31 May 2025
(**1,717,150 comments and 77,504 submissions**; r/singularity, r/ArtificialInteligence, r/artificial, r/aiwars, r/doomer, r/AiChatGPT, r/claude).
Team 16, National University of Kyiv-Mohyla Academy (NaUKMA): Oleksandra and Nazar Frolov.

> **Full write-up:** [`reports/final_report.pdf`](reports/final_report.pdf)

## Research summary

There is no single "Reddit fear of AI": the communities behave like separate worlds, and the same news reaches them very differently.

| Finding | Evidence (see the report, Section 4) |
| --- | --- |
| **r/aiwars is the arena** of conflict | 9.3% of its comments are downvoted vs 5.2% elsewhere (+4.1 pp, 95% CI 3.9-4.4, thread bootstrap); risk ratio 1.80; also first on thread length and reply depth |
| **Communities have their own language** | a TF-IDF + logistic regression guesses the community with 47.2% accuracy against 20% chance (macro-F1 0.467) |
| **News makes exceptional days, rooms react differently** | 3 of 273 days are exceptional (DeepSeek, Google I/O); against random dates only r/singularity reacts to events more than chance (p = 0.0005); no single event-by-community cell survives Benjamini-Hochberg correction |
| **A few voices write most** | the top 1% of commenters write 39.8% of comments (CI 38.4-41.3); only 22.9% of newcomers comment again the next month |
| **DeepSeek was a spike, not a takeover** | about 76 times its pre-release level at the peak, back to 3 vs 43 mentions per 1,000 (ChatGPT) in April-May |
| **r/aiwars really grew** | its monthly comments rose 5x (Sep 2024 to May 2025); the growth came from many new commenters, not a few heavy users |

Results that rest on keyword lists (H1-H5) are marked exploratory: none reaches F1 0.7 in the validation (labels are machine labels, see `results/README.md`).

### Selected figures

| | |
| --- | --- |
| ![Event reactions](figures/fig02_event_reactions.png) | ![Conflict measures](figures/fig04_conflict_measures.png) |
| ![Inequality](figures/fig05_inequality_of_commenting.png) | ![DeepSeek vs ChatGPT](figures/fig10_deepseek_vs_chatgpt.png) |

All 12 report figures are in [`figures/`](figures/); extra figures from the robustness checks are in `figures/extra/`.

## Repository structure

```
.
├── README.md
├── requirements.txt
├── data/                      # data are NOT in the repo: see data/README.md (Drive links); create data/raw and data/processed locally
│   ├── raw/                   #   monthly RS_*.csv / RC_*.csv files
│   └── processed/             #   combined and cleaned CSV files
├── src/
│   ├── data_processing/
│   │   ├── to_csv.py          # step 1: merge monthly files
│   │   └── bot_filter.py      # step 2: remove bot accounts and automated messages
│   ├── robustness.py          # cluster bootstraps, random-date baseline (+BH), run without bots, r/aiwars growth, label scoring
│   └── make_figures.py        # redraws report figures 2, 10 and 12
├── notebooks/
│   ├── exploratory_data_analysis.ipynb   # HW#3 final analysis: all questions Q1-Q83, hypotheses H1-H17, figures 1, 3-9, 11
│   ├── comments_data_analysis.ipynb      # first look at the comments
│   └── submissions_data_analysis.ipynb   # first look at the submissions
├── figures/                   # the 12 figures of the report (+ extra/)
├── results/                   # robustness tables and validation samples (see results/README.md)
└── reports/
    ├── 01_dataset_collection_and_understanding.pdf   # HW#2
    ├── 02_exploratory_data_analysis.pdf              # HW#3
    └── final_report.pdf                              # final professional report
```

## Environment

Python 3.10 or newer.

```bash
git clone https://github.com/saospp/Ai-Paranoia-on-Reddit-.git
cd Ai-Paranoia-on-Reddit-
python -m venv .venv
.venv\Scripts\activate          # Windows;  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## How to run

1. **Get the data.** Download the cleaned CSV files from the Google Drive link in [`data/README.md`](data/README.md) and put
   `cleaned_combined_reddit_comments.csv` and `cleaned_combined_reddit_submissions.csv` into `data/processed/`.
   (To rebuild them from the monthly dump instead, put `RS_*.csv` and `RC_*.csv` into `data/raw/` and run
   `python src/data_processing/to_csv.py` and then `python src/data_processing/bot_filter.py`.)
2. **Notebooks.** Run `jupyter notebook` from the repository root and open `notebooks/exploratory_data_analysis.ipynb`
   (about 90 seconds to load; it reads the CSV files from `data/processed/` and skips charts whose columns are missing).
3. **Robustness checks** (about 10-30 minutes):
   ```bash
   python src/robustness.py run --comments data/processed/cleaned_combined_reddit_comments.csv \
                                --subs data/processed/cleaned_combined_reddit_submissions.csv --out results/robustness
   python src/robustness.py sample --comments data/processed/cleaned_combined_reddit_comments.csv --out results/validation
   python src/robustness.py score --out results/validation     # after filling the label columns
   python src/robustness.py selftest                           # synthetic data, checks that the code runs
   ```
4. **Figures 2, 10 and 12:** `python src/make_figures.py figures/` (numbers are copied from the notebook output).

## Data

- Source: Reddit dump from Academic Torrents, 7 AI-related communities, 1 Sep 2024 - 31 May 2025 (273 days, UTC).
- Dataset (Homework #2): see [`data/README.md`](data/README.md) for the Google Drive links; how it was built is in
  [`reports/01_dataset_collection_and_understanding.pdf`](reports/01_dataset_collection_and_understanding.pdf).
- The HW#2 cleaned files hold the four largest communities (1,617,751 comments, 65,582 submissions); the notebook adds the three small ones.
  The robustness checks in `results/` therefore cover the four largest communities.
- Bot filtering is broad (any user name containing "bot", typical bot phrases), so it also drops some human comments about bots.

## Notes and limitations

- Seven English-language communities of one platform are not public opinion; location claims rest on activity hours only.
- The 13 event dates were chosen by the team. The validation labels are machine labels (see `results/README.md`).
- No credentials, tokens or API keys are used or stored in this repository.
