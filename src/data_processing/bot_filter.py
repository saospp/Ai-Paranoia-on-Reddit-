#!/usr/bin/env python3
"""Step 2. Remove bot accounts and automated messages from the combined CSV files.

A record is removed if at least one of these holds:
  * the author name contains "bot" (case-insensitive);
  * the author is one of the known bots without "bot" in the name (AutoModerator, transcribersofreddit);
  * the text contains a typical bot phrase ("I am a bot, and this action was performed automatically",
    "beep boop", "Good bot", "Bad bot", "automated response").
The rule is deliberately broad: it also drops some human comments that talk about bots.

Usage:
    python src/data_processing/bot_filter.py --data data/processed
Output (next to the input files):
    cleaned_combined_reddit_comments.csv, cleaned_combined_reddit_submissions.csv
"""
import argparse
import os

import pandas as pd

KNOWN_BOTS = ["AutoModerator", "transcribersofreddit"]
BOT_PHRASES = [
    "I am a bot, and this action was performed automatically",
    "beep boop",
    "Good bot",
    "Bad bot",
    "automated response",
]


def clean_reddit_data(path, text_column="body"):
    """Read one combined CSV, drop bot records and save cleaned_<name>.csv next to it."""
    print(f"Cleaning {path}...")
    df = pd.read_csv(
        path,
        low_memory=False,       # load columns whole, avoids DtypeWarning
        lineterminator="\n",    # comments with several paragraphs are read correctly
        on_bad_lines="skip",    # skip broken rows instead of stopping
        encoding="utf-8",
        engine="c",
    )
    if "author" in df.columns:
        is_bot_name = df["author"].str.contains("bot", case=False, na=False)
        is_known_bot = df["author"].isin(KNOWN_BOTS)
    else:
        is_bot_name = is_known_bot = False

    if text_column in df.columns:
        is_bot_text = df[text_column].str.contains("|".join(BOT_PHRASES), case=False, na=False)
    else:
        is_bot_text = False

    df_clean = df[~(is_bot_name | is_known_bot | is_bot_text)]
    out_path = os.path.join(os.path.dirname(path), "cleaned_" + os.path.basename(path))
    df_clean.to_csv(out_path, index=False)
    print(f"Done. Removed {len(df) - len(df_clean):,} bot records. Saved to {out_path}\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/processed", help="folder with the combined CSV files from to_csv.py")
    args = ap.parse_args()
    clean_reddit_data(os.path.join(args.data, "combined_reddit_comments.csv"), text_column="body")
    clean_reddit_data(os.path.join(args.data, "combined_reddit_submissions.csv"), text_column="selftext")
