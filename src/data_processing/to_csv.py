#!/usr/bin/env python3
"""Step 1. Merge the monthly Reddit files into two combined CSV files.

Monthly files are expected as RS_*.csv (submissions) and RC_*.csv (comments) in the input folder.
File names sort chronologically, so sorted() keeps the months in order.

Usage:
    python src/data_processing/to_csv.py --input data/raw --output data/processed
Output:
    <output>/combined_reddit_submissions.csv
    <output>/combined_reddit_comments.csv
"""
import argparse
import glob
import os

import pandas as pd


def combine_reddit_data(input_dir, prefix, output_path):
    """Concatenate all <prefix>_*.csv files from input_dir into one CSV at output_path."""
    file_list = sorted(glob.glob(os.path.join(input_dir, f"{prefix}_*.csv")))
    if not file_list:
        print(f"No files with prefix {prefix} found in {input_dir}.")
        return
    print(f"Combining {len(file_list)} files for {prefix}...")
    frames = [pd.read_csv(f, low_memory=False) for f in file_list]
    combined = pd.concat(frames, ignore_index=True)
    combined.to_csv(output_path, index=False)
    print(f"Saved to {output_path} ({len(combined):,} rows)\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default="data/raw", help="folder with the monthly RS_*.csv / RC_*.csv files")
    ap.add_argument("--output", default="data/processed", help="folder for the combined CSV files")
    args = ap.parse_args()
    os.makedirs(args.output, exist_ok=True)
    combine_reddit_data(args.input, "RS", os.path.join(args.output, "combined_reddit_submissions.csv"))
    combine_reddit_data(args.input, "RC", os.path.join(args.output, "combined_reddit_comments.csv"))
