"""
Patient-Level Evaluation Split Generator
=======================================================
Generates a reproducible train/test split from duke_labels_full.csv
where each video (assumed to be one patient) is assigned entirely to
one partition. This prevents any patient-level data leakage.

Target split: 80% train (106 videos) / 20% test (26 videos), stratified
by the binary Label column (referral/no-referral) to preserve class
balance across partitions.

Output (eval_split.json):
    {
      "train": ["0001", "0002", ...],  # video_id strings
      "test":  ["0028", "0045", ...],
      "metadata": {
        "seed": 42,
        "total": 132,
        "train_n": 106,
        "test_n": 26,
        "train_referral_rate": 0.XX,
        "test_referral_rate": 0.XX
      }
    }

Usage:
    python generate_eval_split.py \
        --csv    ../../data/duke_labels_full.csv \
        --output eval_split.json \
        --seed   42
"""

import argparse
import json
import random
from pathlib import Path

import pandas as pd


def generate_split(
    csv_path: str,
    output_path: str,
    test_fraction: float = 0.20,
    seed: int = 42,
) -> None:
    df = pd.read_csv(csv_path)
    df["video_id"] = df["File Name"].astype(str).str.strip()

    # Stratify by referral label
    label_col = "Label"
    if label_col not in df.columns:
        raise ValueError(f"Column '{label_col}' not found in CSV. Check column names.")

    df[label_col] = df[label_col].astype(int)

    positive = df[df[label_col] == 1]["video_id"].tolist()
    negative = df[df[label_col] == 0]["video_id"].tolist()

    rng = random.Random(seed)
    rng.shuffle(positive)
    rng.shuffle(negative)

    n_test_pos = max(1, round(len(positive) * test_fraction))
    n_test_neg = max(1, round(len(negative) * test_fraction))

    test_pos  = positive[:n_test_pos]
    train_pos = positive[n_test_pos:]
    test_neg  = negative[:n_test_neg]
    train_neg = negative[n_test_neg:]

    test  = sorted(test_pos  + test_neg)
    train = sorted(train_pos + train_neg)

    test_referral_rate  = n_test_pos / len(test)  if test  else 0.0
    train_referral_rate = len(train_pos) / len(train) if train else 0.0

    split = {
        "train": train,
        "test":  test,
        "metadata": {
            "seed":                seed,
            "total":               len(df),
            "train_n":             len(train),
            "test_n":              len(test),
            "train_referral_rate": round(train_referral_rate, 4),
            "test_referral_rate":  round(test_referral_rate,  4),
            "positive_total":      len(positive),
            "negative_total":      len(negative),
        },
    }

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(split, f, indent=2)

    print(f"Split saved to {output_path}")
    print(f"  Train: {len(train)} videos  (referral rate: {train_referral_rate:.1%})")
    print(f"  Test:  {len(test)} videos   (referral rate: {test_referral_rate:.1%})")
    print(f"  Seed:  {seed}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate patient-level VQA eval split.")
    parser.add_argument("--csv",      required=True,            help="Path to duke_labels_full.csv")
    parser.add_argument("--output",   default="eval_split.json",help="Output path for split JSON")
    parser.add_argument("--test_frac",type=float, default=0.20, help="Fraction of videos for test (default: 0.20)")
    parser.add_argument("--seed",     type=int,   default=42,   help="Random seed (default: 42)")
    args = parser.parse_args()

    generate_split(
        csv_path=args.csv,
        output_path=args.output,
        test_fraction=args.test_frac,
        seed=args.seed,
    )
