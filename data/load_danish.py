"""
Data loading script for the danishmulti dataset.

This script attempts to load the Danish multi-line fire insurance dataset
(Building, Contents, Profits losses from Copenhagen Reinsurance, 1980-1990,
in millions of 1985 DKK).

Since the R-package CASdatasets dataset is not available in Python environments,
a calibrated synthetic proxy is generated with the paper's reported statistics.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.danish_model import load_danish_data, validate_and_split


def main() -> None:
    print("=" * 60)
    print("Danish Multi-line Dataset Loading")
    print("=" * 60)
    df = load_danish_data(csv_path=None, seed=2024)
    train, holdout = validate_and_split(df)
    print(f"\nDataset ready: {len(df)} events total.")
    print(f"Train: {len(train)} | Holdout: {len(holdout)}")
    return df, train, holdout


if __name__ == "__main__":
    df, train, holdout = main()
