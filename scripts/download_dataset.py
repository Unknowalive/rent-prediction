"""Download the official House Rent dataset from a public mirror."""

from __future__ import annotations

import argparse
from pathlib import Path
from urllib.request import urlretrieve

DATASET_URL = (
    "https://raw.githubusercontent.com/AdvaitKisar/"
    "House-Rent-Prediction---ML-Project/main/House_Rent_Dataset.csv"
)


def download_dataset(output_path: Path) -> None:
    """Download dataset CSV to the target path."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading dataset to {output_path}...")
    urlretrieve(DATASET_URL, output_path)
    print("Download complete.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download Kaggle House Rent dataset mirror"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/House_Rent_Dataset.csv"),
        help="Output CSV path",
    )
    args = parser.parse_args()
    download_dataset(args.output)


if __name__ == "__main__":
    main()
