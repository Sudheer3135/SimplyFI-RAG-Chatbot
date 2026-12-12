"""Download the source dataset and store an unmodified CSV copy.

Source: Hugging Face dataset "Rami/FAQ_student_accesiblity_for_UTD", pinned to
a fixed revision so the data is reproducible. It contains 156 FAQ entries
taken from public University of Texas at Dallas FAQ pages.

Hugging Face publishes the data as Parquet. This script keeps that original
file and writes a CSV export with the same rows, columns and values. Cleaning
happens later, in rag/data_loader.py.

Usage:
    python scripts/download_dataset.py
"""

import sys
import urllib.request
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rag.config import RAW_DATASET_CSV  # noqa: E402

DATASET_ID = "Rami/FAQ_student_accesiblity_for_UTD"
REVISION = "d26e9511bf4570dcba1ea244f93807bdf14750c6"
PARQUET_FILE = "data/train-00000-of-00001-9bc25d8f81be2130.parquet"
SOURCE_URL = f"https://huggingface.co/datasets/{DATASET_ID}/resolve/{REVISION}/{PARQUET_FILE}"

RAW_PARQUET = RAW_DATASET_CSV.with_suffix(".parquet")


def main() -> None:
    RAW_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    if not RAW_PARQUET.exists():
        print(f"Downloading {SOURCE_URL}")
        urllib.request.urlretrieve(SOURCE_URL, RAW_PARQUET)

    df = pd.read_parquet(RAW_PARQUET)
    df.to_csv(RAW_DATASET_CSV, index=False)

    # Prove the CSV export is lossless.
    round_trip = pd.read_csv(RAW_DATASET_CSV, keep_default_na=False)
    if not round_trip.equals(df.astype(round_trip.dtypes.to_dict())):
        raise RuntimeError("CSV export does not match the original Parquet data")

    print(f"Saved {len(df)} rows x {df.shape[1]} columns to {RAW_DATASET_CSV}")


if __name__ == "__main__":
    main()
