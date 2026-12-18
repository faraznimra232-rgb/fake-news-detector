"""Convert the ISOT Fake News dataset (Fake.csv + True.csv) to the unified format.

Download it from Kaggle ("Fake and real news dataset" by ISOT / Clément Bisaillon),
put Fake.csv and True.csv in data/raw/, then run:

    python -m src.prepare_isot
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import DATA_DIR  # noqa: E402


def main() -> None:
    raw = DATA_DIR / "raw"
    fake = pd.read_csv(raw / "Fake.csv")
    real = pd.read_csv(raw / "True.csv")
    fake["label"] = 1
    real["label"] = 0

    df = pd.concat([fake, real], ignore_index=True)
    df = df[["title", "text", "subject", "date", "label"]]
    # A few rows have a URL or junk in the date column
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    out = DATA_DIR / "processed" / "isot.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Saved {len(df)} rows to {out}")
    print(df["label"].value_counts().rename({0: "real", 1: "fake"}).to_string())


if __name__ == "__main__":
    main()
