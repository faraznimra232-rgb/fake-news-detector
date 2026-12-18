"""Download the "Fake or Real News" dataset (6,335 English articles, balanced) from GitHub.

No Kaggle account or login needed:

    python -m src.download_fakereal

Writes data/processed/fake_real.csv (title, text, label; 0 = real, 1 = fake).
"""
import sys
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import DATA_DIR  # noqa: E402

URL = "https://raw.githubusercontent.com/lutzhamel/fake-news/master/data/fake_or_real_news.csv"


def main() -> Path:
    raw_path = DATA_DIR / "raw" / "fake_or_real_news.csv"
    if not raw_path.exists():
        print(f"Downloading {URL} ...")
        try:
            resp = requests.get(URL, timeout=120)
            resp.raise_for_status()
        except requests.RequestException as exc:
            sys.exit(f"Download failed: {exc}\nOpen the URL above in your browser, save the file as "
                     f"{raw_path} and run this command again.")
        raw_path.write_bytes(resp.content)

    df = pd.read_csv(raw_path)
    df["label"] = df["label"].astype(str).str.strip().str.upper().map({"FAKE": 1, "REAL": 0})
    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)
    out = DATA_DIR / "processed" / "fake_real.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df[["title", "text", "label"]].to_csv(out, index=False)
    print(f"Saved {len(df)} rows to {out}")
    print(df["label"].value_counts().rename({0: "real", 1: "fake"}).to_string())
    return out


if __name__ == "__main__":
    main()
