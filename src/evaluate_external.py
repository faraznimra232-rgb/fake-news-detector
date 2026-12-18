"""Evaluate a trained model on data it has never seen: another dataset, or your
own scraped news.

If the CSV has a `label` column (0 = real, 1 = fake) you get metrics.
If it has no labels you get predictions and a per-source summary.

Usage:
    python -m src.evaluate_external --input data/raw/scraped_labeled.csv --backend baseline
    python -m src.evaluate_external --input data/raw/scraped.csv --backend transformer

Scraper output columns that are used: title, text, source (optional), label (optional).
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import REPORTS_DIR  # noqa: E402
from src.data import MIN_CHARS, build_content  # noqa: E402
from src.metrics import (compute_metrics, print_metrics,  # noqa: E402
                         save_confusion_matrix, save_json)
from src.predict import FakeNewsPredictor  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--backend", default="baseline", choices=["baseline", "transformer"])
    ap.add_argument("--name", default=None, help="tag used in output file names")
    ap.add_argument("--flip_labels", action="store_true",
                    help="use if the file has 1 = real, 0 = fake")
    args = ap.parse_args()

    df = pd.read_csv(args.input)
    if "text" not in df.columns:
        raise ValueError("Input CSV needs a `text` column.")
    df["content"] = build_content(df)
    df = df[df["content"].str.len() >= MIN_CHARS].drop_duplicates("content").reset_index(drop=True)

    predictor = FakeNewsPredictor(args.backend)
    df["prob_fake"] = predictor.predict_proba(df["content"].tolist())[:, 1]
    df["pred_label"] = (df["prob_fake"] >= 0.5).astype(int)

    tag = args.name or Path(args.input).stem
    if "label" in df.columns and df["label"].notna().any():
        labeled = df.dropna(subset=["label"]).copy()
        labeled["label"] = labeled["label"].astype(int)
        if args.flip_labels:
            labeled["label"] = 1 - labeled["label"]
        m = compute_metrics(labeled["label"], labeled["pred_label"], labeled["prob_fake"])
        print_metrics(f"{tag} / {args.backend}", m)
        save_json(m, REPORTS_DIR / f"external_{tag}_{args.backend}_metrics.json")
        save_confusion_matrix(m["confusion_matrix"],
                              REPORTS_DIR / f"external_{tag}_{args.backend}_confusion.png",
                              f"{tag} ({args.backend})")
    else:
        print("No labels found: writing predictions only.")

    if "source" in df.columns:
        summary = df.groupby("source")["pred_label"].agg(["count", "mean"])
        summary.columns = ["articles", "share_flagged_fake"]
        print("\nShare of articles flagged as fake, per source:")
        print(summary.sort_values("share_flagged_fake", ascending=False).to_string())

    out_path = REPORTS_DIR / f"predictions_{tag}_{args.backend}.csv"
    df.drop(columns=["content"]).to_csv(out_path, index=False)
    print(f"\nSaved predictions to {out_path}")


if __name__ == "__main__":
    main()
