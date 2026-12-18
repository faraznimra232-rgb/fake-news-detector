"""Train the TF-IDF + Logistic Regression baseline.

Usage (from the project root):
    python -m src.train_baseline --data data/processed/isot.csv --split random
"""
import argparse
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import MODELS_DIR, RANDOM_SEED, REPORTS_DIR  # noqa: E402
from src.data import load_dataset, split_data  # noqa: E402
from src.metrics import (compute_metrics, print_metrics,  # noqa: E402
                         save_confusion_matrix, save_json)


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True, ngram_range=(1, 2), min_df=2, max_df=0.9,
            sublinear_tf=True, max_features=200_000, stop_words="english")),
        ("clf", LogisticRegression(
            C=2.0, max_iter=1000, class_weight="balanced", random_state=RANDOM_SEED)),
    ])


def show_top_features(pipe: Pipeline, k: int = 20) -> None:
    """Print the words the model relies on most. If you see publisher names or
    formatting artefacts here, the model is learning shortcuts, not fake news."""
    vocab = np.array(pipe.named_steps["tfidf"].get_feature_names_out())
    coef = pipe.named_steps["clf"].coef_[0]
    order = np.argsort(coef)
    print("\nMost 'real' features:", ", ".join(vocab[order[:k]]))
    print("Most 'fake' features:", ", ".join(vocab[order[-k:][::-1]]))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="CSV with title,text,label")
    ap.add_argument("--split", default="random", choices=["random", "source", "time"])
    ap.add_argument("--flip_labels", action="store_true",
                    help="use if the dataset has 1 = real, 0 = fake")
    args = ap.parse_args(argv)

    df = load_dataset(args.data, flip_labels=args.flip_labels)
    train, val, test = split_data(df, args.split)

    pipe = build_pipeline()
    pipe.fit(train["content"], train["label"])

    results = {}
    for name, part in (("val", val), ("test", test)):
        pred = pipe.predict(part["content"])
        prob = pipe.predict_proba(part["content"])[:, 1]
        m = compute_metrics(part["label"], pred, prob)
        print_metrics(name, m)
        results[name] = m

    tag = f"baseline_{args.split}"
    save_json(results, REPORTS_DIR / f"{tag}_metrics.json")
    save_confusion_matrix(results["test"]["confusion_matrix"],
                          REPORTS_DIR / f"{tag}_confusion.png",
                          f"TF-IDF + LR ({args.split} split)")
    joblib.dump(pipe, MODELS_DIR / "baseline.joblib")
    save_json({
        "backend": "baseline", "dataset": Path(args.data).name, "split": args.split,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "n_train": int(len(train)), "test": results["test"],
        "demo": Path(args.data).stem.startswith("sample_demo"),
    }, MODELS_DIR / "baseline_meta.json")
    show_top_features(pipe)
    print(f"\nSaved model to {MODELS_DIR / 'baseline.joblib'}")


if __name__ == "__main__":
    main()
