"""Data loading, cleaning and splitting.

Expected CSV columns:
    title   (optional)  headline
    text    (required)  article body
    label   (required)  0 = real, 1 = fake
    source  (optional)  publisher / domain, needed for --split source
    date    (optional)  publication date, needed for --split time
"""
import re
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import MIN_CHARS, RANDOM_SEED  # noqa: E402

HTML_RE = re.compile(r"<[^>]+>")
URL_RE = re.compile(r"https?://\S+|www\.\S+|pic\.twitter\.com/\S+")
# "WASHINGTON (Reuters) - " style prefixes leak the publisher and inflate accuracy
AGENCY_PREFIX_RE = re.compile(r"^\s*[A-Z][A-Za-z ,.\-/]{0,60}\((?:Reuters|AP|AFP)\)\s*[-\u2013\u2014]\s*")
AGENCY_WORD_RE = re.compile(r"\b(?:Reuters|REUTERS)\b")
# Boilerplate that only some publishers add (another shortcut a model could learn)
LEAK_RE = re.compile(
    r"(?i)\b(?:featured image|image via|photo via|photo by|video via)\b[^.\n]{0,80}"
    r"|\b21st century wire\b")
WS_RE = re.compile(r"\s+")


def clean_text(text) -> str:
    """Remove HTML, URLs and publisher-specific leakage, normalise whitespace."""
    if not isinstance(text, str):
        return ""
    text = HTML_RE.sub(" ", text)
    text = URL_RE.sub(" ", text)
    text = AGENCY_PREFIX_RE.sub("", text)
    text = AGENCY_WORD_RE.sub(" ", text)
    text = LEAK_RE.sub(" ", text)
    return WS_RE.sub(" ", text).strip()


def build_content(df: pd.DataFrame) -> pd.Series:
    """Combine title + text into a single cleaned string."""
    title = df["title"].fillna("") if "title" in df.columns else ""
    body = df["text"].fillna("")
    combined = (title + ". " + body) if isinstance(title, pd.Series) else body
    return combined.map(clean_text)


def load_dataset(path, flip_labels: bool = False) -> pd.DataFrame:
    """Load a CSV, clean it and return a frame with `content` and int `label`."""
    df = pd.read_csv(path)
    missing = [c for c in ("text", "label") if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing required column(s): {missing}")

    df = df.dropna(subset=["label"]).copy()
    if df["label"].dtype == object:  # accept "fake"/"real" style labels too
        mapping = {"fake": 1, "false": 1, "real": 0, "true": 0}
        df["label"] = df["label"].astype(str).str.strip().str.lower().map(mapping)
        if df["label"].isna().any():
            raise ValueError("String labels must be one of: fake, false, real, true.")
    df["label"] = df["label"].astype(int)
    if flip_labels:
        df["label"] = 1 - df["label"]
    if not set(df["label"].unique()) <= {0, 1}:
        raise ValueError("Labels must be 0 (real) or 1 (fake).")

    df["content"] = build_content(df)
    df = df[df["content"].str.len() >= MIN_CHARS]
    before = len(df)
    df = df.drop_duplicates(subset="content").reset_index(drop=True)
    print(f"Loaded {len(df)} articles ({before - len(df)} duplicates removed). "
          f"Fake share: {df['label'].mean():.1%}")
    return df


def split_data(df: pd.DataFrame, strategy: str = "random", test_size: float = 0.2,
               val_size: float = 0.1, seed: int = RANDOM_SEED):
    """Return train, val, test frames.

    strategy:
        random  stratified random split (easiest, but over-optimistic)
        source  whole publishers held out for testing (needs a `source` column)
        time    newest articles held out for testing (needs a `date` column)
    """
    if strategy == "random":
        train_val, test = train_test_split(
            df, test_size=test_size, stratify=df["label"], random_state=seed)
    elif strategy == "source":
        if "source" not in df.columns:
            raise ValueError("--split source needs a `source` column in the CSV.")
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        tv_idx, te_idx = next(gss.split(df, groups=df["source"]))
        train_val, test = df.iloc[tv_idx], df.iloc[te_idx]
    elif strategy == "time":
        if "date" not in df.columns:
            raise ValueError("--split time needs a `date` column in the CSV.")
        d = df.assign(date=pd.to_datetime(df["date"], errors="coerce"))
        d = d.dropna(subset=["date"]).sort_values("date")
        cut = int(len(d) * (1 - test_size))
        train_val, test = d.iloc[:cut], d.iloc[cut:]
    else:
        raise ValueError(f"Unknown split strategy: {strategy}")

    if test["label"].nunique() < 2:
        print("WARNING: the test set contains only one class, so metrics will be "
              "misleading. Try a different --split.")

    val_frac = val_size / (1 - test_size)
    train, val = train_test_split(
        train_val, test_size=val_frac, stratify=train_val["label"], random_state=seed)

    for name, part in (("train", train), ("val", val), ("test", test)):
        print(f"  {name:5s}: {len(part):6d} rows, fake share {part['label'].mean():.1%}")
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)
