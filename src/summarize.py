"""News summarization with two interchangeable backends.

extractive    (default) TextRank over TF-IDF sentence vectors with a lead bias.
              Instant, offline, no model download. Returns real sentences from
              the article, so it can never invent facts.
abstractive   DistilBART-CNN (or any seq2seq model) that writes a new summary.
              Needs `pip install -r requirements-transformer.txt` and downloads
              the model on first use. Falls back to extractive if unavailable.
"""
import importlib.util
import re
import sys
from functools import lru_cache
from pathlib import Path
from typing import Dict, List

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import SUMMARY_MODEL  # noqa: E402

_ABBR_RE = re.compile(
    r"\b(Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|No|Inc|Ltd|Co|Gen|Sen|Rep|Gov|Lt|Col|Sgt|Capt"
    r"|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.")
_INITIAL_RE = re.compile(r"\b([A-Z])\.(?=[A-Z\s]|$)")
_SPLIT_RE = re.compile(
    r"""(?:(?<=[.!?\u06D4\u061F])|(?<=[.!?\u06D4\u061F]["\u201d\u2019)]))\s+"""
    r"""(?=["\u201c\u2018(]?[A-Z0-9\u0600-\u06FF])""")
_HTML_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"https?://\S+|www\.\S+")


def light_clean(text: str) -> str:
    """Remove markup and URLs but keep the wording (unlike data.clean_text)."""
    text = _HTML_RE.sub(" ", text or "")
    text = _URL_RE.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def split_sentences(text: str) -> List[str]:
    t = light_clean(text)
    t = _ABBR_RE.sub(lambda m: m.group(1) + "<DOT>", t)
    t = _INITIAL_RE.sub(lambda m: m.group(1) + "<DOT>", t)
    parts = _SPLIT_RE.split(t)
    return [p.replace("<DOT>", ".").strip() for p in parts if p.strip()]


def _textrank(sentences: List[str]) -> np.ndarray:
    n = len(sentences)
    if n <= 1:
        return np.ones(n)
    try:
        X = TfidfVectorizer(stop_words="english", sublinear_tf=True).fit_transform(sentences)
    except ValueError:  # no usable words
        return np.ones(n)
    sim = (X @ X.T).toarray()
    np.fill_diagonal(sim, 0.0)
    row = sim.sum(axis=1, keepdims=True)
    row[row == 0] = 1.0
    trans = sim / row
    d, rank = 0.85, np.ones(n) / n
    for _ in range(100):
        new = (1 - d) / n + d * trans.T @ rank
        if np.abs(new - rank).sum() < 1e-6:
            rank = new
            break
        rank = new
    return rank


def extractive_summary(text: str, num_sentences: int = 3) -> List[str]:
    """Return the `num_sentences` most central sentences, in original order."""
    sents = split_sentences(text)
    cand = [i for i, s in enumerate(sents) if 5 <= len(s.split()) <= 80]
    if len(cand) <= num_sentences:
        return [sents[i] for i in cand] or sents[:num_sentences]
    pool = [sents[i] for i in cand]
    scores = _textrank(pool)
    # News puts the key facts first: gently favour early sentences.
    position = 1.0 + 0.6 / (1.0 + np.arange(len(pool)))
    best = np.argsort(-(scores * position))[:num_sentences]
    return [pool[i] for i in sorted(best)]


def abstractive_available() -> bool:
    return all(importlib.util.find_spec(m) for m in ("torch", "transformers"))


@lru_cache(maxsize=2)
def _load_seq2seq(model_name: str):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    return tok, model, device, torch


def _chunk(sentences: List[str], max_words: int) -> List[str]:
    chunks, cur, count = [], [], 0
    for s in sentences:
        w = len(s.split())
        if cur and count + w > max_words:
            chunks.append(" ".join(cur))
            cur, count = [], 0
        cur.append(s)
        count += w
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def abstractive_summary(text: str, model_name: str = SUMMARY_MODEL,
                        max_new_tokens: int = 120, min_new_tokens: int = 30,
                        chunk_words: int = 550) -> str:
    tok, model, device, torch = _load_seq2seq(model_name)

    def gen(chunk: str, max_new: int, min_new: int) -> str:
        enc = tok(chunk, return_tensors="pt", truncation=True, max_length=1024).to(device)
        with torch.no_grad():
            ids = model.generate(**enc, num_beams=4, max_new_tokens=max_new,
                                 min_new_tokens=min_new, no_repeat_ngram_size=3,
                                 early_stopping=True)
        return tok.decode(ids[0], skip_special_tokens=True).strip()

    chunks = _chunk(split_sentences(text), chunk_words)
    if not chunks:
        return ""
    if len(chunks) == 1:
        return gen(chunks[0], max_new_tokens, min_new_tokens)
    # Long article: summarize every chunk, then summarize the summaries.
    partial = [gen(c, 80, 20) for c in chunks]
    return gen(" ".join(partial), max_new_tokens, min_new_tokens)


def summarize(text: str, backend: str = "extractive", num_sentences: int = 3) -> Dict:
    """Summarize an article.

    Returns {"summary": str, "key_points": [str], "backend": str, "note": str|None}.
    `key_points` are always the extractive sentences (bullet-friendly and faithful).
    """
    clean = light_clean(text)
    if len(clean.split()) < 25:
        return {"summary": clean, "key_points": [], "backend": "none",
                "note": "Text is too short to summarize."}

    key_points = extractive_summary(clean, max(num_sentences, 3))
    note, used = None, "extractive"
    summary = " ".join(extractive_summary(clean, num_sentences))

    if backend == "abstractive":
        if not abstractive_available():
            note = ("Abstractive summarizer needs torch + transformers "
                    "(pip install -r requirements-transformer.txt). Showing extractive summary.")
        else:
            try:
                summary, used = abstractive_summary(clean), "abstractive"
            except Exception as exc:  # no internet, out of memory, ...
                note = f"Abstractive summarizer failed ({type(exc).__name__}: {exc}). " \
                       "Showing extractive summary."
    return {"summary": summary, "key_points": key_points, "backend": used, "note": note}
