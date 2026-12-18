import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from src.data import clean_text, split_data  # noqa: E402
from src.lang import detect_language  # noqa: E402
from src.summarize import extractive_summary, split_sentences, summarize  # noqa: E402

ARTICLE = (
    "Dr. Ayesha Khan said the U.S. delegation arrived on Monday. The talks cover trade, "
    "energy and water sharing between the two countries. Officials expect a draft agreement "
    "by March, according to a statement. Analysts said the energy chapter is the hardest "
    "part of the negotiation. A separate working group will meet next week to discuss "
    "water sharing. Local markets reacted calmly to the announcement.")


def test_clean_text_removes_agency_prefix_and_urls():
    out = clean_text("WASHINGTON (Reuters) - Talks begin <b>today</b> https://x.com/a")
    assert "Reuters" not in out and "http" not in out and "<b>" not in out
    assert out.startswith("Talks begin today")


def test_sentence_split_keeps_abbreviations():
    sents = split_sentences(ARTICLE)
    assert sents[0].startswith("Dr. Ayesha Khan") and "U.S. delegation" in sents[0]
    assert len(sents) == 6


def test_extractive_summary_returns_real_sentences_in_order():
    picked = extractive_summary(ARTICLE, 2)
    sents = split_sentences(ARTICLE)
    assert len(picked) == 2 and all(p in sents for p in picked)
    assert sents.index(picked[0]) < sents.index(picked[1])


def test_summarize_short_text_is_handled():
    assert summarize("Too short.")["backend"] == "none"


def test_abstractive_falls_back_without_libs_or_model():
    out = summarize(ARTICLE * 2, backend="abstractive")
    assert out["summary"]  # always returns something


def test_language_detection():
    assert detect_language(ARTICLE) == "english"
    assert detect_language("یہ ایک خبر ہے جو آج شائع ہوئی ہے اور بہت اہم ہے") == "urdu_script"
    assert detect_language("yeh khabar aaj shaya hui hai aur wo mulk ke liye bohat ahem hai "
                           "lekin ab kya hoga") == "roman_urdu"


def test_random_split_is_stratified():
    df = pd.DataFrame({"content": [f"a{i}" for i in range(200)], "label": [0, 1] * 100})
    tr, va, te = split_data(df, "random")
    assert abs(te["label"].mean() - 0.5) < 0.05 and len(tr) + len(va) + len(te) == 200
