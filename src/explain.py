"""Word-level explanations using LIME (works with every model backend)."""
import sys
from pathlib import Path
from typing import List, Tuple

from lime.lime_text import LimeTextExplainer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import RANDOM_SEED  # noqa: E402
from src.data import clean_text  # noqa: E402


def explain_text(predictor, text: str, num_features: int = 12,
                 num_samples: int = 500, max_words: int = 400) -> List[Tuple[str, float]]:
    """Return [(word, weight), ...]. Positive weight pushes towards FAKE,
    negative weight pushes towards REAL.

    Only the first `max_words` words are perturbed: it keeps LIME fast, and the
    transformer only reads the first MAX_LEN tokens anyway.
    num_samples trades speed for stability (300 is a good CPU default).
    """
    words = clean_text(text).split()
    if not words:
        return []
    explainer = LimeTextExplainer(class_names=["real", "fake"], random_state=RANDOM_SEED)
    exp = explainer.explain_instance(
        " ".join(words[:max_words]), predictor.predict_proba,
        num_features=num_features, num_samples=num_samples, labels=(1,))
    return exp.as_list(label=1)
