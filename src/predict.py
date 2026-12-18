"""One predictor interface for the baseline, the transformer and their ensemble."""
import importlib.util
import json
import sys
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import LABEL_NAMES, MAX_LEN, MODELS_DIR, UNCERTAIN_BAND  # noqa: E402
from src.data import clean_text  # noqa: E402


def available_backends() -> List[str]:
    """Backends that can actually run right now (model files + libraries present)."""
    out = []
    if (MODELS_DIR / "baseline.joblib").exists():
        out.append("baseline")
    has_libs = all(importlib.util.find_spec(m) for m in ("torch", "transformers"))
    if (MODELS_DIR / "transformer" / "config.json").exists() and has_libs:
        out.append("transformer")
    if len(out) == 2:
        out.append("ensemble")
    return out


def load_model_meta(backend: str) -> Dict:
    """Metadata written at training time (dataset, split, test metrics, demo flag)."""
    name = "baseline" if backend in ("baseline", "ensemble") else backend
    path = MODELS_DIR / f"{name}_meta.json"
    return json.loads(path.read_text()) if path.exists() else {}


def verdict_from_prob(p_fake: float) -> str:
    if abs(p_fake - 0.5) < UNCERTAIN_BAND:
        return "uncertain"
    return "likely fake" if p_fake >= 0.5 else "likely real"


class FakeNewsPredictor:
    """predict_proba(texts) -> array of shape (n, 2): [P(real), P(fake)]."""

    def __init__(self, backend: str = "baseline"):
        self.backend = backend
        if backend == "baseline":
            self.model = joblib.load(MODELS_DIR / "baseline.joblib")
        elif backend == "transformer":
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            path = MODELS_DIR / "transformer"
            self.torch = torch
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.tokenizer = AutoTokenizer.from_pretrained(path)
            self.model = AutoModelForSequenceClassification.from_pretrained(path)
            self.model.to(self.device).eval()
        elif backend == "ensemble":
            self.members = [FakeNewsPredictor("baseline"), FakeNewsPredictor("transformer")]
        else:
            raise ValueError("backend must be 'baseline', 'transformer' or 'ensemble'")

    def predict_proba(self, texts: List[str], batch_size: int = 16) -> np.ndarray:
        if self.backend == "ensemble":
            return np.mean([m.predict_proba(texts, batch_size) for m in self.members], axis=0)
        texts = [clean_text(t) or " " for t in texts]
        if self.backend == "baseline":
            return self.model.predict_proba(texts)

        probs = []
        with self.torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch = self.tokenizer(texts[i:i + batch_size], truncation=True,
                                       max_length=MAX_LEN, padding=True,
                                       return_tensors="pt").to(self.device)
                logits = self.model(**batch).logits
                probs.append(self.torch.softmax(logits, dim=-1).cpu().numpy())
        return np.vstack(probs)

    def predict(self, text: str) -> dict:
        p_fake = float(self.predict_proba([text])[0, 1])
        label = int(p_fake >= 0.5)
        return {
            "label": LABEL_NAMES[label],
            "verdict": verdict_from_prob(p_fake),
            "prob_fake": p_fake,
            "confidence": p_fake if label == 1 else 1 - p_fake,
        }
