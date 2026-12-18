"""analyze(): the one function the app and the CLI both call.

    text -> language check -> verdict -> summary + key points -> LIME word weights
"""
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.explain import explain_text  # noqa: E402
from src.lang import detect_language  # noqa: E402
from src.summarize import summarize  # noqa: E402

LANG_WARNINGS = {
    "urdu_script": "This text is in Urdu script. The models were trained on English news, "
                   "so the verdict is not meaningful.",
    "roman_urdu": "This looks like Roman Urdu. The models were trained on English news, "
                  "so the verdict is not meaningful.",
    "unknown": "The language could not be recognised as English, so the verdict may be unreliable.",
}


def analyze(text: str, predictor, summary_backend: str = "extractive",
            num_sentences: int = 3, explain: bool = True, num_samples: int = 300,
            demo_model: bool = False, title: Optional[str] = None) -> Dict:
    """Run the full analysis on one article and return a JSON-friendly dict."""
    text = (text or "").strip()
    n_words = len(text.split())
    language = detect_language(text)

    warnings = []
    if n_words < 80:
        warnings.append(f"Only {n_words} words: short texts give unreliable predictions.")
    if language != "english":
        warnings.append(LANG_WARNINGS.get(language, LANG_WARNINGS["unknown"]))
    if demo_model:
        warnings.append("The loaded model was trained on tiny synthetic DEMO data. "
                        "Train on a real dataset (see README) before trusting any verdict.")

    result = {"title": title, "word_count": n_words, "language": language,
              "backend": predictor.backend, "warnings": warnings,
              "analyzed_at": datetime.now().isoformat(timespec="seconds")}
    result.update(predictor.predict(text))
    result["summary"] = summarize(text, summary_backend, num_sentences)

    result["weights"] = []
    if explain:
        try:
            result["weights"] = explain_text(predictor, text, num_samples=num_samples)
        except Exception as exc:  # LIME can fail on degenerate input; never kill the app
            warnings.append(f"Word-level explanation unavailable ({type(exc).__name__}).")
    return result


def build_report_markdown(res: Dict) -> str:
    lines = [f"# News analysis{': ' + res['title'] if res.get('title') else ''}", "",
             f"- **Verdict:** {res['verdict'].upper()} "
             f"(P(fake) = {res['prob_fake']:.1%}, confidence {res['confidence']:.1%})",
             f"- **Model:** {res['backend']}",
             f"- **Words:** {res['word_count']} | **Language:** {res['language']}",
             f"- **Analyzed:** {res['analyzed_at']}", ""]
    if res["warnings"]:
        lines += ["## Warnings"] + [f"- {w}" for w in res["warnings"]] + [""]
    lines += ["## Summary", res["summary"]["summary"], ""]
    if res["summary"]["key_points"]:
        lines += ["## Key points"] + [f"- {p}" for p in res["summary"]["key_points"]] + [""]
    if res["weights"]:
        lines += ["## Words that influenced the prediction (+ = towards fake, - = towards real)"]
        lines += [f"- {w}: {v:+.3f}" for w, v in res["weights"]] + [""]
    lines += ["*A machine-learning signal based on writing style, not fact-checking. "
              "Verify important claims with trusted sources.*"]
    return "\n".join(lines)
