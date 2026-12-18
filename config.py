"""Central configuration for the Fake News Detector project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

# Label convention used everywhere in this project: 0 = real, 1 = fake
LABEL_NAMES = {0: "real", 1: "fake"}

RANDOM_SEED = 42
MIN_CHARS = 30  # drop articles shorter than this after cleaning

# Transformer classifier settings
TRANSFORMER_NAME = "distilbert-base-uncased"
MAX_LEN = 256

# Abstractive summarizer (downloaded from the Hugging Face Hub on first use, ~1.2 GB).
# The default extractive summarizer needs no download at all.
SUMMARY_MODEL = "sshleifer/distilbart-cnn-12-6"

# If P(fake) is within this distance of 0.5 the verdict is "uncertain"
UNCERTAIN_BAND = 0.10

for _d in (DATA_DIR / "raw", DATA_DIR / "processed", MODELS_DIR, REPORTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)
