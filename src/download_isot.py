"""Download the ISOT dataset from Kaggle and convert it to the project format.

    python -m src.download_isot

Uses `kagglehub`. If it fails (no internet, Kaggle asks you to log in), download
"Fake and real news dataset" manually, put Fake.csv and True.csv in data/raw/ and run
`python -m src.prepare_isot`.
"""
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import DATA_DIR  # noqa: E402
from src import prepare_isot  # noqa: E402

SLUG = "clmentbisaillon/fake-and-real-news-dataset"


def main() -> None:
    raw = DATA_DIR / "raw"
    if not ((raw / "Fake.csv").exists() and (raw / "True.csv").exists()):
        try:
            import kagglehub
            src_dir = Path(kagglehub.dataset_download(SLUG))
            for name in ("Fake.csv", "True.csv"):
                shutil.copy(src_dir / name, raw / name)
        except Exception as exc:
            sys.exit(f"Automatic download failed ({type(exc).__name__}: {exc}).\n"
                     f"Download it manually from https://www.kaggle.com/datasets/{SLUG}\n"
                     f"put Fake.csv and True.csv in {raw} and run: python -m src.prepare_isot")
    prepare_isot.main()


if __name__ == "__main__":
    main()
