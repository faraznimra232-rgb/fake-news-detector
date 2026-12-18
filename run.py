"""One entry point for common tasks (works the same on Windows, macOS and Linux).

    python run.py demo                 # synthetic demo data -> train baseline -> open the app
    python run.py data                 # download a real dataset (no login)
    python run.py train                # train the baseline on the downloaded dataset
    python run.py app                  # open the web app
    python run.py analyze --file article.txt
    python run.py analyze --url https://example.com/news/story
    python run.py analyze --text "paste text here" --summary abstractive
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def launch_app() -> None:
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(ROOT / "app" / "streamlit_app.py")],
                   cwd=ROOT, check=False)


def cmd_demo(_args) -> None:
    from src import make_sample_data, train_baseline
    csv = make_sample_data.main()
    train_baseline.main(["--data", str(csv), "--split", "random"])
    print("\nDemo model ready. Starting the app (Ctrl+C to stop)...\n")
    launch_app()


def cmd_data(args) -> None:
    if args.source == "isot":
        from src import download_isot
        download_isot.main()   # needs Kaggle access
    else:
        from src import download_fakereal
        download_fakereal.main()  # no login needed


def default_dataset() -> str:
    for name in ("fake_real.csv", "isot.csv"):
        p = ROOT / "data" / "processed" / name
        if p.exists():
            return str(p)
    sys.exit("No dataset found. Run `python run.py data` first.")


def cmd_train(args) -> None:
    from src import train_baseline
    train_baseline.main(["--data", args.data or default_dataset(), "--split", args.split])


def cmd_analyze(args) -> None:
    from src.pipeline import build_report_markdown, analyze
    from src.predict import FakeNewsPredictor, available_backends, load_model_meta

    backends = available_backends()
    if not backends:
        sys.exit("No trained model found. Run `python run.py demo` or `python run.py train` first.")
    backend = args.backend if args.backend in backends else backends[0]

    title = None
    if args.url:
        from src.fetch import fetch_article
        art = fetch_article(args.url)
        title, text = art["title"], f"{art['title']}. {art['text']}"
    elif args.file:
        text = Path(args.file).read_text(encoding="utf-8")
    elif args.text:
        text = args.text
    else:
        sys.exit("Give one of --text, --file or --url.")

    res = analyze(text, FakeNewsPredictor(backend), summary_backend=args.summary,
                  num_sentences=args.sentences, explain=not args.no_explain,
                  demo_model=bool(load_model_meta(backend).get("demo")), title=title)
    print(build_report_markdown(res))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("demo", help="demo data + baseline model + app").set_defaults(fn=cmd_demo)
    d = sub.add_parser("data", help="download a real dataset")
    d.add_argument("--source", default="fakereal", choices=["fakereal", "isot"],
                   help="fakereal = 6.3k articles from GitHub, no login (default); "
                        "isot = 45k articles from Kaggle")
    d.set_defaults(fn=cmd_data)
    t = sub.add_parser("train", help="train the baseline")
    t.add_argument("--data", default=None, help="CSV path (default: the downloaded dataset)")
    t.add_argument("--split", default="random", choices=["random", "source", "time"])
    t.set_defaults(fn=cmd_train)
    sub.add_parser("app", help="open the web app").set_defaults(fn=lambda _a: launch_app())
    a = sub.add_parser("analyze", help="analyze one article from the command line")
    a.add_argument("--text"); a.add_argument("--file"); a.add_argument("--url")
    a.add_argument("--backend", default="baseline", choices=["baseline", "transformer", "ensemble"])
    a.add_argument("--summary", default="extractive", choices=["extractive", "abstractive"])
    a.add_argument("--sentences", type=int, default=3)
    a.add_argument("--no_explain", action="store_true")
    a.set_defaults(fn=cmd_analyze)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
