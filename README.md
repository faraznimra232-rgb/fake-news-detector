# Fake News Detector + News Summarizer

Paste a news article (or a URL) and get:

1. **Verdict**: likely fake / likely real / uncertain, with a confidence score
2. **Summary + key points** of the article (extractive by default, optional abstractive)
3. **Explanation**: the words that pushed the prediction towards fake (red) or real (green), via LIME
4. **Downloadable report** (Markdown / JSON) and a **batch mode** for CSV files

Two classifiers are compared: **TF-IDF + Logistic Regression** (baseline) and a fine-tuned
**DistilBERT**; the app can also average both ("ensemble").
Label convention everywhere: `0 = real`, `1 = fake`.

## Quick start (2 minutes, no downloads)

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run.py demo
```

`run.py demo` generates a tiny **synthetic** dataset, trains the baseline in seconds and opens
the app at http://localhost:8501. The app shows a "DEMO model" warning: the demo data is
template-generated, so its scores mean nothing. It exists so you can see everything working.

## Real model (do this for your portfolio / report)

```bash
python run.py data        # downloads "Fake or Real News" (6.3k articles) from GitHub, no login
python run.py train       # trains the baseline, saves metrics + confusion matrix in reports/
python run.py app
```

For a bigger second dataset (ISOT, 45k articles, needs Kaggle): `python run.py data --source isot`
(or put `Fake.csv` and `True.csv` in `data/raw/` and run `python -m src.prepare_isot`).
Training on one dataset and testing on the other is an excellent external-validation experiment:
`python -m src.evaluate_external --input data/processed/isot.csv --backend baseline`.

**Known bias of "Fake or Real News":** most articles are about the 2016 US election, so the model
partly learns topics ("hillary", "2016", "october") and web boilerplate ("share", "print")
rather than fakeness. Expect strong scores on this dataset and weaker ones on other news.

**Read the "Most fake / real features" list printed after training.** Publisher names or
formatting artefacts there mean the model learned shortcuts, not fake news. `src/data.py`
already strips agency prefixes (`WASHINGTON (Reuters) -`), "Featured image via ..." lines
and similar leaks. Add more patterns if you see new ones.

### Optional: DistilBERT and abstractive summaries (GPU recommended)

```bash
pip install -r requirements-transformer.txt
python -m src.train_transformer --data data/processed/fake_real.csv --epochs 2
```

Run this on a free **Kaggle / Colab GPU**: upload the project, enable the GPU, run the same
command, then download the `models/transformer/` folder into your local `models/`.
CPU smoke test: add `--max_train_samples 500 --epochs 1`.
Once `models/transformer/` exists the app offers `transformer` and `ensemble` automatically.
With torch + transformers installed the app also offers the **abstractive** summarizer
(downloads ~1.2 GB `sshleifer/distilbart-cnn-12-6` on first use).

## Command line

```bash
python run.py analyze --file article.txt
python run.py analyze --url https://example.com/some-story --summary abstractive
python run.py analyze --text "paste text here" --backend ensemble --no_explain
```

## Test on data the model has never seen (the important step)

A model scoring 99% on a random split often fails on new publishers. Test on another dataset
and on ~100-200 articles you collected and labelled yourself:

```bash
python -m src.evaluate_external --input data/raw/scraped_labeled.csv --backend baseline
python -m src.evaluate_external --input data/raw/scraped_labeled.csv --backend transformer
```

Report in-domain and external scores side by side. A drop is normal, and explaining it
honestly makes the project more credible.

| Model | In-domain F1 | External dataset F1 | Scraped test F1 |
|---|---|---|---|
| TF-IDF + LR | | | |
| DistilBERT | | | |

Add 5-10 wrongly classified examples with a short explanation of why.

## Project structure

```
run.py                     demo / data / train / app / analyze commands
config.py                  paths and constants
requirements.txt           core install (light)
requirements-transformer.txt   optional torch + transformers
src/
  data.py                  loading, cleaning (leak removal), split strategies
  lang.py                  English / Urdu / Roman Urdu detector (used for warnings)
  summarize.py             extractive (TextRank) + abstractive (DistilBART) summaries
  fetch.py                 download a URL and extract the article text
  predict.py               baseline / transformer / ensemble predictor, verdicts
  explain.py               LIME word-level explanations
  pipeline.py              analyze(): verdict + summary + explanation in one call
  train_baseline.py        TF-IDF + Logistic Regression
  train_transformer.py     DistilBERT fine-tuning
  evaluate_external.py     evaluate on other datasets / your scraped news
  metrics.py               metrics + confusion matrix plots
  prepare_isot.py          ISOT -> project CSV format
  download_fakereal.py     GitHub download (no login) + convert
  download_isot.py         Kaggle download + prepare
  make_sample_data.py      synthetic demo data (demo only)
app/streamlit_app.py       web interface (single article, URL, batch CSV)
tests/test_smoke.py        run with: python -m pytest -q
```

## Split strategies

| `--split` | Use when | Note |
|---|---|---|
| `random` | quick baseline | over-optimistic |
| `source` | CSV has a `source` column | holds out whole publishers |
| `time` | CSV has a `date` column | holds out the newest articles |

ISOT's fake and real articles cover different date ranges, so a time split gives a nearly
one-class test set there. Use `random` on ISOT and rely on the external tests.

## Limitations

- A statistical signal based on writing style, **not fact-checking**. Satire, opinion and
  breaking news are hard for any style-based model.
- English only. Urdu / Roman Urdu input triggers a warning. For Urdu you need an Urdu dataset
  and a multilingual model, e.g. `--model_name xlm-roberta-base`.
- Abstractive summaries can occasionally get details wrong; the key points are always real
  sentences from the article.
- Fetch only pages whose terms allow automated access, respect `robots.txt`, and do not
  republish full article text.
