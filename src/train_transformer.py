"""Fine-tune a transformer (default: DistilBERT) for fake news classification.

Run on a GPU (Kaggle / Colab free GPU is enough):
    python -m src.train_transformer --data data/processed/isot.csv --epochs 2

Quick CPU smoke test:
    python -m src.train_transformer --data data/processed/isot.csv --max_train_samples 500 --epochs 1
"""
import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, EarlyStoppingCallback, Trainer,
                          TrainingArguments, set_seed)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import MAX_LEN, MODELS_DIR, RANDOM_SEED, REPORTS_DIR, TRANSFORMER_NAME  # noqa: E402
from src.data import load_dataset, split_data  # noqa: E402
from src.metrics import (compute_metrics, print_metrics,  # noqa: E402
                         save_confusion_matrix, save_json)


class NewsDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len):
        self.enc = tokenizer(list(texts), truncation=True, max_length=max_len)
        self.labels = [int(x) for x in labels]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        item["labels"] = self.labels[i]
        return item


def hf_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    m = compute_metrics(labels, preds)
    return {k: m[k] for k in ("accuracy", "precision", "recall", "f1")}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="random", choices=["random", "source", "time"])
    ap.add_argument("--model_name", default=TRANSFORMER_NAME)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max_len", type=int, default=MAX_LEN)
    ap.add_argument("--max_train_samples", type=int, default=None,
                    help="subsample training rows for quick tests")
    ap.add_argument("--flip_labels", action="store_true")
    args = ap.parse_args(argv)

    set_seed(RANDOM_SEED)
    df = load_dataset(args.data, flip_labels=args.flip_labels)
    train, val, test = split_data(df, args.split)
    if args.max_train_samples:
        train = train.sample(min(args.max_train_samples, len(train)), random_state=RANDOM_SEED)
        val = val.sample(min(args.max_train_samples // 4 or 1, len(val)), random_state=RANDOM_SEED)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name, num_labels=2, id2label={0: "real", 1: "fake"},
        label2id={"real": 0, "fake": 1})

    train_ds = NewsDataset(train["content"], train["label"], tokenizer, args.max_len)
    val_ds = NewsDataset(val["content"], val["label"], tokenizer, args.max_len)
    test_ds = NewsDataset(test["content"], test["label"], tokenizer, args.max_len)

    training_args = TrainingArguments(
        output_dir=str(MODELS_DIR / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=64,
        learning_rate=args.lr,
        weight_decay=0.01,
        warmup_ratio=0.06,
        eval_strategy="epoch",          # needs transformers >= 4.41
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        save_total_limit=1,
        fp16=torch.cuda.is_available(),
        report_to="none",
        seed=RANDOM_SEED,
    )
    trainer = Trainer(
        model=model, args=training_args, train_dataset=train_ds, eval_dataset=val_ds,
        data_collator=DataCollatorWithPadding(tokenizer), compute_metrics=hf_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=1)],
    )
    trainer.train()

    out = trainer.predict(test_ds)
    logits = out.predictions
    probs = torch.softmax(torch.tensor(logits), dim=-1).numpy()[:, 1]
    preds = np.argmax(logits, axis=-1)
    m = compute_metrics(test["label"], preds, probs)
    print_metrics("test", m)

    tag = f"transformer_{args.split}"
    save_json({"test": m, "model": args.model_name}, REPORTS_DIR / f"{tag}_metrics.json")
    save_confusion_matrix(m["confusion_matrix"], REPORTS_DIR / f"{tag}_confusion.png",
                          f"{args.model_name} ({args.split} split)")

    save_dir = MODELS_DIR / "transformer"
    trainer.save_model(str(save_dir))
    tokenizer.save_pretrained(str(save_dir))
    save_json({
        "backend": "transformer", "model": args.model_name, "dataset": Path(args.data).name,
        "split": args.split, "trained_at": datetime.now().isoformat(timespec="seconds"),
        "n_train": int(len(train)), "test": m,
        "demo": Path(args.data).stem.startswith("sample_demo"),
    }, MODELS_DIR / "transformer_meta.json")
    print(f"Saved model to {save_dir}")


if __name__ == "__main__":
    main()
