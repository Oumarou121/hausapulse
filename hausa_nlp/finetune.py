"""Fine-tune AfriBERTa for three-way Hausa sentiment on AfriSenti-SemEval."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score
from torch.utils.data import Dataset as TorchDataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, Trainer, TrainingArguments

from .analysis import has_english_marker, summarize_split
from .data import load_split


class SentimentDataset(TorchDataset):
    """Tokenized in memory without datasets' cache serialization overhead."""

    def __init__(self, tokenizer, texts: list[str], labels: list[str], label_to_id: dict[str, int], max_length: int):
        self.encodings = tokenizer(texts, truncation=True, max_length=max_length)
        self.labels = [label_to_id[label] for label in labels]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> dict[str, object]:
        item = {key: values[index] for key, values in self.encodings.items()}
        item["labels"] = self.labels[index]
        return item


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True)
    parser.add_argument("--dev", required=True)
    parser.add_argument("--text-column", default="tweet")
    parser.add_argument("--label-column", default="label")
    parser.add_argument("--model", default="castorini/afriberta_base")
    parser.add_argument("--output", default="artifacts/afriberta-hausa")
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--max-train-samples", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    train_x, train_y = load_split(args.train, args.text_column, args.label_column)
    dev_x, dev_y = load_split(args.dev, args.text_column, args.label_column)
    labels = ["negative", "neutral", "positive"]
    to_id = {label: i for i, label in enumerate(labels)}
    unknown = (set(train_y) | set(dev_y)) - set(labels)
    if unknown:
        raise ValueError(f"Unexpected sentiment labels: {sorted(unknown)}")
    if args.max_train_samples:
        train_x, train_y = train_x[:args.max_train_samples], train_y[:args.max_train_samples]

    tokenizer = AutoTokenizer.from_pretrained(args.model)

    train_ds = SentimentDataset(tokenizer, train_x, train_y, to_id, args.max_length)
    dev_ds = SentimentDataset(tokenizer, dev_x, dev_y, to_id, args.max_length)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=len(labels), id2label=dict(enumerate(labels)), label2id=to_id
    )

    def compute_metrics(eval_pred):
        logits, gold = eval_pred
        pred = np.argmax(logits, axis=-1)
        return {"macro_f1": f1_score(gold, pred, average="macro"), "accuracy": accuracy_score(gold, pred)}

    training = TrainingArguments(
        output_dir=args.output,
        learning_rate=2e-5,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        gradient_accumulation_steps=4,
        num_train_epochs=args.epochs,
        optim="adamw_torch",
        weight_decay=0.01,
        warmup_steps=100,
        seed=42,
        fp16=torch.cuda.is_available(),
        report_to="none",
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
    )
    trainer = Trainer(
        model=model,
        args=training,
        train_dataset=train_ds,
        eval_dataset=dev_ds,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )
    trainer.train()
    prediction = trainer.predict(dev_ds)
    predicted_ids = np.argmax(prediction.predictions, axis=-1)
    predicted = [labels[int(i)] for i in predicted_ids]
    report = classification_report(dev_y, predicted, labels=labels, output_dict=True, zero_division=0)
    english = [i for i, text in enumerate(dev_x) if has_english_marker(text)]
    no_english = [i for i, text in enumerate(dev_x) if not has_english_marker(text)]
    metrics = {
        "dataset": "AfriSenti-SemEval Hausa",
        "base_model": args.model,
        "train_rows": len(train_x),
        "dev_rows": len(dev_x),
        "epochs": args.epochs,
        "seed": 42,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "accuracy": float(accuracy_score(dev_y, predicted)),
        "macro_f1": float(f1_score(dev_y, predicted, average="macro")),
        "per_class": {label: report[label] for label in labels},
        "english_marker_proxy": summarize_split([dev_y[i] for i in english], [predicted[i] for i in english]),
        "no_english_marker": summarize_split([dev_y[i] for i in no_english], [predicted[i] for i in no_english]),
    }
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    trainer.save_model(out)
    tokenizer.save_pretrained(out)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    with (out / "errors.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["text", "gold", "prediction", "english_marker_proxy"])
        writer.writeheader()
        writer.writerows({"text": x, "gold": y, "prediction": p, "english_marker_proxy": has_english_marker(x)}
                         for x, y, p in zip(dev_x, dev_y, predicted) if y != p)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
