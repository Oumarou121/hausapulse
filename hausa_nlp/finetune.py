from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, Trainer, TrainingArguments

from .data import load_split


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True)
    parser.add_argument("--dev", required=True)
    parser.add_argument("--text-column", default="tweet")
    parser.add_argument("--label-column", default="label")
    parser.add_argument("--model", default="Davlan/afro-xlmr-small")
    parser.add_argument("--output", default="artifacts/afro-xlmr-hausa")
    parser.add_argument("--epochs", type=float, default=3)
    args = parser.parse_args()
    train_x, train_y = load_split(args.train, args.text_column, args.label_column)
    dev_x, dev_y = load_split(args.dev, args.text_column, args.label_column)
    labels = sorted(set(train_y))
    to_id = {label: i for i, label in enumerate(labels)}
    unknown = set(dev_y) - set(labels)
    if unknown:
        raise ValueError(f"Dev labels absent from train set: {sorted(unknown)}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    def prepare(texts: list[str], ys: list[str]) -> Dataset:
        ds = Dataset.from_dict({"text": texts, "label": [to_id[y] for y in ys]})
        return ds.map(lambda batch: tokenizer(batch["text"], truncation=True, max_length=160), batched=True)

    train_ds, dev_ds = prepare(train_x, train_y), prepare(dev_x, dev_y)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=len(labels), id2label={i: l for l, i in to_id.items()}, label2id=to_id)

    def metrics(eval_pred):
        logits, gold = eval_pred
        pred = np.argmax(logits, axis=-1)
        return {"macro_f1": f1_score(gold, pred, average="macro"), "accuracy": accuracy_score(gold, pred)}

    training = TrainingArguments(
        output_dir=args.output, learning_rate=2e-5, per_device_train_batch_size=16,
        per_device_eval_batch_size=32, num_train_epochs=args.epochs, weight_decay=0.01,
        seed=42, report_to="none", eval_strategy="epoch", save_strategy="epoch",
        load_best_model_at_end=True, metric_for_best_model="macro_f1", greater_is_better=True,
    )
    trainer = Trainer(model=model, args=training, train_dataset=train_ds, eval_dataset=dev_ds,
                      processing_class=tokenizer, data_collator=DataCollatorWithPadding(tokenizer),
                      compute_metrics=metrics)
    trainer.train()
    print(trainer.evaluate())
    Path(args.output).mkdir(parents=True, exist_ok=True)
    trainer.save_model(args.output)
    tokenizer.save_pretrained(args.output)


if __name__ == "__main__":
    main()
