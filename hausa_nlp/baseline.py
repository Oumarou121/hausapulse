from __future__ import annotations

import argparse
import csv
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import Pipeline

from .data import load_split
from .analysis import has_english_marker, summarize_split


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True)
    parser.add_argument("--dev", required=True)
    parser.add_argument("--text-column", default="tweet")
    parser.add_argument("--label-column", default="label")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--errors", default="artifacts/errors.csv")
    args = parser.parse_args()
    train_x, train_y = load_split(args.train, args.text_column, args.label_column)
    dev_x, dev_y = load_split(args.dev, args.text_column, args.label_column)
    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("classifier", LogisticRegression(max_iter=1500, class_weight="balanced", random_state=args.seed)),
    ])
    model.fit(train_x, train_y)
    pred = model.predict(dev_x)
    print(f"train_rows={len(train_x)} dev_rows={len(dev_x)}")
    print(f"accuracy={accuracy_score(dev_y, pred):.4f}")
    print(f"macro_f1={f1_score(dev_y, pred, average='macro'):.4f}")
    mixed = [i for i, text in enumerate(dev_x) if has_english_marker(text)]
    pure = [i for i, text in enumerate(dev_x) if not has_english_marker(text)]
    print(f"english_marker_proxy={summarize_split([dev_y[i] for i in mixed], [pred[i] for i in mixed])}")
    print(f"no_english_marker={summarize_split([dev_y[i] for i in pure], [pred[i] for i in pure])}")
    print(classification_report(dev_y, pred, zero_division=0))
    out = Path(args.errors)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["text", "gold", "prediction", "english_marker_proxy"])
        writer.writeheader()
        writer.writerows({"text": x, "gold": y, "prediction": p,
                          "english_marker_proxy": has_english_marker(x)}
                         for x, y, p in zip(dev_x, dev_y, pred) if y != p)
    print(f"errors_csv={out}")


if __name__ == "__main__":
    main()
