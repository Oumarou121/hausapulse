"""Run one Hausa sentiment prediction with the saved AfriBERTa checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", required=True, help="Hausa or code-switched text to classify")
    parser.add_argument("--model", default="artifacts/afriberta-hausa", help="Saved fine-tuned checkpoint")
    parser.add_argument("--max-length", type=int, default=128)
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        parser.error(f"Checkpoint not found: {model_path}. Run hausa_nlp.finetune first.")

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    inputs = tokenizer(args.text, return_tensors="pt", truncation=True, max_length=args.max_length)
    inputs = {name: tensor.to(device) for name, tensor in inputs.items()}

    with torch.inference_mode():
        probabilities = model(**inputs).logits.softmax(dim=-1)[0].cpu().tolist()
    id2label = model.config.id2label
    scores = {
        str(id2label.get(index, id2label.get(str(index), f"LABEL_{index}"))): float(score)
        for index, score in enumerate(probabilities)
    }
    prediction = max(scores, key=scores.get)
    print(json.dumps({"prediction": prediction, "probabilities": scores, "device": str(device)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()