# Hausa Sentiment Baselines

Reproducible training and error analysis for Hausa AfriSenti data. This repository contains a TF-IDF + logistic-regression baseline and an optional Hugging Face AfroXLMR fine-tuning entry point. Data is not redistributed: download the Hausa TSV files from the official AfriSenti repository and follow its terms and citation requirements.

## Data

Place Hausa training and development TSV files at `data/train.tsv` and `data/dev.tsv`. Expected columns are `tweet` and `label`; override these with `--text-column` and `--label-column` if needed.

## Baseline

```powershell
uv venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
uv run --python .venv\Scripts\python.exe python -m hausa_nlp.baseline --train data/train.tsv --dev data/dev.tsv
```

The program prints accuracy and macro-F1 and writes errors to `artifacts/errors.csv`. On AfriSenti-SemEval Hausa train/dev (14,172 / 2,677 rows), the TF-IDF word 1–2 gram + class-balanced logistic-regression baseline scored **75.23% accuracy** and **0.7544 macro-F1** (seed 42). This is a development-set result; do not describe it as test performance.

## Fine-tuning

Install `requirements-transformer.txt`, then run `python -m hausa_nlp.finetune --train data/train.tsv --dev data/dev.tsv`. It fine-tunes `Davlan/afro-xlmr-small`. A GPU is recommended. Report a score only with the exact data revision, split, seed, hardware and run output. No score is claimed here because the official corpus was not available during initial construction.

Code is MIT. AfriSenti data has separate terms; see the official [dataset repository](https://github.com/afrisenti-semeval/afrisent-semeval-2023).
