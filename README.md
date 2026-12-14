# Hausa Sentiment: TF-IDF Baseline vs AfriBERTa

A Hausa-first experiment on AfriSenti-SemEval's three-way tweet sentiment task. It compares a transparent word n-gram baseline with an African-language pretrained transformer fine-tuned on Hausa labels. The evaluation also audits common English-token markers as a deliberately weak code-switching proxy and exports every model error for manual Hausa review.

## Data and task

Download the Hausa (`ha`) train and dev TSVs from the [official AfriSenti-SemEval repository](https://github.com/afrisenti-semeval/afrisent-semeval-2023). Put them at `data/train.tsv` and `data/dev.tsv`. Expected columns: `ID`, `tweet`, `label`. The provided loader accepts TSV/CSV and `--text-column`/`--label-column` overrides. The data is not committed or redistributed.

The task is sentiment polarity (negative, neutral, positive). The official split used in this project has 14,172 train and 2,677 development examples.

## Baseline

```powershell
uv venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
uv run --python .venv\Scripts\python.exe python -m hausa_nlp.baseline --train data/train.tsv --dev data/dev.tsv
```

The word-level TF-IDF + class-balanced logistic-regression baseline reached **75.23% accuracy** and **0.7544 macro-F1** on the official development split (seed 42). It reports per-class results, two marker-based slices, and writes misclassified tweets to `artifacts/errors.csv`.

After two epochs of AfriBERTa fine-tuning on GPU, the same 2,677-example split reached **79.45% accuracy** and **0.7950 macro-F1** (seed 42), a +0.0406 macro-F1 gain over the baseline. The English-marker heuristic slices scored 0.7963 macro-F1 (947 tweets) and 0.7929 (1,730 tweets) without those markers; this proxy does not identify language reliably.

## AfriBERTa fine-tuning

AfriBERTa is a pretrained multilingual model that includes Hausa. For a Windows NVIDIA machine, install a matching CUDA build of PyTorch first; then:

```powershell
uv pip install --python .venv\Scripts\python.exe -r requirements-transformer.txt
uv run --python .venv\Scripts\python.exe python -m hausa_nlp.finetune --train data/train.tsv --dev data/dev.tsv --epochs 2 --batch-size 4
```

The default checkpoint is `castorini/afriberta_base`. A full development run saves weights, exact metrics, class-level scores, the marker-based error slices, and misclassified examples in `artifacts/afriberta-hausa/`.

To try the saved model on a single Hausa sentence without training again:

```powershell
uv run --python .venv\Scripts\python.exe python -m hausa_nlp.predict --text "Wannan shiri yana da kyau sosai."
``` The subgroup is a heuristic: it checks a small list of English function words, so it is a diagnostic prompt for human review, not an automatic language label.

Only compare runs made on the same split and report the device, model, epochs, seed, and package versions. Never publish tweet text in a public artifact without checking the dataset terms and privacy rules.

## Current project status

Both model results above were measured on the same official development split using seed 42. The GPU fine-tune used `castorini/afriberta_base`, two epochs, and 14,172 training rows; exact per-class metrics and errors are in `artifacts/afriberta-hausa/metrics.json` and `errors.csv`. Code is MIT. AfriSenti data has its own license and citation requirements.
