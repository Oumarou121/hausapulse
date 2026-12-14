from __future__ import annotations

import pandas as pd


def load_split(path: str, text_column: str = "tweet", label_column: str = "label") -> tuple[list[str], list[str]]:
    frame = pd.read_csv(path, sep=None, engine="python")
    missing = {text_column, label_column} - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns {sorted(missing)} in {path}; available: {list(frame.columns)}")
    clean = frame[[text_column, label_column]].dropna()
    return clean[text_column].astype(str).tolist(), clean[label_column].astype(str).str.strip().str.lower().tolist()
