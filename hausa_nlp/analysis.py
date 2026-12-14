"""Small, explicitly heuristic error slices for Hausa/English code-switching."""

from __future__ import annotations

import re
from typing import Iterable

from sklearn.metrics import accuracy_score, f1_score

# Presence of one of these common English function words is only a proxy for
# code-switching. It is not a language identifier and misses many mixed tweets.
ENGLISH_MARKERS = frozenset(
    "the a an is are was were and but or because if you your we our they them "
    "this that with for from not very good bad happy love hate today now "
    "please thank thanks what how why when so too really more can will "
    "i me my he she it in on at to of have has do did dont can't wont".split()
)


def has_english_marker(text: str) -> bool:
    tokens = re.findall(r"[a-z]+(?:'[a-z]+)?", text.casefold())
    return any(token in ENGLISH_MARKERS for token in tokens)


def summarize_split(gold: Iterable[str], predicted: Iterable[str]) -> dict[str, float | int]:
    gold, predicted = list(gold), list(predicted)
    if not gold:
        return {"rows": 0, "accuracy": 0.0, "macro_f1": 0.0}
    return {
        "rows": len(gold),
        "accuracy": float(accuracy_score(gold, predicted)),
        "macro_f1": float(f1_score(gold, predicted, average="macro", zero_division=0)),
    }
