from __future__ import annotations

import pandas as pd

from ..config import ASPECT_KEYWORDS
from .text import normalize_text


def detect_aspects(text: str) -> list[str]:
    text_lower = f" {normalize_text(text)} "
    detected = []
    for aspect, keywords in ASPECT_KEYWORDS.items():
        if any(f" {keyword.lower()} " in text_lower for keyword in keywords):
            detected.append(aspect)
    return detected


def build_aspect_labels(reviews: pd.DataFrame) -> pd.DataFrame:
    labeled = reviews.copy()
    labeled["aspect_labels"] = labeled["raw_text"].map(detect_aspects)
    return labeled