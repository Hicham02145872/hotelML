from __future__ import annotations

import numpy as np
import pandas as pd

from ..features.aspects import build_aspect_labels
from ..features.text import preprocess_text


def combine_review_text(row: pd.Series) -> str:
    parts = [row.get("title"), row.get("positiveText"), row.get("negativeText")]
    combined = " ".join(part for part in parts if isinstance(part, str) and part.strip())
    return combined.strip()


def sentiment_label(score: object) -> str | None:
    if score is None or (isinstance(score, float) and np.isnan(score)):
        return None
    try:
        value = float(score)
    except (TypeError, ValueError):
        return None
    if value >= 8:
        return "positive"
    if value <= 5:
        return "negative"
    return "neutral"


def build_dataset(reviews: pd.DataFrame) -> pd.DataFrame:
    data = reviews.copy()
    data["raw_text"] = data.apply(combine_review_text, axis=1)
    data["clean_text"] = data["raw_text"].map(preprocess_text)
    data["label"] = data["reviewScore"].map(sentiment_label)
    data = build_aspect_labels(data)
    data = data.dropna(subset=["label"])
    data = data[data["clean_text"].str.len() > 0].reset_index(drop=True)
    return data