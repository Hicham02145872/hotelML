from __future__ import annotations

import re

import numpy as np

from ..config import STOPWORDS


def normalize_text(value: object) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    text = str(value).lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[^\w\sà-ÿ]+", " ", text)
    text = re.sub(r"_+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize_and_filter(text: str) -> list[str]:
    tokens = re.findall(r"[a-zà-ÿ0-9']+", text.lower())
    return [token for token in tokens if token not in STOPWORDS and len(token) > 1]


def preprocess_text(text: object) -> str:
    cleaned = normalize_text(text)
    return " ".join(tokenize_and_filter(cleaned))