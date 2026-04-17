from __future__ import annotations

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MultiLabelBinarizer

from ..config import ASPECT_KEYWORDS


def create_aspect_model() -> Pipeline:
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=16000)),
            (
                "model",
                OneVsRestClassifier(
                    LogisticRegression(max_iter=2000, class_weight="balanced")
                ),
            ),
        ]
    )


def train_aspect_classifier(data: pd.DataFrame) -> tuple[Pipeline, MultiLabelBinarizer, dict]:
    mlb = MultiLabelBinarizer(classes=list(ASPECT_KEYWORDS.keys()))
    y = mlb.fit_transform(data["aspect_labels"])
    X_train, X_test, y_train, y_test = train_test_split(
        data["clean_text"],
        y,
        test_size=0.2,
        random_state=42,
    )

    model = create_aspect_model()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    metrics = {
        "aspect_label_coverage": float((y.sum(axis=1) > 0).mean()),
        "aspect_micro_f1": float(f1_score(y_test, y_pred, average="micro", zero_division=0)),
        "aspect_macro_f1": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
        "aspect_exact_match": float((y_test == y_pred).all(axis=1).mean()),
        "aspect_classification_report": classification_report(
            y_test,
            y_pred,
            target_names=mlb.classes_,
            output_dict=True,
            zero_division=0,
        ),
    }
    return model, mlb, metrics