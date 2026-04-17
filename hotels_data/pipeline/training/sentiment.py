from __future__ import annotations

from collections import Counter

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


def create_models() -> dict[str, Pipeline]:
    return {
        "logistic_regression": Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=12000)),
                ("model", LogisticRegression(max_iter=2000, class_weight="balanced")),
            ]
        ),
        "naive_bayes": Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=12000)),
                ("model", MultinomialNB()),
            ]
        ),
    }


def train_and_evaluate(data: pd.DataFrame) -> tuple[str, Pipeline, dict]:
    class_counts = Counter(data["label"])
    min_class_count = min(class_counts.values()) if class_counts else 0
    cv_splits = max(2, min(5, min_class_count)) if min_class_count >= 2 else 2
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=42)

    cv_results: dict[str, dict] = {}
    for name, model in create_models().items():
        cv_score = cross_validate(
            model,
            data["clean_text"],
            data["label"],
            cv=cv,
            scoring={
                "f1_weighted": "f1_weighted",
                "f1_macro": "f1_macro",
                "accuracy": "accuracy",
            },
            n_jobs=None,
        )
        cv_results[name] = {
            "f1_weighted_mean": float(cv_score["test_f1_weighted"].mean()),
            "f1_weighted_std": float(cv_score["test_f1_weighted"].std()),
            "f1_macro_mean": float(cv_score["test_f1_macro"].mean()),
            "accuracy_mean": float(cv_score["test_accuracy"].mean()),
            "cv_splits": int(cv_splits),
        }

    cv_best_model = max(cv_results.items(), key=lambda item: item[1]["f1_weighted_mean"])[0]

    X_train, X_test, y_train, y_test = train_test_split(
        data["clean_text"],
        data["label"],
        test_size=0.2,
        random_state=42,
        stratify=data["label"],
    )

    scored_models = []
    for name, model in create_models().items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        scored_models.append(
            (
                name,
                f1_score(y_test, predictions, average="weighted"),
                model,
                predictions,
            )
        )

    scored_models.sort(key=lambda item: item[1], reverse=True)
    best_name, best_f1, best_model, best_predictions = scored_models[0]

    robust_oof_predictions = cross_val_predict(
        create_models()[cv_best_model],
        data["clean_text"],
        data["label"],
        cv=cv,
        method="predict",
    )

    oof_report = classification_report(data["label"], robust_oof_predictions, output_dict=True)
    oof_confusion = confusion_matrix(data["label"], robust_oof_predictions).tolist()

    holdout_report = classification_report(y_test, best_predictions, output_dict=True)

    metrics = {
        "best_model": best_name,
        "cv_best_model": cv_best_model,
        "cv_results": cv_results,
        "validation_f1_weighted": float(best_f1),
        "accuracy": float(accuracy_score(y_test, best_predictions)),
        "f1_macro": float(f1_score(y_test, best_predictions, average="macro")),
        "confusion_matrix": confusion_matrix(y_test, best_predictions).tolist(),
        "classification_report": holdout_report,
        "oof_classification_report": oof_report,
        "oof_confusion_matrix": oof_confusion,
        "neutral_metrics": holdout_report.get("neutral", {}),
        "positive_metrics": holdout_report.get("positive", {}),
        "negative_metrics": holdout_report.get("negative", {}),
        "class_distribution": dict(Counter(data["label"])),
        "sample_size": int(len(data)),
    }
    return best_name, best_model, metrics