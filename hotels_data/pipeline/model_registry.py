from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MultiLabelBinarizer


def _build_version_tag() -> str:
    return datetime.now(timezone.utc).strftime("v%Y%m%d_%H%M%S")


def save_trained_models(
    output_dir: Path,
    sentiment_model: Pipeline,
    aspect_model: Pipeline,
    mlb: MultiLabelBinarizer,
    metrics: dict,
) -> dict:
    models_root = output_dir / "models"
    version = _build_version_tag()
    version_dir = models_root / version
    version_dir.mkdir(parents=True, exist_ok=True)

    sentiment_path = version_dir / "sentiment_pipeline.joblib"
    aspect_path = version_dir / "aspect_pipeline.joblib"
    sentiment_vectorizer_path = version_dir / "sentiment_vectorizer.joblib"
    aspect_vectorizer_path = version_dir / "aspect_vectorizer.joblib"
    mlb_path = version_dir / "aspect_label_binarizer.joblib"

    joblib.dump(sentiment_model, sentiment_path)
    joblib.dump(aspect_model, aspect_path)
    joblib.dump(sentiment_model.named_steps["tfidf"], sentiment_vectorizer_path)
    joblib.dump(aspect_model.named_steps["tfidf"], aspect_vectorizer_path)
    joblib.dump(mlb, mlb_path)

    metadata = {
        "version": version,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "best_sentiment_model": metrics.get("best_model"),
        "cv_best_sentiment_model": metrics.get("cv_best_model"),
        "files": {
            "sentiment_pipeline": sentiment_path.name,
            "aspect_pipeline": aspect_path.name,
            "sentiment_vectorizer": sentiment_vectorizer_path.name,
            "aspect_vectorizer": aspect_vectorizer_path.name,
            "aspect_label_binarizer": mlb_path.name,
        },
    }
    (version_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=True), encoding="utf-8")
    (models_root / "latest.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=True), encoding="utf-8")

    return {
        "model_version": version,
        "model_dir": str(version_dir),
        "latest_metadata": str(models_root / "latest.json"),
    }