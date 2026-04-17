from pathlib import Path

from .config import DATA_DIR
from .data.annotation import create_aspect_annotation_template
from .data.dataset import build_dataset
from .data.loader import load_reviews
from .inference.predict import predict_all
from .model_registry import save_trained_models
from .reporting import build_hotel_summary, save_outputs
from .schemas import PipelineArtifacts
from .training.aspect import train_aspect_classifier
from .training.sentiment import train_and_evaluate


def run_pipeline(output_dir: Path) -> PipelineArtifacts:
    reviews = load_reviews(DATA_DIR)
    if reviews.empty:
        raise RuntimeError(f"No review files found in {DATA_DIR}")

    dataset = build_dataset(reviews)
    if dataset.empty:
        raise RuntimeError("Review dataset is empty after preprocessing")

    _, sentiment_model, sentiment_metrics = train_and_evaluate(dataset)
    aspect_model, mlb, aspect_metrics = train_aspect_classifier(dataset)
    predictions = predict_all(sentiment_model, aspect_model, mlb, dataset)
    summary = build_hotel_summary(predictions)
    model_artifacts = save_trained_models(output_dir, sentiment_model, aspect_model, mlb, sentiment_metrics)
    annotation_path = create_aspect_annotation_template(
        predictions=predictions,
        output_dir=output_dir / "annotations",
        sample_size=400,
        random_state=42,
    )

    metrics = {
        **sentiment_metrics,
        **aspect_metrics,
        "model_artifacts": model_artifacts,
        "annotation_template_path": str(annotation_path),
    }

    artifacts = PipelineArtifacts(
        reviews=dataset,
        predictions=predictions,
        summary=summary,
        metrics=metrics,
    )
    save_outputs(output_dir, artifacts)
    return artifacts