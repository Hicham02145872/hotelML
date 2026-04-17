from __future__ import annotations

from pathlib import Path

import pandas as pd


def create_aspect_annotation_template(
    predictions: pd.DataFrame,
    output_dir: Path,
    sample_size: int = 400,
    random_state: int = 42,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    sample_size = min(sample_size, len(predictions))

    sample = predictions.sample(n=sample_size, random_state=random_state).copy()
    sample["pseudo_aspects"] = sample["aspect_labels"].map(lambda values: ", ".join(values) if isinstance(values, list) else "")
    sample["pred_aspects_text"] = sample["pred_aspects"].map(lambda values: ", ".join(values) if isinstance(values, list) else "")
    sample["manual_aspects"] = ""
    sample["annotation_notes"] = ""
    sample["is_review_clear"] = ""

    preferred_cols = [
        "reviewUrl",
        "hotel_id",
        "hotel_name",
        "reviewScore",
        "raw_text",
        "pseudo_aspects",
        "pred_aspects_text",
        "manual_aspects",
        "is_review_clear",
        "annotation_notes",
    ]
    available_cols = [col for col in preferred_cols if col in sample.columns]
    sample = sample[available_cols]

    annotation_path = output_dir / "aspect_ground_truth_template.csv"
    sample.to_csv(annotation_path, index=False)
    return annotation_path