from collections import Counter
from pathlib import Path
import json

import numpy as np
import pandas as pd

from .schemas import PipelineArtifacts


def build_hotel_summary(predictions: pd.DataFrame) -> pd.DataFrame:
    hotel_rows = []
    for (hotel_id, hotel_name), group in predictions.groupby(["hotel_id", "hotel_name"], dropna=False):
        aspect_counts = Counter(aspect for aspects in group["pred_aspects"] for aspect in aspects)
        label_counts = group["pred_label"].value_counts().to_dict()
        hotel_rows.append(
            {
                "hotel_id": hotel_id,
                "hotel_name": hotel_name,
                "review_count": int(len(group)),
                "avg_review_score": float(group["reviewScore"].dropna().astype(float).mean()) if group["reviewScore"].notna().any() else np.nan,
                "pred_positive": int(label_counts.get("positive", 0)),
                "pred_neutral": int(label_counts.get("neutral", 0)),
                "pred_negative": int(label_counts.get("negative", 0)),
                "top_aspects": ", ".join([name for name, _ in aspect_counts.most_common(5)]),
            }
        )
    return pd.DataFrame(hotel_rows).sort_values(["review_count", "hotel_name"], ascending=[False, True]).reset_index(drop=True)


def save_outputs(output_dir: Path, artifacts: PipelineArtifacts) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts.reviews.to_csv(output_dir / "reviews_cleaned.csv", index=False)
    artifacts.predictions.to_csv(output_dir / "review_predictions.csv", index=False)
    artifacts.summary.to_csv(output_dir / "hotel_summary.csv", index=False)
    (output_dir / "metrics.json").write_text(json.dumps(artifacts.metrics, indent=2, ensure_ascii=True), encoding="utf-8")