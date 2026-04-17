from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MultiLabelBinarizer


def predict_aspects(model: Pipeline, mlb: MultiLabelBinarizer, data: pd.DataFrame) -> list[list[str]]:
    predicted_matrix = model.predict(data["clean_text"])
    if hasattr(predicted_matrix, "toarray"):
        predicted_matrix = predicted_matrix.toarray()
    return [list(labels) for labels in mlb.inverse_transform(np.asarray(predicted_matrix))]


def predict_all(model: Pipeline, aspect_model: Pipeline, mlb: MultiLabelBinarizer, data: pd.DataFrame) -> pd.DataFrame:
    predictions = data.copy()
    predictions["pred_label"] = model.predict(predictions["clean_text"])
    predictions["pred_aspects"] = predict_aspects(aspect_model, mlb, predictions)
    return predictions