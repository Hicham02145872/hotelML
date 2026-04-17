from dataclasses import dataclass

import pandas as pd


@dataclass
class PipelineArtifacts:
    reviews: pd.DataFrame
    predictions: pd.DataFrame
    summary: pd.DataFrame
    metrics: dict