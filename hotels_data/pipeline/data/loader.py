from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def load_reviews(data_dir: Path) -> pd.DataFrame:
    records: list[dict] = []
    for json_path in sorted(data_dir.glob("*_rev.json")):
        try:
            payload = json.loads(json_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if not isinstance(payload, list):
            continue
        for item in payload:
            if isinstance(item, dict):
                row = dict(item)
                row["source_file"] = json_path.name
                records.append(row)

    frame = pd.DataFrame(records)
    if frame.empty:
        return frame

    for column in ["positiveText", "negativeText", "title", "hotel_name", "reviewUrl", "lang", "guest_type"]:
        if column not in frame.columns:
            frame[column] = None
    return frame