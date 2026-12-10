import csv
from collections import deque
from functools import lru_cache

from backend.app.config import FEATURES, MODELING_DATASET_PATH, SEQUENCE_LENGTH
from ml.inference.predict import CoolingPredictor


@lru_cache(maxsize=1)
def get_predictor() -> CoolingPredictor:
    return CoolingPredictor()


def load_sample_sequence() -> dict:
    recent_rows = deque(maxlen=SEQUENCE_LENGTH)

    with MODELING_DATASET_PATH.open("r", newline="", encoding="utf-8") as dataset:
        reader = csv.DictReader(dataset)
        missing_features = set(FEATURES).difference(reader.fieldnames or ())
        if missing_features:
            raise ValueError(
                "Modeling dataset is missing required features: "
                + ", ".join(sorted(missing_features))
            )

        for row in reader:
            recent_rows.append(row)

    if len(recent_rows) != SEQUENCE_LENGTH:
        raise ValueError(
            f"Modeling dataset must contain at least {SEQUENCE_LENGTH} rows"
        )

    timestamps = [row["timestamp"] for row in recent_rows]
    sequence = [
        [float(row[feature]) for feature in FEATURES]
        for row in recent_rows
    ]

    return {
        "feature_order": list(FEATURES),
        "sequence": sequence,
        "timestamp_start": timestamps[0],
        "timestamp_end": timestamps[-1],
        "source": "latest 12 rows in data/processed/modeling_dataset.csv",
    }