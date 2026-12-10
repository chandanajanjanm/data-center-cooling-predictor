import json
from functools import lru_cache

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from backend.app.config import (
    ANOMALY_EVALUATION_PATH,
    ANOMALY_MODEL_PATH,
    FEATURES,
    SEQUENCE_DATASET_PATH,
)
from ml.inference.predict import SCALER_PATH
from ml.models.anomaly_detector import score_features


@lru_cache(maxsize=1)
def get_anomaly_components() -> tuple[IsolationForest, StandardScaler]:
    detector = joblib.load(ANOMALY_MODEL_PATH)
    if not isinstance(detector, IsolationForest):
        raise ValueError("Saved anomaly artifact is not an IsolationForest model")
    scaler = joblib.load(SCALER_PATH)
    return detector, scaler


def analyze_features(values: list[float]) -> dict:
    detector, scaler = get_anomaly_components()
    raw_features = np.asarray(values, dtype=np.float32).reshape(1, -1)
    scaled_features = scaler.transform(raw_features)
    scores, unusual = score_features(detector, scaled_features)
    score = float(scores[0])
    is_unusual = bool(unusual[0])
    return {
        "anomaly_score": score,
        "threshold": float(-detector.offset_),
        "is_unusual": is_unusual,
        "classification": "unusual" if is_unusual else "normal",
        "feature_values": {
            name: float(value) for name, value in zip(FEATURES, values)
        },
        "score_definition": (
            "Negative Isolation Forest score_samples; higher values indicate "
            "more statistically isolated patterns. This is not a probability."
        ),
        "explanation": (
            "Statistical anomaly detection only. An unusual result is not a "
            "confirmed cooling failure or safety alert."
        ),
    }


def load_evaluation_summary() -> dict:
    with ANOMALY_EVALUATION_PATH.open("r", encoding="utf-8") as evaluation_file:
        return json.load(evaluation_file)


@lru_cache(maxsize=1)
def _load_test_history() -> tuple[float, list[dict]]:
    detector, scaler = get_anomaly_components()
    with np.load(SEQUENCE_DATASET_PATH) as dataset:
        scaled_features = dataset["X_test"][:, -1, :].copy()
        timestamps = dataset["test_timestamps"].copy()

    raw_features = scaler.inverse_transform(scaled_features)
    scores, unusual = score_features(detector, scaled_features)
    observations = []
    for timestamp, score, is_unusual, row in zip(
        timestamps, scores, unusual, raw_features
    ):
        observations.append(
            {
                "timestamp": np.datetime_as_string(timestamp, unit="s").replace(
                    "T", " "
                ),
                "anomaly_score": float(score),
                "is_unusual": bool(is_unusual),
                "feature_values": {
                    name: float(value) for name, value in zip(FEATURES, row)
                },
            }
        )
    return float(-detector.offset_), observations


def load_anomaly_history(limit: int) -> dict:
    threshold, observations = _load_test_history()
    return {
        "threshold": threshold,
        "split": "test",
        "observations": observations[-limit:],
        "explanation": (
            "Observed values come from the chronological held-out test period. "
            "Anomaly flags are statistical and do not indicate confirmed failures."
        ),
    }
