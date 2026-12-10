import numpy as np
from sklearn.ensemble import IsolationForest

from backend.app.config import FEATURES

CONTAMINATION = 0.01
RANDOM_STATE = 42
N_ESTIMATORS = 200


def validate_feature_matrix(values: np.ndarray) -> np.ndarray:
    matrix = np.asarray(values, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[1] != len(FEATURES):
        raise ValueError(f"Feature matrix must have shape (samples, {len(FEATURES)})")
    if matrix.shape[0] == 0:
        raise ValueError("Feature matrix must contain at least one observation")
    if not np.isfinite(matrix).all():
        raise ValueError("Feature matrix must contain only finite values")
    return matrix


def fit_isolation_forest(
    training_features: np.ndarray,
    *,
    contamination: float = CONTAMINATION,
    random_state: int = RANDOM_STATE,
    n_estimators: int = N_ESTIMATORS,
) -> IsolationForest:
    if not 0 < contamination <= 0.5:
        raise ValueError("contamination must be greater than 0 and at most 0.5")
    features = validate_feature_matrix(training_features)
    detector = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        random_state=random_state,
        n_jobs=-1,
    )
    detector.fit(features)
    return detector


def score_features(
    detector: IsolationForest,
    values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    features = validate_feature_matrix(values)
    anomaly_scores = -detector.score_samples(features)
    unusual = detector.predict(features) == -1
    return anomaly_scores, unusual


def summarize_scores(
    detector: IsolationForest,
    values: np.ndarray,
) -> dict[str, int | float]:
    anomaly_scores, unusual = score_features(detector, values)
    return {
        "samples": int(len(anomaly_scores)),
        "unusual_count": int(unusual.sum()),
        "unusual_percentage": float(unusual.mean() * 100),
        "score_min": float(anomaly_scores.min()),
        "score_mean": float(anomaly_scores.mean()),
        "score_median": float(np.median(anomaly_scores)),
        "score_p95": float(np.percentile(anomaly_scores, 95)),
        "score_max": float(anomaly_scores.max()),
    }
