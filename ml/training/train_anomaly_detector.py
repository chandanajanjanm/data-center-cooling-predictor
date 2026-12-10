import json

import joblib
import numpy as np

from backend.app.config import (
    ANOMALY_EVALUATION_PATH,
    ANOMALY_MODEL_PATH,
    FEATURES,
    PROJECT_ROOT,
    SEQUENCE_DATASET_PATH,
)
from ml.models.anomaly_detector import (
    CONTAMINATION,
    N_ESTIMATORS,
    RANDOM_STATE,
    fit_isolation_forest,
    score_features,
    summarize_scores,
)
from ml.inference.predict import SCALER_PATH


def _format_timestamp(value: np.datetime64) -> str:
    return np.datetime_as_string(value, unit="s").replace("T", " ")


def train_and_evaluate() -> dict:
    with np.load(SEQUENCE_DATASET_PATH) as dataset:
        train_features = dataset["X_train"][:, -1, :].copy()
        validation_features = dataset["X_val"][:, -1, :].copy()
        test_features = dataset["X_test"][:, -1, :].copy()
        test_timestamps = dataset["test_timestamps"].copy()

    detector = fit_isolation_forest(
        train_features,
        contamination=CONTAMINATION,
        random_state=RANDOM_STATE,
        n_estimators=N_ESTIMATORS,
    )

    split_statistics = {
        "train": summarize_scores(detector, train_features),
        "validation": summarize_scores(detector, validation_features),
        "test": summarize_scores(detector, test_features),
    }

    test_scores, test_unusual = score_features(detector, test_features)
    scaler = joblib.load(SCALER_PATH)
    test_raw_features = scaler.inverse_transform(test_features)
    flagged_indices = np.flatnonzero(test_unusual)
    top_indices = flagged_indices[
        np.argsort(test_scores[flagged_indices])[::-1][:10]
    ]
    unusual_test_observations = [
        {
            "timestamp": _format_timestamp(test_timestamps[index]),
            "anomaly_score": float(test_scores[index]),
            "feature_values": {
                name: float(value)
                for name, value in zip(FEATURES, test_raw_features[index])
            },
        }
        for index in top_indices
    ]

    evaluation = {
        "method": "Isolation Forest",
        "score_definition": (
            "Anomaly score is negative sklearn score_samples; higher values "
            "indicate more isolated patterns. It is not a probability."
        ),
        "threshold": float(-detector.offset_),
        "contamination": CONTAMINATION,
        "threshold_selection": (
            "The detector's contamination parameter sets the decision cutoff "
            "from training-period scores only. It is a review-rate choice, not "
            "a validated thermal safety or failure threshold."
        ),
        "random_state": RANDOM_STATE,
        "n_estimators": N_ESTIMATORS,
        "training_observations": int(len(train_features)),
        "features": list(FEATURES),
        "preprocessing": (
            "Existing StandardScaler fitted on training data only; no scaler "
            "was refitted for anomaly detection."
        ),
        "splits": split_statistics,
        "most_unusual_test_observations": unusual_test_observations,
        "limitations": [
            "No labeled cooling-failure or validated anomaly labels are available.",
            "Unusual observations are statistical patterns, not confirmed failures.",
            "The contamination choice is not calibrated to operator capacity or safety.",
        ],
    }

    ANOMALY_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(detector, ANOMALY_MODEL_PATH)
    ANOMALY_EVALUATION_PATH.write_text(
        json.dumps(evaluation, indent=2),
        encoding="utf-8",
    )
    return evaluation


def main() -> None:
    evaluation = train_and_evaluate()
    print("ISOLATION FOREST ANOMALY EVALUATION")
    print(f"Model: {ANOMALY_MODEL_PATH.relative_to(PROJECT_ROOT)}")
    print(f"Training observations: {evaluation['training_observations']:,}")
    print(f"Training-derived anomaly score threshold: {evaluation['threshold']:.6f}")
    print(f"Contamination: {evaluation['contamination']:.2%}")
    for split_name, stats in evaluation["splits"].items():
        print(
            f"{split_name.title():10} | "
            f"samples={stats['samples']:,} | "
            f"unusual={stats['unusual_count']:,} "
            f"({stats['unusual_percentage']:.3f}%) | "
            f"score median={stats['score_median']:.6f} "
            f"p95={stats['score_p95']:.6f}"
        )

    print("\nMost unusual flagged held-out test observations:")
    for observation in evaluation["most_unusual_test_observations"]:
        values = observation["feature_values"]
        print(
            f"{observation['timestamp']} | "
            f"score={observation['anomaly_score']:.6f} | "
            f"inlet_mean={values['inlet_mean']:.3f}°C | "
            f"inlet_min={values['inlet_min']:.3f}°C | "
            f"inlet_max={values['inlet_max']:.3f}°C | "
            f"power_mean={values['power_mean']:.3f} | "
            f"power_max={values['power_max']:.3f}"
        )
    print(f"\nEvaluation saved to {ANOMALY_EVALUATION_PATH.relative_to(PROJECT_ROOT)}")
    print("Unusual observations are not confirmed cooling failures.")


if __name__ == "__main__":
    main()
