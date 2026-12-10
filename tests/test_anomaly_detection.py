import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
from fastapi.testclient import TestClient
from sklearn.ensemble import IsolationForest

from backend.app.config import ANOMALY_MODEL_PATH, FEATURES, SEQUENCE_DATASET_PATH
from backend.app.main import app
from backend.app.services.anomaly_service import get_anomaly_components
from ml.training import train_anomaly_detector
from ml.models.anomaly_detector import (
    score_features,
    validate_feature_matrix,
)


class AnomalyDetectionTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_saved_model_loads_for_inference(self):
        get_anomaly_components.cache_clear()
        detector, scaler = get_anomaly_components()

        self.assertIsInstance(detector, IsolationForest)
        self.assertTrue(hasattr(scaler, "transform"))
        self.assertTrue(ANOMALY_MODEL_PATH.is_file())

    def test_feature_matrix_rejects_wrong_dimensions_and_non_finite_values(self):
        with self.assertRaisesRegex(ValueError, "shape"):
            validate_feature_matrix(np.ones((3, len(FEATURES) - 1)))

        invalid = np.ones((1, len(FEATURES)))
        invalid[0, 0] = np.inf
        with self.assertRaisesRegex(ValueError, "finite"):
            validate_feature_matrix(invalid)

        self.assertEqual(
            self.client.post(
                "/anomaly/analyze",
                json={"features": [1] * 9},
            ).status_code,
            422,
        )
        invalid_json = json.dumps(
            {"features": [1.0] * 9 + [float("nan")]},
            allow_nan=True,
        )
        self.assertEqual(
            self.client.post(
                "/anomaly/analyze",
                content=invalid_json,
                headers={"Content-Type": "application/json"},
            ).status_code,
            422,
        )

    def test_scoring_and_api_response_use_the_saved_detector(self):
        with np.load(SEQUENCE_DATASET_PATH) as dataset:
            scaled_test_features = dataset["X_test"][:, -1, :].copy()

        detector, _ = get_anomaly_components()
        scores, unusual = score_features(detector, scaled_test_features[:20])
        self.assertEqual(scores.shape, (20,))
        self.assertEqual(unusual.shape, (20,))
        self.assertTrue(np.isfinite(scores).all())

        with np.load(SEQUENCE_DATASET_PATH) as dataset:
            sample_scaled = dataset["X_test"][-1, -1, :].copy()
        _, scaler = get_anomaly_components()
        raw_sample = scaler.inverse_transform(sample_scaled.reshape(1, -1))[0].tolist()
        response = self.client.post(
            "/anomaly/analyze",
            json={"features": raw_sample},
        )

        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertIn(result["classification"], {"normal", "unusual"})
        self.assertEqual(result["is_unusual"], result["classification"] == "unusual")
        self.assertEqual(len(result["feature_values"]), len(FEATURES))
        self.assertGreaterEqual(result["anomaly_score"], 0)
        self.assertIn("not a probability", result["score_definition"])
        self.assertIn("not a confirmed", result["explanation"])

    def test_evaluation_summary_and_history_are_actual_test_results(self):
        summary_response = self.client.get("/anomaly/summary")
        history_response = self.client.get("/anomaly/history?limit=5")

        self.assertEqual(summary_response.status_code, 200)
        summary = summary_response.json()
        self.assertEqual(summary["splits"]["train"]["samples"], 35385)
        self.assertEqual(summary["splits"]["validation"]["samples"], 7574)
        self.assertEqual(summary["splits"]["test"]["samples"], 7575)
        self.assertEqual(summary["splits"]["test"]["unusual_count"], 99)
        self.assertEqual(history_response.status_code, 200)
        history = history_response.json()
        self.assertEqual(history["split"], "test")
        self.assertEqual(len(history["observations"]), 5)
        self.assertLess(
            history["observations"][0]["timestamp"],
            history["observations"][-1]["timestamp"],
        )

    def test_training_is_reproducible_and_holdout_splits_do_not_leak(self):
        with np.load(SEQUENCE_DATASET_PATH) as dataset:
            train_rows = dataset["X_train"][:240, :, :].copy()
            validation_rows = dataset["X_val"][:80, :, :].copy()
            test_rows = dataset["X_test"][:80, :, :].copy()

        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            first_dataset = temp_root / "first.npz"
            second_dataset = temp_root / "second.npz"
            first_model = temp_root / "first.pkl"
            second_model = temp_root / "second.pkl"
            timestamps = np.arange(
                len(test_rows),
                dtype="timedelta64[m]",
            ) + np.datetime64("2019-01-01T00:00")

            def save_dataset(path, holdout_rows):
                np.savez_compressed(
                    path,
                    X_train=train_rows,
                    X_val=validation_rows,
                    X_test=holdout_rows,
                    test_timestamps=timestamps,
                )

            save_dataset(first_dataset, test_rows)
            save_dataset(second_dataset, test_rows * 1000)
            original_fit = train_anomaly_detector.fit_isolation_forest

            def run_training(dataset_path, model_path, evaluation_path):
                with (
                    patch.object(
                        train_anomaly_detector,
                        "SEQUENCE_DATASET_PATH",
                        dataset_path,
                    ),
                    patch.object(
                        train_anomaly_detector,
                        "ANOMALY_MODEL_PATH",
                        model_path,
                    ),
                    patch.object(
                        train_anomaly_detector,
                        "ANOMALY_EVALUATION_PATH",
                        evaluation_path,
                    ),
                    patch.object(train_anomaly_detector, "N_ESTIMATORS", 20),
                    patch.object(
                        train_anomaly_detector,
                        "fit_isolation_forest",
                        wraps=original_fit,
                    ) as fit_spy,
                ):
                    train_anomaly_detector.train_and_evaluate()
                    np.testing.assert_array_equal(
                        fit_spy.call_args.args[0],
                        train_rows[:, -1, :],
                    )
                return joblib.load(model_path)

            first_detector = run_training(
                first_dataset,
                first_model,
                temp_root / "first.json",
            )
            second_detector = run_training(
                second_dataset,
                second_model,
                temp_root / "second.json",
            )

        probe = train_rows[:50, -1, :]
        np.testing.assert_array_equal(
            first_detector.score_samples(probe),
            second_detector.score_samples(probe),
        )
        self.assertEqual(first_detector.offset_, second_detector.offset_)


if __name__ == "__main__":
    unittest.main()
