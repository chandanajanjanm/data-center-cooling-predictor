import json
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.services.prediction_service import load_sample_sequence
from ml.inference.predict import CoolingPredictor


class StubPredictor:
    def __init__(self):
        self.received_sequence = None

    def predict_raw(self, sequence):
        self.received_sequence = sequence
        return {
            "current_inlet_mean": 32.5,
            "persistence": {"30_min": 32.5, "60_min": 32.5},
            "regularized_ann": {"30_min": 32.7, "60_min": 32.9},
        }


class IdentityOffsetScaler:
    def transform(self, values):
        return values + 10

    def inverse_transform(self, values):
        return values - 10


class CapturingModel:
    def __init__(self):
        self.received_sequence = None
        self.received_verbose = None

    def predict(self, sequence, **kwargs):
        self.received_sequence = sequence
        self.received_verbose = kwargs.get("verbose")
        return [[0.2, 0.4]]


class PredictionApiTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_model_info_and_metrics_report_scope_and_actual_scores(self):
        model_info = self.client.get("/model-info")
        metrics = self.client.get("/metrics")

        self.assertEqual(model_info.status_code, 200)
        self.assertEqual(model_info.json()["input"]["time_steps"], 12)
        self.assertIn("does not predict", " ".join(model_info.json()["limitations"]))
        self.assertEqual(metrics.status_code, 200)
        scores = {row["model"]: row for row in metrics.json()["results"]}
        self.assertEqual(scores["Persistence"]["mae_30min"], 0.1578)
        self.assertLess(
            scores["Persistence"]["mae_30min"],
            scores["Regularized Delta ANN"]["mae_30min"],
        )
        self.assertEqual(metrics.json()["overall_best_model"], "Persistence")

    def test_predict_accepts_exactly_twelve_rows_and_returns_both_models(self):
        sequence = [[float(i + j) for j in range(10)] for i in range(12)]
        predictor = StubPredictor()

        with patch(
            "backend.app.api.routes.predictions.get_predictor",
            return_value=predictor,
        ):
            response = self.client.post("/predict", json={"sequence": sequence})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(predictor.received_sequence), 12)
        body = response.json()
        self.assertEqual(body["current_inlet_mean"], 32.5)
        self.assertEqual(body["regularized_ann"]["60_min"], 32.9)
        self.assertIn("does not predict", body["notice"])

    def test_predict_rejects_wrong_sequence_shapes(self):
        short_sequence = [[1.0] * 10 for _ in range(11)]
        wrong_feature_count = [[1.0] * 9 for _ in range(12)]

        self.assertEqual(
            self.client.post("/predict", json={"sequence": short_sequence}).status_code,
            422,
        )
        self.assertEqual(
            self.client.post("/predict", json={"sequence": wrong_feature_count}).status_code,
            422,
        )

    def test_predict_rejects_non_finite_feature_values(self):
        sequence = [[1.0] * 10 for _ in range(12)]
        sequence[0][0] = float("nan")

        self.assertEqual(
            self.client.post(
                "/predict",
                content=json.dumps({"sequence": sequence}, allow_nan=True),
                headers={"Content-Type": "application/json"},
            ).status_code,
            422,
        )

    def test_sample_endpoint_returns_real_ordered_dataset_rows(self):
        sample = load_sample_sequence()

        self.assertEqual(len(sample["sequence"]), 12)
        self.assertEqual(len(sample["feature_order"]), 10)
        self.assertEqual(sample["feature_order"][0], "inlet_mean")
        self.assertLess(sample["timestamp_start"], sample["timestamp_end"])

    def test_raw_inference_scales_features_before_model_prediction(self):
        predictor = CoolingPredictor.__new__(CoolingPredictor)
        predictor.scaler = IdentityOffsetScaler()
        predictor.ann_model = CapturingModel()
        sequence = [[float(i + j) for j in range(10)] for i in range(12)]

        result = predictor.predict_raw(sequence)

        self.assertEqual(predictor.ann_model.received_sequence.shape, (1, 12, 10))
        self.assertEqual(predictor.ann_model.received_sequence[0, 0, 0], 10.0)
        self.assertEqual(predictor.ann_model.received_verbose, 0)
        self.assertEqual(result["current_inlet_mean"], 11.0)
        self.assertEqual(result["regularized_ann"]["30_min"], 11.2)


if __name__ == "__main__":
    unittest.main()