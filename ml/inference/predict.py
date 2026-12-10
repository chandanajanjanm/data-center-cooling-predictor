
from pathlib import Path

import numpy as np
import joblib

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCALER_PATH = PROJECT_ROOT / "ml" / "artifacts" / "feature_scaler.pkl"
MODEL_PATH = PROJECT_ROOT / "ml" / "artifacts" / "best_regularized_delta_ann.keras"

FEATURES = (
    "inlet_mean",
    "inlet_std",
    "inlet_min",
    "inlet_max",
    "outlet_mean",
    "outlet_std",
    "power_mean",
    "power_std",
    "power_min",
    "power_max",
)


class CoolingPredictor:
    def __init__(self):
        from keras.models import load_model

        self.scaler = joblib.load(SCALER_PATH)
        self.ann_model = load_model(MODEL_PATH)

    def predict(self, sequence):
        sequence = np.asarray(sequence, dtype=np.float32)
        if sequence.shape != (12, 10):
            raise ValueError("Input must have shape (12, 10)")

        current_features = self.scaler.inverse_transform(sequence[-1:, :])
        current_temperature = float(current_features[0, 0])
        persistence_30 = current_temperature
        persistence_60 = current_temperature

        predicted_delta = self.ann_model.predict(sequence[np.newaxis, :, :], verbose=0)[0]

        ann_30 = current_temperature + float(predicted_delta[0])
        ann_60 = current_temperature + float(predicted_delta[1])

        return {
            "current_inlet_mean": current_temperature,
            "persistence": {
                "30_min": persistence_30,
                "60_min": persistence_60
            },
            "regularized_ann": {
                "30_min": ann_30,
                "60_min": ann_60
            }
        }

    def predict_raw(self, sequence):
        """Predict from unscaled feature values in the training feature order."""
        sequence = np.asarray(sequence, dtype=np.float32)
        if sequence.shape != (12, len(FEATURES)):
            raise ValueError("Input must have shape (12, 10)")

        scaled_sequence = self.scaler.transform(sequence).astype(np.float32)
        return self.predict(scaled_sequence)
