
import numpy as np
from ml.inference.predict import CoolingPredictor

# Load validation sequence
data = np.load("data/processed/ann_sequences.npz")
sample_sequence = data["X_val"][0]

# Initialize predictor
predictor = CoolingPredictor()

# Generate predictions
results = predictor.predict(sample_sequence)

print("\nCOOLING TEMPERATURE PREDICTION")
print("=" * 45)

print("Current inlet mean:", round(results["current_inlet_mean"], 4), "°C")

print("\nPERSISTENCE PREDICTIONS")
print("30 minutes:", round(results["persistence"]["30_min"], 4), "°C")
print("60 minutes:", round(results["persistence"]["60_min"], 4), "°C")

print("\nREGULARIZED ANN PREDICTIONS")
print("30 minutes:", round(results["regularized_ann"]["30_min"], 4), "°C")
print("60 minutes:", round(results["regularized_ann"]["60_min"], 4), "°C")

print("\nInference test completed successfully.")
