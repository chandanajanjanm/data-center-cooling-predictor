
import numpy as np
import joblib
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from ml.models.ann_model import build_ann_model
from keras.models import load_model

# Load validation data
data = np.load("data/processed/ann_sequences.npz")
X_val = data["X_val"]
y_val = data["y_val"]

# Load trained ANN
model = load_model("ml/artifacts/best_ann_model.keras")
ann_predictions = model.predict(X_val, verbose=0)

# Load scaler and recover current inlet mean
scaler = joblib.load("ml/artifacts/feature_scaler.pkl")

last_step_scaled = X_val[:, -1, :]
last_step_original = scaler.inverse_transform(last_step_scaled)

current_inlet_mean = last_step_original[:, 0]

# Persistence predicts current temperature
baseline_predictions = np.column_stack([
    current_inlet_mean,
    current_inlet_mean
])

print("\nVALIDATION: ANN VS PERSISTENCE BASELINE")
print("=" * 50)

for i, horizon in enumerate(["30-minute", "60-minute"]):
    print(f"\n{horizon} forecast")

    ann_mae = mean_absolute_error(y_val[:, i], ann_predictions[:, i])
    ann_rmse = np.sqrt(mean_squared_error(y_val[:, i], ann_predictions[:, i]))
    ann_r2 = r2_score(y_val[:, i], ann_predictions[:, i])

    base_mae = mean_absolute_error(y_val[:, i], baseline_predictions[:, i])
    base_rmse = np.sqrt(mean_squared_error(y_val[:, i], baseline_predictions[:, i]))
    base_r2 = r2_score(y_val[:, i], baseline_predictions[:, i])

    print(f"ANN         | MAE: {ann_mae:.4f} | RMSE: {ann_rmse:.4f} | R2: {ann_r2:.4f}")
    print(f"Persistence | MAE: {base_mae:.4f} | RMSE: {base_rmse:.4f} | R2: {base_r2:.4f}")
