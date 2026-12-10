
import numpy as np
import joblib
from keras.models import load_model
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load untouched test data
data = np.load("data/processed/ann_sequences.npz")
X_test = data["X_test"]
y_test = data["y_test"]

# Load model and scaler
model = load_model("ml/artifacts/best_delta_ann_model.keras")
scaler = joblib.load("ml/artifacts/feature_scaler.pkl")

# Predict temperature changes
predicted_delta = model.predict(X_test, verbose=0)

# Recover current inlet temperature
current_temp = scaler.inverse_transform(
    X_test[:, -1, :]
)[:, 0]

# Convert delta predictions to temperatures
delta_predictions = current_temp[:, None] + predicted_delta

# Persistence baseline
baseline_predictions = np.column_stack([
    current_temp,
    current_temp
])

print("\nFINAL TEST: DELTA ANN VS PERSISTENCE")
print("=" * 60)

for i, horizon in enumerate(["30-minute", "60-minute"]):
    print(f"\n{horizon} forecast")

    for name, predictions in [
        ("Delta ANN", delta_predictions),
        ("Persistence", baseline_predictions)
    ]:
        mae = mean_absolute_error(y_test[:, i], predictions[:, i])
        rmse = np.sqrt(mean_squared_error(y_test[:, i], predictions[:, i]))
        r2 = r2_score(y_test[:, i], predictions[:, i])

        print(
            f"{name:12} | MAE: {mae:.4f} | "
            f"RMSE: {rmse:.4f} | R2: {r2:.4f}"
        )
