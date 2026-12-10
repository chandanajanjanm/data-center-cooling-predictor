
import numpy as np
import joblib

from keras.models import load_model
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

data = np.load("data/processed/ann_sequences.npz")

X_test = data["X_test"]
y_test = data["y_test"]

scaler = joblib.load("ml/artifacts/feature_scaler.pkl")

model = load_model(
    "ml/artifacts/best_regularized_delta_ann.keras"
)

# Predict temperature changes
predicted_delta = model.predict(X_test, verbose=0)

# Recover current inlet temperature
current_temp = scaler.inverse_transform(
    X_test[:, -1, :]
)[:, 0]

# Convert delta into future temperature
predictions = current_temp[:, None] + predicted_delta

# Persistence baseline
baseline = np.column_stack([
    current_temp,
    current_temp
])

print("\nREGULARIZED DELTA ANN - FINAL TEST")
print("=" * 65)

for i, horizon in enumerate(["30-minute", "60-minute"]):

    print(f"\n{horizon} forecast")

    for name, values in [
        ("Regularized ANN", predictions),
        ("Persistence", baseline)
    ]:

        mae = mean_absolute_error(y_test[:, i], values[:, i])

        rmse = np.sqrt(
            mean_squared_error(y_test[:, i], values[:, i])
        )

        r2 = r2_score(y_test[:, i], values[:, i])

        print(
            f"{name:20} | MAE: {mae:.4f} | "
            f"RMSE: {rmse:.4f} | R2: {r2:.4f}"
        )
