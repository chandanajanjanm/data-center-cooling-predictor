
import numpy as np
import joblib

from keras.models import load_model
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load validation data
data = np.load("data/processed/ann_sequences.npz")
X_val = data["X_val"]
y_val = data["y_val"]

# Load scaler
scaler = joblib.load("ml/artifacts/feature_scaler.pkl")

# Recover current temperature
current_temp = scaler.inverse_transform(
    X_val[:, -1, :]
)[:, 0]

# Persistence baseline
persistence = np.column_stack([
    current_temp,
    current_temp
])

# Load original ANN
original_model = load_model("ml/artifacts/best_ann_model.keras")
original_predictions = original_model.predict(X_val, verbose=0)

# Load Delta ANN
delta_model = load_model("ml/artifacts/best_delta_ann_model.keras")
delta_predictions = (
    current_temp[:, None]
    + delta_model.predict(X_val, verbose=0)
)

# Load Regularized Delta ANN
regularized_model = load_model(
    "ml/artifacts/best_regularized_delta_ann.keras"
)
regularized_predictions = (
    current_temp[:, None]
    + regularized_model.predict(X_val, verbose=0)
)

models = {
    "Original ANN": original_predictions,
    "Delta ANN": delta_predictions,
    "Regularized Delta ANN": regularized_predictions,
    "Persistence": persistence
}

print("\nVALIDATION MODEL COMPARISON")
print("=" * 85)

for i, horizon in enumerate(["30-minute", "60-minute"]):
    print(f"\n{horizon} forecast")
    print("-" * 85)

    for name, predictions in models.items():
        mae = mean_absolute_error(y_val[:, i], predictions[:, i])
        rmse = np.sqrt(
            mean_squared_error(y_val[:, i], predictions[:, i])
        )
        r2 = r2_score(y_val[:, i], predictions[:, i])

        print(
            f"{name:25} | MAE: {mae:.4f} | "
            f"RMSE: {rmse:.4f} | R2: {r2:.4f}"
        )
