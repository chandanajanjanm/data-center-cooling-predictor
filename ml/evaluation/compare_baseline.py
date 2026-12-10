
import numpy as np
import joblib

from keras.models import load_model
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error, r2_score

DATA_PATH = "data/processed/ann_sequences.npz"
MODEL_PATH = "ml/artifacts/best_ann_model.keras"
SCALER_PATH = "ml/artifacts/feature_scaler.pkl"

data = np.load(DATA_PATH)

X_test = data["X_test"]
y_test = data["y_test"]

model = load_model(MODEL_PATH)
ann_predictions = model.predict(X_test, verbose=0)

# Recover the current inlet mean from scaled input
scaler = joblib.load(SCALER_PATH)

last_step = X_test[:, -1, :]
current_features = scaler.inverse_transform(last_step)

current_inlet = current_features[:, 0]

# Persistence predictions: current temperature for both horizons
baseline_predictions = np.column_stack([
    current_inlet,
    current_inlet
])

names = ["30-minute", "60-minute"]

print("\nANN vs PERSISTENCE BASELINE")
print("=" * 65)

for i, name in enumerate(names):

    actual = y_test[:, i]

    ann = ann_predictions[:, i]
    baseline = baseline_predictions[:, i]

    print(f"\n{name} forecast")

    for model_name, predicted in [
        ("ANN", ann),
        ("Persistence", baseline)
    ]:
        mae = mean_absolute_error(actual, predicted)
        rmse = np.sqrt(mean_squared_error(actual, predicted))
        r2 = r2_score(actual, predicted)

        print(
            f"{model_name:12} | "
            f"MAE: {mae:.4f} | "
            f"RMSE: {rmse:.4f} | "
            f"R2: {r2:.4f}"
        )

    print("\nTest target mean:", round(actual.mean(), 4))
    print("Test target std:", round(actual.std(), 4))

print("\nComparison completed.")
