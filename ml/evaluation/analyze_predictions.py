
import numpy as np
import joblib
from keras.models import load_model

# Load model and scaler
model = load_model("ml/artifacts/best_ann_model.keras")
scaler = joblib.load("ml/artifacts/feature_scaler.pkl")

data = np.load("data/processed/ann_sequences.npz")

for split in ["val", "test"]:
    X = data[f"X_{split}"]
    y = data[f"y_{split}"]

    # ANN predictions
    ann_predictions = model.predict(X, verbose=0)

    # Recover current inlet temperature
    last_step = scaler.inverse_transform(X[:, -1, :])
    current_temp = last_step[:, 0]

    # Persistence predictions
    baseline_predictions = np.column_stack([
        current_temp,
        current_temp
    ])

    print(f"\n{split.upper()} PREDICTION ANALYSIS")
    print("=" * 55)

    for i, horizon in enumerate(["30-minute", "60-minute"]):
        print(f"\n{horizon} forecast")

        for name, values in [
            ("Actual", y[:, i]),
            ("ANN", ann_predictions[:, i]),
            ("Persistence", baseline_predictions[:, i])
        ]:
            print(
                f"{name:12} | "
                f"Mean: {np.mean(values):.4f} | "
                f"Std: {np.std(values):.4f} | "
                f"Min: {np.min(values):.4f} | "
                f"Max: {np.max(values):.4f}"
            )
