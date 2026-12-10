
import numpy as np
import joblib

data = np.load("data/processed/ann_sequences.npz")
scaler = joblib.load("ml/artifacts/feature_scaler.pkl")

for split in ["train", "val", "test"]:

    X = data[f"X_{split}"]
    y = data[f"y_{split}"]

    # Recover current inlet mean temperature
    last_step = X[:, -1, :]
    original_features = scaler.inverse_transform(last_step)

    current_temp = original_features[:, 0]

    print(f"\n{split.upper()} TEMPERATURE CHANGE")
    print("=" * 55)

    for i, horizon in enumerate(["30-minute", "60-minute"]):

        # Future temperature minus current temperature
        delta = y[:, i] - current_temp

        print(f"\n{horizon}")
        print("Mean change:", round(delta.mean(), 4), "°C")
        print("Std change:", round(delta.std(), 4), "°C")
        print("Minimum change:", round(delta.min(), 4), "°C")
        print("Maximum change:", round(delta.max(), 4), "°C")
        print("Increase cases:", round((delta > 0).mean() * 100, 2), "%")
        print("Decrease cases:", round((delta < 0).mean() * 100, 2), "%")
        print("No change cases:", round((delta == 0).mean() * 100, 2), "%")
