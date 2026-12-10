
import numpy as np
import joblib

data = np.load("data/processed/ann_sequences.npz")
scaler = joblib.load("ml/artifacts/feature_scaler.pkl")

for split in ["train", "val", "test"]:

    X = data[f"X_{split}"]
    y = data[f"y_{split}"]

    current_temp = scaler.inverse_transform(
        X[:, -1, :]
    )[:, 0]

    print(f"\n{split.upper()} DELTA DISTRIBUTION")
    print("=" * 55)

    for i, horizon in enumerate(["30-minute", "60-minute"]):

        delta = y[:, i] - current_temp

        print(f"\n{horizon}")

        for percentile in [50, 90, 95, 99, 99.5, 99.9]:
            print(
                f"{percentile}th percentile absolute change:",
                round(np.percentile(np.abs(delta), percentile), 4),
                "°C"
            )

        print(
            "Changes above 1°C:",
            round(np.mean(np.abs(delta) > 1) * 100, 3),
            "%"
        )

        print(
            "Changes above 2°C:",
            round(np.mean(np.abs(delta) > 2) * 100, 3),
            "%"
        )
