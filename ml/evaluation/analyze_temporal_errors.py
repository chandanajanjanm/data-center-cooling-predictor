
import numpy as np
import joblib
from keras.models import load_model
from sklearn.metrics import mean_absolute_error

# Load data, model and scaler
data = np.load("data/processed/ann_sequences.npz")
model = load_model("ml/artifacts/best_ann_model.keras")
scaler = joblib.load("ml/artifacts/feature_scaler.pkl")

for split in ["val", "test"]:
    X = data[f"X_{split}"]
    y = data[f"y_{split}"]

    ann_predictions = model.predict(X, verbose=0)

    last_step = scaler.inverse_transform(X[:, -1, :])
    current_temp = last_step[:, 0]

    baseline_predictions = np.column_stack([
        current_temp,
        current_temp
    ])

    print(f"\n{split.upper()} TEMPORAL ERROR ANALYSIS")
    print("=" * 65)

    # Divide observations into four chronological sections
    sections = np.array_split(np.arange(len(y)), 4)

    for i, horizon in enumerate(["30-minute", "60-minute"]):
        print(f"\n{horizon} forecast")
        print("-" * 65)

        for section_number, indices in enumerate(sections, start=1):
            actual = y[indices, i]
            ann = ann_predictions[indices, i]
            baseline = baseline_predictions[indices, i]

            ann_error = ann - actual
            baseline_error = baseline - actual

            print(
                f"Section {section_number} | "
                f"ANN MAE: {mean_absolute_error(actual, ann):.4f} | "
                f"ANN Bias: {ann_error.mean():.4f} | "
                f"Baseline MAE: {mean_absolute_error(actual, baseline):.4f}"
            )
