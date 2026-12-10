
import numpy as np
import pandas as pd
import joblib

from sklearn.preprocessing import StandardScaler

INPUT_FILE = "data/processed/modeling_dataset.csv"
OUTPUT_FILE = "data/processed/ann_sequences.npz"
SCALER_FILE = "ml/artifacts/feature_scaler.pkl"

FEATURES = [
    "inlet_mean",
    "inlet_std",
    "inlet_min",
    "inlet_max",
    "outlet_mean",
    "outlet_std",
    "power_mean",
    "power_std",
    "power_min",
    "power_max",
]

TARGETS = ["target_30min", "target_60min"]
WINDOW_SIZE = 12

# Load and order the modeling dataset
data = pd.read_csv(INPUT_FILE)
data["timestamp"] = pd.to_datetime(data["timestamp"])
data = data.sort_values("timestamp").reset_index(drop=True)

X = data[FEATURES].to_numpy(dtype=np.float32)
y = data[TARGETS].to_numpy(dtype=np.float32)
timestamps = data["timestamp"].to_numpy()

# Chronological split boundaries
n = len(data)
train_end = int(n * 0.70)
val_end = int(n * 0.85)

# Fit scaler using training partition only
scaler = StandardScaler()
scaler.fit(X[:train_end])

X_scaled = scaler.transform(X).astype(np.float32)

def make_sequences(start, end):
    sequences = []
    targets = []
    sequence_times = []

    for i in range(start + WINDOW_SIZE - 1, end):
        sequences.append(X_scaled[i - WINDOW_SIZE + 1:i + 1])
        targets.append(y[i])
        sequence_times.append(timestamps[i])

    return (
        np.array(sequences, dtype=np.float32),
        np.array(targets, dtype=np.float32),
        np.array(sequence_times)
    )

X_train, y_train, t_train = make_sequences(0, train_end)
X_val, y_val, t_val = make_sequences(train_end, val_end)
X_test, y_test, t_test = make_sequences(val_end, n)

# Save scaler and datasets
joblib.dump(scaler, SCALER_FILE)

np.savez_compressed(
    OUTPUT_FILE,
    X_train=X_train,
    y_train=y_train,
    X_val=X_val,
    y_val=y_val,
    X_test=X_test,
    y_test=y_test,
    train_timestamps=t_train,
    val_timestamps=t_val,
    test_timestamps=t_test,
)

print("\nSEQUENCE PREPARATION COMPLETED")
print("Training:", X_train.shape, y_train.shape)
print("Validation:", X_val.shape, y_val.shape)
print("Testing:", X_test.shape, y_test.shape)

print("\nExpected input shape: (samples, 12, 10)")
print("Expected output shape: (samples, 2)")

print("\nScaler fitted only on training rows.")
print("Scaler saved:", SCALER_FILE)
print("Sequences saved:", OUTPUT_FILE)

print("\nFirst training timestamp:", t_train[0])
print("Last training timestamp:", t_train[-1])
print("First validation timestamp:", t_val[0])
print("First testing timestamp:", t_test[0])
