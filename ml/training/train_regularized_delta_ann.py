
import os
import numpy as np
import joblib

from keras.callbacks import EarlyStopping, ModelCheckpoint
from ml.models.regularized_delta_ann import build_regularized_delta_ann

# Load sequences
data = np.load("data/processed/ann_sequences.npz")

X_train = data["X_train"]
X_val = data["X_val"]

y_train = data["y_train"]
y_val = data["y_val"]

# Load scaler
scaler = joblib.load("ml/artifacts/feature_scaler.pkl")

# Recover current inlet temperatures
current_train = scaler.inverse_transform(
    X_train[:, -1, :]
)[:, 0]

current_val = scaler.inverse_transform(
    X_val[:, -1, :]
)[:, 0]

# Convert targets into temperature changes
y_train_delta = y_train - current_train[:, None]
y_val_delta = y_val - current_val[:, None]

# Build model
model = build_regularized_delta_ann()

os.makedirs("ml/artifacts", exist_ok=True)

callbacks = [
    EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True
    ),
    ModelCheckpoint(
        "ml/artifacts/best_regularized_delta_ann.keras",
        monitor="val_loss",
        save_best_only=True
    )
]

# Train
history = model.fit(
    X_train,
    y_train_delta,
    validation_data=(X_val, y_val_delta),
    epochs=100,
    batch_size=256,
    callbacks=callbacks,
    verbose=1
)

# Save final model
model.save("ml/artifacts/regularized_delta_ann.keras")

print("\nRegularized Delta ANN training completed.")
print("Epochs completed:", len(history.history["loss"]))
print("Best validation loss:", min(history.history["val_loss"]))
