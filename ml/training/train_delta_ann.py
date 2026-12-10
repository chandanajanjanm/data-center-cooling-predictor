
import os
import numpy as np
from keras.callbacks import EarlyStopping, ModelCheckpoint
from ml.models.delta_ann_model import build_delta_ann_model

# Load prepared sequences
data = np.load("data/processed/ann_sequences.npz")

X_train = data["X_train"]
X_val = data["X_val"]

y_train = data["y_train"]
y_val = data["y_val"]

# Recover current inlet temperature
# Feature 0 is inlet_mean
import joblib

scaler = joblib.load("ml/artifacts/feature_scaler.pkl")

current_train = scaler.inverse_transform(
    X_train[:, -1, :]
)[:, 0]

current_val = scaler.inverse_transform(
    X_val[:, -1, :]
)[:, 0]

# Convert absolute temperature targets into temperature changes
y_train_delta = y_train - current_train[:, None]
y_val_delta = y_val - current_val[:, None]

# Create model
model = build_delta_ann_model()

os.makedirs("ml/artifacts", exist_ok=True)

callbacks = [
    EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True
    ),
    ModelCheckpoint(
        "ml/artifacts/best_delta_ann_model.keras",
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
model.save("ml/artifacts/delta_ann_model.keras")

print("\nDelta ANN training completed.")
print("Best validation loss:", min(history.history["val_loss"]))
