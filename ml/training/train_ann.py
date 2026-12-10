
import os
import numpy as np
import tensorflow as tf

from keras.callbacks import EarlyStopping, ModelCheckpoint
from ml.models.ann_model import build_ann_model

# Reproducibility
np.random.seed(42)
tf.random.set_seed(42)

DATA_FILE = "data/processed/ann_sequences.npz"
MODEL_DIR = "ml/artifacts"

os.makedirs(MODEL_DIR, exist_ok=True)

# Load prepared sequences
data = np.load(DATA_FILE)

X_train = data["X_train"]
y_train = data["y_train"]

X_val = data["X_val"]
y_val = data["y_val"]

print("Training data:", X_train.shape, y_train.shape)
print("Validation data:", X_val.shape, y_val.shape)

# Build ANN
model = build_ann_model()

# Stop when validation loss stops improving
early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=10,
    restore_best_weights=True
)

# Save the best model
checkpoint = ModelCheckpoint(
    filepath=os.path.join(MODEL_DIR, "best_ann_model.keras"),
    monitor="val_loss",
    save_best_only=True,
    verbose=1
)

# Train
history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=100,
    batch_size=256,
    callbacks=[early_stopping, checkpoint],
    verbose=1
)

# Save trained model
model.save(os.path.join(MODEL_DIR, "ann_model.keras"))

print("\nTRAINING COMPLETED")
print("Epochs completed:", len(history.history["loss"]))
print("Best validation loss:", min(history.history["val_loss"]))
print("Saved model:", os.path.join(MODEL_DIR, "ann_model.keras"))
