
import numpy as np
from keras.models import load_model
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error, r2_score

MODEL_PATH = "ml/artifacts/best_ann_model.keras"
DATA_PATH = "data/processed/ann_sequences.npz"

# Load best model
model = load_model(MODEL_PATH)

# Load untouched test data
data = np.load(DATA_PATH)

X_test = data["X_test"]
y_test = data["y_test"]

# Predictions
predictions = model.predict(X_test)

target_names = ["30-Minute Forecast", "60-Minute Forecast"]

print("\nANN MODEL TEST RESULTS")
print("=" * 45)

for i, name in enumerate(target_names):

    actual = y_test[:, i]
    predicted = predictions[:, i]

    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    r2 = r2_score(actual, predicted)

    print(f"\n{name}")
    print("-" * 30)
    print(f"MAE:  {mae:.4f} °C")
    print(f"RMSE: {rmse:.4f} °C")
    print(f"R2:   {r2:.4f}")

print("\nEvaluation completed.")
