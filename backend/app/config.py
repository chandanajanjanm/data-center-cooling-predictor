from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELING_DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "modeling_dataset.csv"
SEQUENCE_DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "ann_sequences.npz"
ANOMALY_MODEL_PATH = PROJECT_ROOT / "ml" / "artifacts" / "isolation_forest_anomaly.pkl"
ANOMALY_EVALUATION_PATH = (
    PROJECT_ROOT / "ml" / "artifacts" / "isolation_forest_evaluation.json"
)

FEATURES = (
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
)
SEQUENCE_LENGTH = 12