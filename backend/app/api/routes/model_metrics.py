from fastapi import APIRouter

router = APIRouter(tags=["model"])

MODEL_INFO = {
    "task": "Data-center average inlet-temperature forecasting",
    "targets": [
        {"horizon_minutes": 30, "name": "Average inlet temperature"},
        {"horizon_minutes": 60, "name": "Average inlet temperature"},
    ],
    "input": {
        "time_steps": 12,
        "sampling_interval_minutes": 10,
        "feature_order": [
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
        ],
        "units": "Raw engineered feature values; scaler is applied by the API.",
    },
    "model": {
        "name": "Regularized Delta ANN",
        "artifact": "ml/artifacts/best_regularized_delta_ann.keras",
        "scaler": "ml/artifacts/feature_scaler.pkl",
        "description": (
            "Predicts the 30- and 60-minute inlet-temperature change relative "
            "to the current inlet mean."
        ),
    },
    "limitations": [
        "No labeled cooling-system failure data or validated failure classifications are available.",
        "This application forecasts temperature; it does not predict cooling failures.",
        "No safety thresholds or failure alerts are configured.",
    ],
}

TEST_METRICS = {
    "metric": "MAE",
    "unit": "°C",
    "dataset": "Chronological held-out test set",
    "results": [
        {"model": "Persistence", "mae_30min": 0.1578, "mae_60min": 0.2230},
        {"model": "Regularized Delta ANN", "mae_30min": 0.1850, "mae_60min": 0.2871},
        {"model": "Delta ANN", "mae_30min": 0.2264, "mae_60min": 0.3712},
        {"model": "Original ANN", "mae_30min": 1.0361, "mae_60min": 1.1437},
    ],
    "overall_best_model": "Persistence",
    "note": (
        "Persistence has lower test-set MAE than every ANN model at both horizons. "
        "The Regularized Delta ANN is the best-performing ANN, but not the overall winner."
    ),
}


@router.get("/model-info")
def model_info() -> dict:
    return MODEL_INFO


@router.get("/metrics")
def model_metrics() -> dict:
    return TEST_METRICS