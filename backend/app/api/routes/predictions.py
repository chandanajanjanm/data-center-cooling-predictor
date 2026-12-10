import logging

from fastapi import APIRouter, HTTPException, status

from backend.app.schemas.prediction_schema import PredictionRequest, PredictionResponse
from backend.app.services.prediction_service import get_predictor, load_sample_sequence

logger = logging.getLogger(__name__)
router = APIRouter(tags=["predictions"])


@router.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest) -> PredictionResponse:
    try:
        predictor = get_predictor()
    except (ImportError, OSError) as error:
        logger.exception("Unable to load the temperature forecasting model")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Prediction model is unavailable: {error}",
        ) from error

    result = predictor.predict_raw(request.sequence)
    return PredictionResponse(
        **result,
        notice=(
            "Temperature forecasts only. This model does not predict or validate "
            "cooling-system failures."
        ),
    )


@router.get("/sample-sequence")
def sample_sequence() -> dict:
    try:
        return load_sample_sequence()
    except (OSError, ValueError) as error:
        logger.exception("Unable to load a historical feature sequence")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Historical sample is unavailable: {error}",
        ) from error