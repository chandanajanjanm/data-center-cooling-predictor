import logging

from fastapi import APIRouter, HTTPException, Query, status

from backend.app.schemas.anomaly_schema import (
    AnomalyHistoryResponse,
    AnomalyRequest,
    AnomalyResponse,
)
from backend.app.services.anomaly_service import (
    analyze_features,
    load_anomaly_history,
    load_evaluation_summary,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/anomaly", tags=["anomaly detection"])


@router.post("/analyze", response_model=AnomalyResponse)
def analyze(request: AnomalyRequest) -> AnomalyResponse:
    try:
        return AnomalyResponse(**analyze_features(request.features))
    except (ImportError, OSError, ValueError, EOFError) as error:
        logger.exception("Unable to score features with the anomaly detector")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Anomaly detector is unavailable: {error}",
        ) from error


@router.get("/summary")
def summary() -> dict:
    try:
        return load_evaluation_summary()
    except (OSError, ValueError) as error:
        logger.exception("Unable to load anomaly evaluation statistics")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Anomaly evaluation is unavailable: {error}",
        ) from error


@router.get("/history", response_model=AnomalyHistoryResponse)
def history(limit: int = Query(default=180, ge=1, le=2000)) -> AnomalyHistoryResponse:
    try:
        return AnomalyHistoryResponse(**load_anomaly_history(limit))
    except (ImportError, OSError, ValueError, EOFError) as error:
        logger.exception("Unable to load historical anomaly scores")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Anomaly history is unavailable: {error}",
        ) from error
