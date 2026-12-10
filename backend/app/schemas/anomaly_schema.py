import math

from pydantic import BaseModel, ConfigDict, Field, field_validator

from backend.app.config import FEATURES


class AnomalyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    features: list[float] = Field(
        description="One row of raw engineered features in GET /model-info feature order."
    )

    @field_validator("features")
    @classmethod
    def validate_features(cls, features: list[float]) -> list[float]:
        if len(features) != len(FEATURES):
            raise ValueError(f"features must contain exactly {len(FEATURES)} values")
        if not all(math.isfinite(value) for value in features):
            raise ValueError("features must contain only finite values")
        return features


class AnomalyResponse(BaseModel):
    anomaly_score: float
    threshold: float
    is_unusual: bool
    classification: str
    feature_values: dict[str, float]
    score_definition: str
    explanation: str


class AnomalyHistoryItem(BaseModel):
    timestamp: str
    anomaly_score: float
    is_unusual: bool
    feature_values: dict[str, float]


class AnomalyHistoryResponse(BaseModel):
    threshold: float
    split: str
    observations: list[AnomalyHistoryItem]
    explanation: str
