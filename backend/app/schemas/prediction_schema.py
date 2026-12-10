import math

from pydantic import BaseModel, ConfigDict, Field, field_validator

from backend.app.config import FEATURES, SEQUENCE_LENGTH


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sequence: list[list[float]] = Field(
        description=(
            "12 consecutive raw feature rows, oldest first, using the feature "
            "order documented by GET /model-info."
        )
    )

    @field_validator("sequence")
    @classmethod
    def validate_sequence(cls, sequence: list[list[float]]) -> list[list[float]]:
        if len(sequence) != SEQUENCE_LENGTH:
            raise ValueError(f"sequence must contain exactly {SEQUENCE_LENGTH} time steps")
        for index, row in enumerate(sequence):
            if len(row) != len(FEATURES):
                raise ValueError(
                    f"time step {index} must contain exactly {len(FEATURES)} features"
                )
            if not all(math.isfinite(value) for value in row):
                raise ValueError(f"time step {index} contains a non-finite value")
        return sequence


class PredictionResponse(BaseModel):
    current_inlet_mean: float
    persistence: dict[str, float]
    regularized_ann: dict[str, float]
    notice: str