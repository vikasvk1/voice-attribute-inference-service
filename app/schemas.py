from typing import Literal

from pydantic import BaseModel, Field


GenderLabel = Literal["male", "female", "unknown"]
AgeLabel = Literal["18-30", "31-45", "46-60", "60+", "unknown"]
QualityLabel = Literal["good", "degraded", "insufficient"]


class AttributePrediction(BaseModel):
    prediction: str
    confidence: float = Field(ge=0.0, le=1.0)


class AnalyzeResponse(BaseModel):
    contact_id: str
    gender: AttributePrediction
    age_bracket: AttributePrediction
    processing_ms: int
    audio_quality: QualityLabel


class HealthResponse(BaseModel):
    status: str
