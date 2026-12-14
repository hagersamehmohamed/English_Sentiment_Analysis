"""Pydantic request and response schemas for the Sentiment Analysis API."""

from __future__ import annotations

import html
import re
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

_HTML_TAG_RE = re.compile(r"<br\s*/?>", flags=re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")


def clean_review_text(text: str) -> str:
    """Clean review text consistently with the preprocessing pipeline."""
    if not isinstance(text, str):
        return ""
    cleaned = _HTML_TAG_RE.sub(" ", text)
    cleaned = html.unescape(cleaned)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


class PredictRequest(BaseModel):
    """Request payload for sentiment prediction."""

    text: str = Field(
        ...,
        min_length=1,
        max_length=50000,
        description="English movie review text to classify.",
        examples=[
            "This movie was absolutely wonderful! The story was engaging and the acting was superb."
        ],
    )
    model: str = Field(
        default="tfidf_logreg",
        min_length=1,
        max_length=64,
        description="Verified available model key (e.g. 'tfidf_logreg' or 'bert').",
        examples=["tfidf_logreg"],
    )

    @field_validator("text")
    @classmethod
    def validate_non_empty_text(cls, value: str) -> str:
        cleaned = clean_review_text(value)
        if not cleaned:
            raise ValueError("Review text must not be empty or whitespace/HTML-only.")
        return cleaned

    @field_validator("model")
    @classmethod
    def validate_model_key(cls, value: str) -> str:
        normalized = value.strip().lower()
        if not normalized:
            raise ValueError("Model name must not be empty.")
        return normalized


class PredictResponse(BaseModel):
    """Response payload for sentiment prediction."""

    sentiment: Literal["Positive", "Negative"]
    confidence: float = Field(..., ge=0.0, le=1.0)
    probabilities: dict[str, float]
    model: str
    model_name: str
    status_label: Optional[str] = None
    experimental: bool
    warning: Optional[str] = None
    inference_ms: float = Field(..., ge=0.0)


class ModelInfo(BaseModel):
    """Metadata describing a model in the catalog or verified available set."""

    key: str
    display_name: str
    short_name: str
    checkpoint: Optional[str] = None
    model_type: Literal["baseline", "transformer"]
    status: Literal["available", "experimental", "missing_checkpoint"]
    status_label: Optional[str] = None
    available: bool = True
    evaluated: bool
    experimental: bool
    fair_comparison: bool
    evaluation_scope: str
    loaded: bool
    missing_files: Optional[list[str]] = None
    note: Optional[str] = None
    metrics: Optional[dict[str, float]] = None
    inference_ms_per_sample: Optional[float] = None


class ModelsResponse(BaseModel):
    """Response payload for listing verified available models."""

    count: int
    default_model: Optional[str] = None
    models: list[ModelInfo]


class HealthResponse(BaseModel):
    """Response payload for service health check."""

    status: Literal["ok", "degraded"]
    service: str
    models_loaded: int
    available_models: list[str]
    models_in_memory: int = 0
    loaded_models: list[str] = Field(default_factory=list)
    device: str


class LimeWeight(BaseModel):
    """Single word/token contribution weight from LIME."""

    word: str
    weight: float


class ExplainRequest(BaseModel):
    """Request payload for live LIME explanation."""

    text: str = Field(
        ...,
        min_length=1,
        max_length=50000,
        description="English movie review text to explain.",
    )
    model: str = Field(
        default="tfidf_logreg",
        min_length=1,
        max_length=64,
        description="Verified available model key.",
    )
    num_features: int = Field(default=8, ge=3, le=20)
    num_samples: Optional[int] = Field(default=None, ge=16, le=1000)

    @field_validator("text")
    @classmethod
    def validate_non_empty_text(cls, value: str) -> str:
        cleaned = clean_review_text(value)
        if not cleaned:
            raise ValueError("Review text must not be empty or whitespace/HTML-only.")
        return cleaned

    @field_validator("model")
    @classmethod
    def validate_model_key(cls, value: str) -> str:
        normalized = value.strip().lower()
        if not normalized:
            raise ValueError("Model name must not be empty.")
        return normalized


class ExplainResponse(BaseModel):
    """Response payload for live LIME explanation."""

    sentiment: Literal["Positive", "Negative"]
    confidence: float = Field(..., ge=0.0, le=1.0)
    probabilities: dict[str, float]
    model: str
    model_name: str
    status_label: Optional[str] = None
    experimental: bool
    warning: Optional[str] = None
    weights: list[LimeWeight]
    num_samples: int
    explain_ms: float = Field(..., ge=0.0)


class ErrorResponse(BaseModel):
    """Consistent JSON error payload returned for all API errors."""

    error: str
    message: str
    detail: Optional[object] = None
    available_models: Optional[list[str]] = None
