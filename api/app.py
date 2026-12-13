"""FastAPI application for English Sentiment Analysis inference."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from api import sanitize_windows_sslkeylogfile
from api.model_manager import ModelLoadError, ModelManager
from api.schemas import (
    ErrorResponse,
    ExplainRequest,
    ExplainResponse,
    HealthResponse,
    ModelsResponse,
    PredictRequest,
    PredictResponse,
)

sanitize_windows_sslkeylogfile()
logger = logging.getLogger(__name__)


def _json_error(
    status_code: int,
    error: str,
    message: str,
    detail: Optional[object] = None,
    available_models: Optional[list[str]] = None,
) -> JSONResponse:
    payload = ErrorResponse(
        error=error,
        message=message,
        detail=detail,
        available_models=available_models,
    )
    return JSONResponse(status_code=status_code, content=payload.model_dump())


def create_app(model_manager: Optional[ModelManager] = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    manager = model_manager or ModelManager()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        sanitize_windows_sslkeylogfile()
        app.state.model_manager = manager
        manager.preload_available_models()
        yield

    app = FastAPI(
        title="English Sentiment Analysis API",
        description=(
            "FastAPI inference backend for IMDB 50K movie review sentiment classification. "
            "Exposes only verified available models loaded at startup."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.model_manager = manager

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        errors = [
            {
                "loc": list(err.get("loc", ())),
                "msg": str(err.get("msg", "Invalid input")),
                "type": str(err.get("type", "value_error")),
            }
            for err in exc.errors()
        ]
        first_msg = errors[0]["msg"] if errors else "Request validation failed."
        return _json_error(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            error="validation_error",
            message=first_msg,
            detail=errors,
            available_models=app.state.model_manager.available_keys(),
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(
        _request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        if isinstance(exc.detail, dict):
            return JSONResponse(status_code=exc.status_code, content=exc.detail)
        return _json_error(
            status_code=exc.status_code,
            error="http_error",
            message=str(exc.detail or "HTTP request error."),
            detail=exc.detail,
            available_models=app.state.model_manager.available_keys(),
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled server error: %s", exc)
        return _json_error(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error="internal_server_error",
            message="An unexpected internal server error occurred.",
            detail=str(exc),
        )

    @app.get(
        "/health",
        response_model=HealthResponse,
        tags=["System"],
        summary="Check API and loaded model health",
    )
    async def health(request: Request) -> HealthResponse:
        mgr: ModelManager = request.app.state.model_manager
        available = mgr.available_keys()
        in_memory = mgr.loaded_in_memory_keys()
        return HealthResponse(
            status="ok" if available else "degraded",
            service="English Sentiment Analysis API",
            models_loaded=len(available),
            available_models=available,
            models_in_memory=len(in_memory),
            loaded_models=in_memory,
            device=mgr.device,
        )

    @app.get(
        "/models",
        response_model=ModelsResponse,
        tags=["Models"],
        summary="List verified available models (or full catalog with include_unavailable=true)",
    )
    async def list_models(
        request: Request,
        include_unavailable: bool = False,
    ) -> ModelsResponse:
        mgr: ModelManager = request.app.state.model_manager
        models_info = mgr.get_models_info(include_unavailable=include_unavailable)
        return ModelsResponse(
            count=len(models_info),
            default_model=mgr.default_model_key(),
            models=models_info,
        )

    @app.post(
        "/predict",
        response_model=PredictResponse,
        tags=["Prediction"],
        summary="Predict sentiment for an English movie review",
        responses={
            400: {"model": ErrorResponse, "description": "Selected model is unavailable or invalid."},
            422: {"model": ErrorResponse, "description": "Input validation failed."},
            500: {"model": ErrorResponse, "description": "Model loading or inference error."},
        },
    )
    async def predict(payload: PredictRequest, request: Request) -> PredictResponse:
        mgr: ModelManager = request.app.state.model_manager
        available = mgr.available_keys()
        if not mgr.has_model(payload.model):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=ErrorResponse(
                    error="model_not_available",
                    message=(
                        f"Model '{payload.model}' is not available or has no verified trained artifacts. "
                        f"Available models: {available}"
                    ),
                    detail={"requested_model": payload.model},
                    available_models=available,
                ).model_dump(),
            )

        try:
            result = mgr.predict(payload.text, payload.model)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=ErrorResponse(
                    error="validation_error",
                    message=str(exc),
                    available_models=available,
                ).model_dump(),
            ) from exc
        except ModelLoadError as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=ErrorResponse(
                    error="model_load_error",
                    message=str(exc),
                    detail={"requested_model": payload.model},
                    available_models=mgr.available_keys(),
                ).model_dump(),
            ) from exc

        return PredictResponse(**result)

    @app.post(
        "/explain",
        response_model=ExplainResponse,
        tags=["Explainability"],
        summary="Generate live LIME word attributions for an English movie review",
        responses={
            400: {"model": ErrorResponse, "description": "Selected model is unavailable or invalid."},
            422: {"model": ErrorResponse, "description": "Input validation failed."},
            500: {"model": ErrorResponse, "description": "Model loading or LIME explanation error."},
        },
    )
    async def explain(payload: ExplainRequest, request: Request) -> ExplainResponse:
        mgr: ModelManager = request.app.state.model_manager
        available = mgr.available_keys()
        if not mgr.has_model(payload.model):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=ErrorResponse(
                    error="model_not_available",
                    message=(
                        f"Model '{payload.model}' is not available for explanation. "
                        f"Available models: {available}"
                    ),
                    detail={"requested_model": payload.model},
                    available_models=available,
                ).model_dump(),
            )

        try:
            result = mgr.explain(
                payload.text,
                payload.model,
                num_features=payload.num_features,
                num_samples=payload.num_samples,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=ErrorResponse(
                    error="validation_error",
                    message=str(exc),
                    available_models=available,
                ).model_dump(),
            ) from exc
        except ModelLoadError as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=ErrorResponse(
                    error="model_load_error",
                    message=str(exc),
                    detail={"requested_model": payload.model},
                    available_models=mgr.available_keys(),
                ).model_dump(),
            ) from exc

        return ExplainResponse(**result)

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api.app:app", host="127.0.0.1", port=8000, reload=False)
