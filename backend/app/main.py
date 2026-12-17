"""Application entry point: builds the FastAPI app and wires up the routes."""

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app import VERSION
from app.api.routes import (
    chunks,
    collections,
    datasets,
    documents,
    evaluations,
    experiments,
    health,
    index_builds,
    jobs,
    pipelines,
    queries,
    runs,
    strategies,
)
from app.core.config import get_settings
from app.core.exceptions import AppError
from app.core.logging import configure_logging


def create_app() -> FastAPI:
    """Create the app, register error handling and all API routes."""
    configure_logging(get_settings().log_level)
    app = FastAPI(title="Enterprise RAG Benchmarking Platform", version=VERSION)

    @app.exception_handler(AppError)
    def handle_app_error(_: Request, exc: AppError) -> JSONResponse:
        """Turn any AppError into a JSON response with its status code."""
        return JSONResponse({"detail": exc.message, **exc.details}, status_code=exc.status_code)

    modules = (
        health,
        collections,
        documents,
        index_builds,
        chunks,
        strategies,
        jobs,
        queries,
        runs,
        pipelines,
        datasets,
        evaluations,
        experiments,
    )
    for router in (m.router for m in modules):
        app.include_router(router, prefix="/api/v1")
    return app


app = create_app()
