"""FastAPI application factory."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from ..config import Settings, load_settings
from .deps import PlatformService
from .routes import ingest, investigate, network, overview, score


def create_app(
    service: PlatformService | None = None,
    settings: Settings | None = None,
) -> FastAPI:
    settings = settings or (service.settings if service is not None else load_settings())

    owns_service = service is None

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if service is None:
            app.state.service = PlatformService.build(settings)
        else:
            app.state.service = service
        try:
            yield
        finally:
            if owns_service:
                app.state.service.repository.close()

    app = FastAPI(
        title="N473N AI Money Mule Detection",
        description=(
            "Graph analytics, machine-learning risk scoring, and LLM-assisted "
            "investigation for synthetic bank-account activity."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.settings = settings
    app.state.service = service

    app.include_router(ingest.router)
    app.include_router(score.router)
    app.include_router(network.router)
    app.include_router(investigate.router)
    app.include_router(overview.router)

    @app.get("/", include_in_schema=False)
    def root() -> dict[str, str]:
        return {
            "service": "n473n-mule-detection",
            "docs": "/docs",
            "health": "/health",
        }

    return app


app = create_app()
