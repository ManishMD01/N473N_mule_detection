"""Flagged accounts and health/metadata endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from ..deps import PlatformService, get_service
from ..schemas import FlaggedAccount, HealthResponse, ModelMetricsResponse

router = APIRouter(tags=["overview"])


@router.get("/flagged", response_model=list[FlaggedAccount])
def flagged(
    threshold: float | None = Query(default=None, ge=0.0, le=1.0),
    limit: int = Query(default=100, ge=1, le=1000),
    service: PlatformService = Depends(get_service),
) -> list[FlaggedAccount]:
    return [
        FlaggedAccount(**item)
        for item in service.flagged_accounts(threshold=threshold, limit=limit)
    ]


@router.get("/health", response_model=HealthResponse)
def health(service: PlatformService = Depends(get_service)) -> HealthResponse:
    return HealthResponse(**service.health())


@router.get("/model/metrics", response_model=ModelMetricsResponse)
def model_metrics(service: PlatformService = Depends(get_service)) -> ModelMetricsResponse:
    return ModelMetricsResponse(metadata=service.bundle.metadata)
