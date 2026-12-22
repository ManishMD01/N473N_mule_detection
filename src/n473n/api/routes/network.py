"""Network subgraph endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query

from ..deps import PlatformService, get_service
from ..schemas import NetworkResponse

router = APIRouter(tags=["network"])


@router.get("/network/{account_id}", response_model=NetworkResponse)
def network(
    account_id: str,
    depth: int = Query(default=2, ge=0, le=3),
    service: PlatformService = Depends(get_service),
) -> NetworkResponse:
    try:
        payload = service.network(account_id, depth=depth)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return NetworkResponse(**payload)
