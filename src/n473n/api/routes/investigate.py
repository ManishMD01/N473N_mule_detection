"""LLM investigation endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, status

from ...llm.investigator import InvestigationSkipped
from ..deps import PlatformService, get_service
from ..schemas import InvestigationResponse

router = APIRouter(tags=["investigation"])


@router.post("/investigate/{account_id}", response_model=InvestigationResponse)
def investigate(
    account_id: str,
    force: bool = Query(default=False),
    service: PlatformService = Depends(get_service),
) -> InvestigationResponse:
    try:
        payload = service.investigate(account_id, force=force)
    except InvestigationSkipped as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return InvestigationResponse(**payload)
