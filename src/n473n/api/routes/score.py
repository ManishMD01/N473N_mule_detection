"""Scoring endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status

from ..deps import PlatformService, get_service
from ..schemas import Driver, ScoreResponse

router = APIRouter(tags=["scoring"])


@router.get("/score/{account_id}", response_model=ScoreResponse)
def score_account(
    account_id: str,
    service: PlatformService = Depends(get_service),
) -> ScoreResponse:
    try:
        payload = service.score_account(account_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return ScoreResponse(
        account_id=payload["account_id"],
        mule_risk_score=payload["mule_risk_score"],
        raw_risk_score=payload["raw_risk_score"],
        threshold=payload["threshold"],
        flagged=payload["flagged"],
        account=payload["account"],
        features=payload["features"],
        top_drivers=[Driver(**driver) for driver in payload["top_drivers"]],
    )
