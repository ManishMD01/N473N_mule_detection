"""Ingestion endpoint."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status

from ...config import Settings
from ..deps import PlatformService, get_service
from ..schemas import IngestResponse
from ...ingestion.generator import generate_dataset
from ...ingestion.schemas import Dataset
from ...ingestion.validation import DatasetValidationError, validate_dataset

router = APIRouter(tags=["ingest"])


@router.post("/ingest", response_model=IngestResponse)
def ingest_dataset(
    file: UploadFile | None = File(default=None),
    regenerate: bool = Query(default=False),
    retrain: bool = Query(default=False),
    num_accounts: int | None = Query(default=None, ge=10),
    observation_days: int | None = Query(default=None, ge=14),
    service: PlatformService = Depends(get_service),
) -> IngestResponse:
    settings: Settings = service.settings
    if file is None and not regenerate:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Provide a dataset JSON file or set regenerate=true.",
        )

    dataset: Dataset
    if file is not None:
        try:
            payload = json.loads(file.file.read().decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Upload must be valid JSON: {exc}",
            ) from exc
        try:
            dataset = Dataset.from_dict(payload)
            validate_dataset(dataset)
        except DatasetValidationError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
            ) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Invalid dataset schema: {exc}",
            ) from exc
    else:
        dataset = generate_dataset(
            settings,
            num_accounts=num_accounts,
            observation_days=observation_days,
        )

    model_exists = (settings.paths.models_dir / "metadata.json").exists()
    should_retrain = retrain or not model_exists
    service.reload(dataset, retrain=should_retrain)
    dataset.save(settings.paths.synthetic_dir / "dataset.json")
    return IngestResponse(
        status="ingested",
        accounts=len(dataset.accounts),
        devices=len(dataset.devices),
        ips=len(dataset.ips),
        transactions=len(dataset.transactions),
        scores_updated=len(dataset.accounts),
        retrained=should_retrain,
    )
