"""Dataset ingestion and artifact persistence helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..config import Settings
from .generator import generate_dataset
from .schemas import Dataset


def dataset_path(settings: Settings) -> Path:
    return settings.paths.synthetic_dir / "dataset.json"


def generate_or_load(settings: Settings, force: bool = False) -> Dataset:
    """Load the synthetic dataset, generating it when absent or forced."""
    path = dataset_path(settings)
    if force or not path.exists():
        dataset = generate_dataset(settings)
        dataset.save(path)
        return dataset
    return Dataset.load(path)


def ingest_payload(payload: Any, settings: Settings) -> Dataset:
    """Validate and persist an externally supplied dataset payload."""
    if isinstance(payload, Dataset):
        dataset = payload
    elif isinstance(payload, Path):
        dataset = Dataset.load(payload)
    elif isinstance(payload, str):
        source = Path(payload)
        if source.exists():
            dataset = Dataset.load(source)
        else:
            dataset = Dataset.from_dict(json.loads(payload))
    elif isinstance(payload, dict):
        dataset = Dataset.from_dict(payload)
    else:
        raise TypeError("payload must be a Dataset, mapping, JSON string, or path-like object")
    path = settings.paths.synthetic_dir / "dataset.json"
    dataset.save(path)
    return dataset


def load_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: str | Path, payload: dict | list) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8")


def generate_synthetic(settings: Settings, force: bool = False) -> Dataset:
    """Generate a fresh synthetic dataset and persist it."""
    return generate_or_load(settings, force=force)
