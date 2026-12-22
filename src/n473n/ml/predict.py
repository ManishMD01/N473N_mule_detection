"""Model loading and risk scoring."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from ..config import Settings
from ..ingestion.schemas import Dataset
from .features import build_all_features
from .train import ModelBundle


def load_model_bundle(settings: Settings) -> ModelBundle:
    models_dir = settings.paths.models_dir
    model_path = models_dir / "xgbmodel.joblib"
    calibrator_path = models_dir / "calibrator.joblib"
    metadata_path = models_dir / "metadata.json"
    for path in (model_path, calibrator_path, metadata_path):
        if not Path(path).exists():
            raise FileNotFoundError(
                f"Model artifacts not found at {path}. Run scripts/train_model.py first."
            )
    model = joblib.load(model_path)
    calibrator = joblib.load(calibrator_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    feature_columns = metadata["feature_columns"]
    return ModelBundle(
        model=model,
        calibrator=calibrator,
        metadata=metadata,
        feature_columns=list(feature_columns),
    )


def score_features(
    settings: Settings,
    features: pd.DataFrame,
    bundle: ModelBundle | None = None,
) -> pd.DataFrame:
    bundle = bundle or load_model_bundle(settings)
    scores = bundle.score_frame(features)
    scores["account_id"] = scores.index
    scores["threshold"] = settings.ml.threshold
    scores["flagged"] = scores["mule_risk_score"] >= settings.ml.threshold
    return scores.reset_index(drop=True)


def score_dataset(
    settings: Settings,
    dataset: Dataset,
    bundle: ModelBundle | None = None,
) -> tuple[pd.DataFrame, ModelBundle, pd.DataFrame]:
    """Score every account and return scores, bundle, and features."""
    bundle = bundle or load_model_bundle(settings)
    _, _, features = build_all_features(dataset, settings)
    scores = score_features(settings, features, bundle=bundle)
    return scores, bundle, features


def score_account(
    settings: Settings,
    dataset: Dataset,
    account_id: str,
    bundle: ModelBundle | None = None,
) -> dict[str, Any]:
    """Score a single account and return a serializable result."""
    if account_id not in {account.account_id for account in dataset.accounts}:
        raise KeyError(f"unknown account: {account_id}")
    scores, bundle, features = score_dataset(settings, dataset, bundle=bundle)
    match = scores[scores["account_id"] == account_id]
    if match.empty:
        raise KeyError(f"account not scored: {account_id}")
    result = match.iloc[0].to_dict()
    result["features"] = features.loc[account_id].to_dict()
    return result
