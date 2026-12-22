"""Model training, calibration, and artifact persistence."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from ..config import Settings
from ..ingestion.pipeline import generate_or_load
from ..ingestion.schemas import Dataset
from .features import build_all_features


@dataclass
class ModelBundle:
    model: xgb.XGBClassifier
    calibrator: Any
    metadata: dict
    feature_columns: list[str]

    def score_frame(self, features: pd.DataFrame) -> pd.DataFrame:
        matrix = features.reindex(columns=self.feature_columns).fillna(0.0)
        matrix = matrix.replace([np.inf, -np.inf], 0.0)
        raw = self.model.predict_proba(matrix)[:, 1]
        calibrated = np.clip(apply_calibrator(self.calibrator, raw), 0.0, 1.0)
        return pd.DataFrame(
            {
                "raw_risk_score": raw,
                "mule_risk_score": calibrated,
            },
            index=features.index,
        )


def apply_calibrator(calibrator: Any, raw: np.ndarray) -> np.ndarray:
    values = np.asarray(raw, dtype=float)
    if isinstance(calibrator, LogisticRegression):
        return calibrator.predict(values.reshape(-1, 1))
    return calibrator.predict(values)


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    return value


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_jsonable(payload), indent=2, sort_keys=True, default=str),
        encoding="utf-8",
    )


def _split(
    features: pd.DataFrame,
    labels: np.ndarray,
    settings: Settings,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    test_size = settings.ml.test_size
    cal_size = settings.ml.calibration_size
    strat = labels if min(np.bincount(labels, minlength=2)) >= 2 else None

    X_temp, X_test, y_temp, y_test = train_test_split(
        features,
        labels,
        test_size=test_size,
        random_state=settings.ml.random_state,
        stratify=strat,
    )
    relative_cal = cal_size / (1.0 - test_size) if test_size < 1 else 0.0
    strat_temp = y_temp if min(np.bincount(y_temp, minlength=2)) >= 2 else None
    if relative_cal > 0 and len(y_temp) > 10:
        X_train, X_cal, y_train, y_cal = train_test_split(
            X_temp,
            y_temp,
            test_size=relative_cal,
            random_state=settings.ml.random_state,
            stratify=strat_temp,
        )
    else:
        X_train, X_cal, y_train, y_cal = X_temp, X_temp.iloc[:0], y_temp, y_temp[:0]
    return X_train, X_cal, X_test, y_train, y_cal, y_test


def _fit_calibrator(raw: np.ndarray, labels: np.ndarray, method: str) -> Any:
    if len(np.unique(labels)) < 2:
        return LogisticRegression(random_state=0).fit(raw.reshape(-1, 1), labels)
    if method == "isotonic" and min(np.bincount(labels, minlength=2)) >= 10:
        calibrator: Any = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        calibrator.fit(raw, labels)
        return calibrator
    calibrator = LogisticRegression(max_iter=1000, random_state=0)
    calibrator.fit(raw.reshape(-1, 1), labels)
    return calibrator


def _metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    predictions = (probabilities >= threshold).astype(int)
    output: dict[str, Any] = {
        "threshold": threshold,
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, predictions, labels=[0, 1]).tolist(),
    }
    if len(np.unique(y_true)) > 1:
        output["roc_auc"] = float(roc_auc_score(y_true, probabilities))
        output["pr_auc"] = float(average_precision_score(y_true, probabilities))
    else:
        output["roc_auc"] = None
        output["pr_auc"] = None
    return output


def _shap_summary(
    model: xgb.XGBClassifier,
    features: pd.DataFrame,
    sample_size: int,
    seed: int,
) -> dict[str, Any]:
    try:
        import shap

        sample = features.sample(n=min(sample_size, len(features)), random_state=seed)
        explainer = shap.TreeExplainer(model)
        values = explainer.shap_values(sample)
        if isinstance(values, list):
            values = values[1]
        values = np.asarray(values)
        if values.ndim == 3:
            values = values[:, :, 1]
        mean_abs = np.abs(values).mean(axis=0)
        order = np.argsort(mean_abs)[::-1]
        return {
            "method": "tree_shap_mean_abs",
            "sample_size": int(len(sample)),
            "features": [
                {"feature": str(features.columns[index]), "mean_abs_shap": float(mean_abs[index])}
                for index in order
            ],
        }
    except Exception as exc:  # pragma: no cover - depends on SHAP/xgboost versions
        importances = model.feature_importances_
        order = np.argsort(importances)[::-1]
        return {
            "method": "gain_fallback",
            "error": str(exc),
            "features": [
                {
                    "feature": str(features.columns[index]),
                    "mean_abs_shap": float(importances[index]),
                }
                for index in order
            ],
        }


def train_model(
    settings: Settings,
    dataset: Dataset | None = None,
    force_generate: bool = False,
) -> tuple[ModelBundle, dict[str, Any]]:
    """Train and calibrate the mule-risk model, persisting artifacts."""
    if dataset is None:
        dataset = generate_or_load(settings, force=force_generate)
    graph, graph_features, features = build_all_features(dataset, settings)
    labels_frame = pd.DataFrame(
        [
            {"account_id": label.account_id, "is_mule": int(label.is_mule)}
            for label in dataset.labels
        ]
    ).set_index("account_id")
    features = features.join(labels_frame, how="left")
    if features["is_mule"].isna().any():
        missing = features.index[features["is_mule"].isna()].tolist()[:5]
        raise ValueError(f"Accounts missing labels: {missing}")
    labels = features["is_mule"].astype(int).to_numpy()
    features = features.drop(columns=["is_mule"])
    features = features.replace([np.inf, -np.inf], 0.0).fillna(0.0)

    X_train, X_cal, X_test, y_train, y_cal, y_test = _split(features, labels, settings)

    positive_weight = settings.ml.scale_pos_weight
    if positive_weight == "auto":
        negatives = max(int((y_train == 0).sum()), 1)
        positives = max(int((y_train == 1).sum()), 1)
        scale_pos_weight: float | str = negatives / positives
    else:
        scale_pos_weight = float(positive_weight)

    model = xgb.XGBClassifier(
        n_estimators=settings.ml.n_estimators,
        max_depth=settings.ml.max_depth,
        learning_rate=settings.ml.learning_rate,
        subsample=settings.ml.subsample,
        colsample_bytree=settings.ml.colsample_bytree,
        min_child_weight=settings.ml.min_child_weight,
        reg_lambda=settings.ml.reg_lambda,
        objective="binary:logistic",
        eval_metric="aucpr",
        scale_pos_weight=scale_pos_weight,
        tree_method="hist",
        random_state=settings.ml.random_state,
        n_jobs=-1,
    )

    if settings.ml.smote and len(np.unique(y_train)) == 2:
        try:
            from imblearn.over_sampling import SMOTE

            smote = SMOTE(random_state=settings.ml.random_state)
            X_train, y_train = smote.fit_resample(X_train, y_train)
        except Exception:
            pass

    model.fit(X_train, y_train)

    if len(X_cal) > 0 and len(np.unique(y_cal)) > 0:
        raw_cal = model.predict_proba(X_cal)[:, 1]
        calibrator = _fit_calibrator(raw_cal, y_cal, settings.ml.calibration)
    else:
        calibrator = LogisticRegression(max_iter=1000).fit(
            model.predict_proba(X_train)[:, 1].reshape(-1, 1), y_train
        )

    test_raw = model.predict_proba(X_test)[:, 1] if len(X_test) else np.array([])
    test_prob = (
        np.clip(apply_calibrator(calibrator, test_raw), 0.0, 1.0) if len(test_raw) else np.array([])
    )
    threshold = settings.ml.threshold
    metrics = _metrics(y_test, test_prob, threshold) if len(y_test) else {}
    metrics_at_half = _metrics(y_test, test_prob, 0.5) if len(y_test) else {}

    shap_info = _shap_summary(
        model,
        X_test if len(X_test) else X_train,
        settings.model.shap_sample_size,
        settings.ml.random_state,
    )

    models_dir = settings.paths.models_dir
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / "xgbmodel.joblib"
    joblib.dump(model, model_path)
    joblib.dump(calibrator, models_dir / "calibrator.joblib")

    metadata = {
        "trained_at": datetime.now(UTC).isoformat(),
        "algorithm": settings.model.algorithm,
        "feature_columns": list(features.columns),
        "calibration": settings.ml.calibration,
        "calibrator_method": getattr(calibrator, "__class__", type(calibrator)).__name__,
        "scale_pos_weight": float(scale_pos_weight)
        if isinstance(scale_pos_weight, float)
        else scale_pos_weight,
        "params": {
            "n_estimators": settings.ml.n_estimators,
            "max_depth": settings.ml.max_depth,
            "learning_rate": settings.ml.learning_rate,
            "subsample": settings.ml.subsample,
            "colsample_bytree": settings.ml.colsample_bytree,
            "min_child_weight": settings.ml.min_child_weight,
            "reg_lambda": settings.ml.reg_lambda,
            "smote": settings.ml.smote,
        },
        "threshold": threshold,
        "metrics_at_threshold": metrics,
        "metrics_at_0_5": metrics_at_half,
        "shap": shap_info,
        "dataset": {
            "accounts": int(len(dataset.accounts)),
            "mules": int(sum(label.is_mule for label in dataset.labels)),
            "transactions": int(len(dataset.transactions)),
            "observation_start": dataset.observation_start.isoformat(),
            "observation_end": dataset.observation_end.isoformat(),
        },
        "splits": {
            "train": int(len(X_train)),
            "calibration": int(len(X_cal)),
            "test": int(len(X_test)),
        },
        "artifacts": {
            "model": str(model_path),
            "calibrator": str(models_dir / "calibrator.joblib"),
        },
    }
    _write_json(models_dir / "metadata.json", metadata)

    bundle = ModelBundle(
        model=model,
        calibrator=calibrator,
        metadata=metadata,
        feature_columns=list(features.columns),
    )
    return bundle, metadata
