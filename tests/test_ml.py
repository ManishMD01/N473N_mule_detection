from __future__ import annotations

import numpy as np

import pytest

from n473n.ml.explain import top_drivers
from n473n.ml.features import build_all_features
from n473n.ml.predict import score_features
from n473n.ml.train import train_model


def test_training_calibration_and_scoring(settings, dataset, trained):
    bundle, metadata = trained
    metrics = metadata["metrics_at_threshold"]
    assert {"precision", "recall", "f1", "roc_auc", "pr_auc"}.issubset(metrics)
    assert 0.0 <= metrics["precision"] <= 1.0
    assert 0.0 <= metrics["recall"] <= 1.0

    _, _, features = build_all_features(dataset, settings)
    assert len(features.columns) == len(bundle.feature_columns)
    assert features.index.name == "account_id"
    assert not features.isna().any().any()
    assert np.isfinite(features.to_numpy(dtype=float)).all()

    scores = score_features(settings, features, bundle=bundle)
    assert scores["mule_risk_score"].between(0.0, 1.0).all()
    assert scores["raw_risk_score"].between(0.0, 1.0).all()
    assert scores["flagged"].any()

    mule_id = next(
        label.account_id for label in dataset.labels if label.is_mule
    )
    drivers = top_drivers(bundle, features.loc[mule_id], top_k=8)
    assert len(drivers) == 8
    assert all(item["feature"] in bundle.feature_columns for item in drivers)
    assert any(item["shap_value"] != 0.0 for item in drivers)
    assert {item["direction"] for item in drivers} <= {
        "increases_risk",
        "decreases_risk",
        "model_gain",
    }


def test_model_reload(settings, dataset, trained):
    bundle, _ = trained
    reloaded, metadata = train_model(settings, dataset=dataset)
    assert reloaded.feature_columns == bundle.feature_columns
    assert "pr_auc" in metadata["metrics_at_threshold"]
