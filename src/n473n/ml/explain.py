"""SHAP explanations for account-level risk drivers."""

from __future__ import annotations

from typing import cast

import numpy as np
import pandas as pd

from .train import ModelBundle


def top_drivers(
    bundle: ModelBundle,
    feature_row: pd.Series,
    top_k: int = 8,
) -> list[dict[str, object]]:
    """Return the largest SHAP contributions for one account."""
    row = feature_row.reindex(bundle.feature_columns).fillna(0.0).to_frame().T
    try:
        import shap

        explainer = shap.TreeExplainer(bundle.model)
        values = explainer.shap_values(row)
        if isinstance(values, list):
            values = values[1] if len(values) == 2 else values[0]
        values = np.asarray(values)
        if values.ndim == 3:
            values = values[:, :, 1]
        if values.ndim == 3:
            values = values[0]
        if values.ndim == 2:
            values = values[0]
        shap_values = values.ravel()
        if len(shap_values) != len(bundle.feature_columns):
            raise ValueError("SHAP width does not match feature columns")
        records = [
            {
                "feature": feature,
                "value": float(feature_row.get(feature, 0.0)),
                "shap_value": float(shap_value),
                "abs_shap": abs(float(shap_value)),
                "direction": "increases_risk" if float(shap_value) >= 0 else "decreases_risk",
            }
            for feature, shap_value in zip(bundle.feature_columns, shap_values, strict=True)
        ]
        records.sort(key=lambda item: item["abs_shap"], reverse=True)
        return cast(list[dict[str, object]], records[:top_k])
    except Exception:
        importances = bundle.model.feature_importances_
        order = np.argsort(importances)[::-1][:top_k]
        return cast(
            list[dict[str, object]],
            [
                {
                    "feature": bundle.feature_columns[index],
                    "value": float(feature_row.get(bundle.feature_columns[index], 0.0)),
                    "shap_value": 0.0,
                    "abs_shap": float(importances[index]),
                    "direction": "model_gain",
                }
                for index in order
            ],
        )


def explain_accounts(
    bundle: ModelBundle,
    features: pd.DataFrame,
    top_k: int = 8,
) -> dict[str, list[dict[str, object]]]:
    """Compute top drivers for every account in a feature matrix."""
    return {
        str(account_id): top_drivers(bundle, features.loc[account_id], top_k=top_k)
        for account_id in features.index
    }
