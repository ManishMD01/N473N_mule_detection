#!/usr/bin/env python3
"""Train and calibrate the mule-risk model."""

from __future__ import annotations

import argparse
import dataclasses

from n473n.config import load_settings
from n473n.ingestion.generator import generate_dataset
from n473n.ingestion.pipeline import dataset_path, generate_or_load
from n473n.ml.train import train_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--accounts", type=int, default=None)
    parser.add_argument("--days", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--regenerate", action="store_true")
    parser.add_argument("--smote", action="store_true", help="Use SMOTE on the training split")
    args = parser.parse_args()

    settings = load_settings()
    if args.smote:
        settings = dataclasses.replace(
            settings, ml=dataclasses.replace(settings.ml, smote=True)
        )

    if args.regenerate or args.accounts or not dataset_path(settings).exists():
        dataset = generate_dataset(
            settings,
            seed=args.seed,
            num_accounts=args.accounts,
            observation_days=args.days,
        )
    else:
        dataset = generate_or_load(settings)

    bundle, metadata = train_model(settings, dataset=dataset)
    print(f"Artifacts: {settings.paths.models_dir}")
    print(f"Features: {len(bundle.feature_columns)}")
    print(f"Split sizes: {metadata['splits']}")
    print(f"Metrics at threshold {metadata['threshold']:.2f}:")
    for key, value in metadata["metrics_at_threshold"].items():
        print(f"  {key}: {value}")
    print(f"Top SHAP features: {metadata['shap']['features'][:5]}")


if __name__ == "__main__":
    main()
