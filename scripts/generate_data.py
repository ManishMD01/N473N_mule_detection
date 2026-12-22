#!/usr/bin/env python3
"""Generate and persist a synthetic mule-detection dataset."""

from __future__ import annotations

import argparse

from n473n.config import load_settings
from n473n.ingestion.generator import generate_dataset
from n473n.ingestion.pipeline import dataset_path
from n473n.ingestion.schemas import Dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--accounts", type=int, default=None)
    parser.add_argument("--days", type=int, default=None)
    parser.add_argument("--mule-ratio", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--force", action="store_true", help="Overwrite the existing dataset")
    args = parser.parse_args()

    settings = load_settings()
    if args.force or not dataset_path(settings).exists():
        dataset = generate_dataset(
            settings,
            seed=args.seed,
            num_accounts=args.accounts,
            observation_days=args.days,
            mule_ratio=args.mule_ratio,
        )
        dataset.save(dataset_path(settings))
    else:
        dataset = Dataset.load(dataset_path(settings))

    mule_count = sum(1 for label in dataset.labels if label.is_mule)
    print(f"Dataset: {dataset_path(settings)}")
    print(f"Accounts: {len(dataset.accounts)} (mules: {mule_count})")
    print(f"Devices: {len(dataset.devices)}  IPs: {len(dataset.ips)}")
    print(f"Transactions: {len(dataset.transactions)}")
    print(f"Observation: {dataset.observation_start.date()} .. {dataset.observation_end.date()}")


if __name__ == "__main__":
    main()
