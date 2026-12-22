#!/usr/bin/env python3
"""End-to-end demo: train, score, inspect the top account, and generate a report."""

from __future__ import annotations

import argparse

from n473n.api.deps import PlatformService
from n473n.config import load_settings
from n473n.ingestion.generator import generate_dataset
from n473n.ingestion.pipeline import dataset_path, generate_or_load
from n473n.llm.schemas import InvestigationReport
from n473n.ml.train import train_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--accounts", type=int, default=400)
    parser.add_argument("--days", type=int, default=150)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--regenerate", action="store_true")
    args = parser.parse_args()

    settings = load_settings()
    if args.regenerate or not dataset_path(settings).exists():
        dataset = generate_dataset(
            settings,
            seed=args.seed,
            num_accounts=args.accounts,
            observation_days=args.days,
        )
        dataset.save(dataset_path(settings))
    else:
        dataset = generate_or_load(settings)

    print("Training model...")
    bundle, metadata = train_model(settings, dataset=dataset)
    print(f"PR-AUC: {metadata['metrics_at_threshold'].get('pr_auc')}")
    print(
        f"Recall at {metadata['threshold']:.2f}: {metadata['metrics_at_threshold'].get('recall')}"
    )

    service = PlatformService.build(settings, dataset=dataset)
    flagged = service.flagged_accounts(threshold=settings.ml.threshold, limit=5)
    if not flagged:
        print("No flagged accounts; try regenerating with a different seed.")
        return
    account_id = flagged[0]["account_id"]
    print(
        f"\nTop flagged account: {account_id} "
        f"(score {flagged[0]['mule_risk_score']:.3f}, "
        f"top driver: {flagged[0]['top_driver']})"
    )
    result = service.investigate(account_id, force=True)
    report = InvestigationReport.model_validate(result["report"])
    print(f"Analysis source: {report.analysis_source}")
    print(f"Typology: {report.typology}")
    print(f"Complicity: {report.complicity_assessment}")
    print(f"Confidence: {report.confidence:.2%}")
    print(f"\nNarrative:\n{report.risk_narrative}")
    print(f"\nSAR draft:\n{report.sar_summary}")
    print("\nRecommended actions:")
    for action in report.recommended_actions:
        print(f"- {action}")


if __name__ == "__main__":
    main()
