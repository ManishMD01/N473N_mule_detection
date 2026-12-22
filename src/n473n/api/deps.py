"""Service orchestration for the API and dashboard."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any

import pandas as pd
from fastapi import Request

from ..config import Settings
from ..graph.builder import TransactionGraph
from ..ingestion.pipeline import generate_or_load
from ..ingestion.schemas import Dataset
from ..llm.investigator import InvestigationService
from ..ml.explain import top_drivers
from ..ml.features import build_all_features
from ..ml.predict import load_model_bundle, score_features
from ..ml.train import ModelBundle, train_model
from ..store.repository import Repository


def _account_summary(account: Any, dataset: Dataset) -> dict[str, Any]:
    return {
        "account_id": account.account_id,
        "account_type": account.account_type,
        "status": account.status,
        "country": account.country,
        "currency": account.currency,
        "opened_at": account.opened_at.isoformat(),
        "account_age_days": float(max(0, (dataset.observation_end - account.opened_at).days)),
        "kyc_risk_tier": account.kyc.risk_tier,
        "kyc_verified": account.kyc.verified,
        "occupation": account.kyc.occupation,
        "income_band": account.kyc.income_band,
        "device_count": len(account.device_ids),
        "ip_count": len(account.ip_ids),
    }


@dataclass
class PlatformService:
    settings: Settings
    dataset: Dataset
    bundle: ModelBundle
    graph: TransactionGraph
    graph_features: pd.DataFrame
    features: pd.DataFrame
    scores: pd.DataFrame
    scores_df: pd.DataFrame
    repository: Repository
    investigator: InvestigationService
    _lock: threading.RLock

    @classmethod
    def build(
        cls,
        settings: Settings,
        dataset: Dataset | None = None,
        retrain: bool = False,
    ) -> PlatformService:
        dataset = dataset or generate_or_load(settings)
        bundle = None
        if retrain:
            bundle, _ = train_model(settings, dataset=dataset)
        else:
            try:
                bundle = load_model_bundle(settings)
            except FileNotFoundError:
                bundle, _ = train_model(settings, dataset=dataset)
        graph, graph_features, features = build_all_features(dataset, settings)
        scores_df = score_features(settings, features, bundle=bundle)
        repository = Repository(settings.paths.reports_dir / "platform.db")
        repository.save_scores(scores_df)
        service = cls(
            settings=settings,
            dataset=dataset,
            bundle=bundle,
            graph=graph,
            graph_features=graph_features,
            features=features,
            scores=scores_df.set_index("account_id"),
            scores_df=scores_df,
            repository=repository,
            investigator=InvestigationService(
                settings=settings,
                dataset=dataset,
                bundle=bundle,
                graph=graph,
                features=features,
                scores=scores_df.set_index("account_id"),
                repository=repository,
            ),
            _lock=threading.RLock(),
        )
        return service

    def reload(
        self,
        dataset: Dataset,
        retrain: bool = False,
    ) -> None:
        with self._lock:
            if retrain:
                self.bundle, _ = train_model(self.settings, dataset=dataset)
            else:
                try:
                    self.bundle = load_model_bundle(self.settings)
                except FileNotFoundError:
                    self.bundle, _ = train_model(self.settings, dataset=dataset)
            self.graph, self.graph_features, features = build_all_features(dataset, self.settings)
            scores_df = score_features(self.settings, features, bundle=self.bundle)
            self.dataset = dataset
            self.features = features
            self.scores = scores_df.set_index("account_id")
            self.scores_df = scores_df
            self.repository.save_scores(scores_df)
            self.investigator = InvestigationService(
                settings=self.settings,
                dataset=dataset,
                bundle=self.bundle,
                graph=self.graph,
                features=features,
                scores=scores_df.set_index("account_id"),
                repository=self.repository,
            )

    def score_account(self, account_id: str) -> dict[str, Any]:
        if account_id not in self.features.index:
            raise KeyError(f"unknown account: {account_id}")
        feature = self.features.loc[account_id]
        score = self.scores.loc[account_id]
        drivers = top_drivers(
            self.bundle,
            feature,
            top_k=self.settings.model.shap_top_k,
        )
        account = self.dataset.account_map()[account_id]
        return {
            "account_id": account_id,
            "mule_risk_score": float(score["mule_risk_score"]),
            "raw_risk_score": float(score["raw_risk_score"]),
            "threshold": float(score["threshold"]),
            "flagged": bool(score["flagged"]),
            "account": _account_summary(account, self.dataset),
            "features": {key: float(value) for key, value in feature.items()},
            "top_drivers": drivers,
        }

    def network(
        self,
        account_id: str,
        depth: int = 2,
        max_nodes: int = 300,
    ) -> dict[str, Any]:
        if account_id not in self.features.index:
            raise KeyError(f"unknown account: {account_id}")
        result = self.graph.subgraph_detail(
            account_id,
            depth=max(0, min(depth, 3)),
            max_nodes=max_nodes,
        )
        feature = self.features.loc[account_id]
        return {
            "account_id": account_id,
            "depth": int(depth),
            "mule_risk_score": float(self.scores.loc[account_id, "mule_risk_score"]),
            "community_size": int(feature.get("community_size", 0)),
            "nodes": result.nodes,
            "edges": result.edges,
            "truncated": result.truncated,
            "max_nodes": result.max_nodes,
            "included_nodes": result.included_nodes,
        }

    def investigate(self, account_id: str, force: bool = False) -> dict[str, Any]:
        report = self.investigator.investigate(account_id, force=force)
        return {
            "report": report.model_dump(mode="json"),
            "risk_score": float(self.scores.loc[account_id, "mule_risk_score"]),
            "threshold": float(self.settings.llm.trigger_threshold),
            "forced": bool(force),
        }

    def flagged_accounts(
        self, threshold: float | None = None, limit: int = 100
    ) -> list[dict[str, Any]]:
        threshold = self.settings.ml.threshold if threshold is None else threshold
        subset = self.scores_df[self.scores_df["mule_risk_score"] >= threshold].sort_values(
            "mule_risk_score", ascending=False
        )
        results: list[dict[str, Any]] = []
        for rank, (_, row) in enumerate(subset.head(limit).iterrows(), start=1):
            account_id = str(row["account_id"])
            account = self.dataset.account_map()[account_id]
            drivers = top_drivers(
                self.bundle,
                self.features.loc[account_id],
                top_k=1,
            )
            results.append(
                {
                    "rank": rank,
                    "account_id": account_id,
                    "mule_risk_score": float(row["mule_risk_score"]),
                    "account": _account_summary(account, self.dataset),
                    "top_driver": drivers[0]["feature"] if drivers else None,
                }
            )
        return results

    def health(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "model_loaded": True,
            "accounts": int(len(self.dataset.accounts)),
            "transactions": int(len(self.dataset.transactions)),
            "flagged_count": int(
                (self.scores_df["mule_risk_score"] >= self.settings.ml.threshold).sum()
            ),
            "threshold": float(self.settings.ml.threshold),
            "data_dir": str(self.settings.paths.data_dir),
            "models_dir": str(self.settings.paths.models_dir),
        }


def get_service(request: Request) -> PlatformService:
    return request.app.state.service
