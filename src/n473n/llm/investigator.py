"""LLM investigation orchestration with deterministic mock fallback."""

from __future__ import annotations

from typing import Any

import pandas as pd

from ..config import Settings
from ..graph.builder import TransactionGraph
from ..ingestion.schemas import Dataset
from ..ml.explain import top_drivers
from ..ml.train import ModelBundle
from ..store.repository import Repository
from .client import LLMError, MockLLMClient, create_llm_client
from .prompts import build_investigation_prompt, response_schema
from .schemas import InvestigationReport


class InvestigationSkipped(RuntimeError):
    """Raised when an account is below the investigation threshold."""


class InvestigationService:
    """Build evidence packs and produce structured risk narratives/SAR drafts."""

    def __init__(
        self,
        settings: Settings,
        dataset: Dataset,
        bundle: ModelBundle,
        graph: TransactionGraph,
        features: pd.DataFrame,
        scores: pd.DataFrame,
        repository: Repository,
        client: object | None = None,
    ) -> None:
        self.settings = settings
        self.dataset = dataset
        self.bundle = bundle
        self.graph = graph
        self.features = (
            features
            if features.index.name == "account_id"
            else features.set_index("account_id", drop=False)
        )
        self.scores = (
            scores
            if scores.index.name == "account_id"
            else scores.set_index("account_id")
        )
        self.repository = repository
        self.client = client or create_llm_client(settings)
        self._account_map = dataset.account_map()

    def investigate(
        self,
        account_id: str,
        force: bool = False,
    ) -> InvestigationReport:
        if account_id not in self.features.index:
            raise KeyError(f"unknown account: {account_id}")
        score = float(self.scores.loc[account_id, "mule_risk_score"])
        if score < self.settings.llm.trigger_threshold and not force:
            raise InvestigationSkipped(
                f"account {account_id} risk score {score:.3f} is below "
                f"threshold {self.settings.llm.trigger_threshold:.2f}"
            )

        cached = None if force else self.repository.get_report(account_id)
        if cached:
            try:
                return InvestigationReport.model_validate(cached)
            except Exception:
                pass

        context = self._build_context(account_id, score)
        try:
            if isinstance(self.client, MockLLMClient):
                raise LLMError("LLM client is in mock/fallback mode")
            payload = self.client.generate_json(  # type: ignore[attr-defined]
                build_investigation_prompt(context),
                response_schema(),
            )
            report = InvestigationReport.model_validate(payload)
            report.analysis_source = "llm"
            report.model_name = self.settings.llm.model
            report.fallback_reason = None
        except Exception as exc:
            report = self._mock_report(context, reason=str(exc))

        self.repository.save_report(account_id, report.model_dump(mode="json"))
        return report

    def _build_context(self, account_id: str, score: float) -> dict[str, Any]:
        account = self._account_map[account_id]
        feature = self.features.loc[account_id]
        drivers = top_drivers(
            self.bundle, feature, top_k=self.settings.model.shap_top_k
        )
        nodes, edges = self.graph.subgraph(account_id, depth=2)
        account_nodes = [node for node in nodes if node["type"] == "account"]
        device_nodes = [node for node in nodes if node["type"] == "device"]
        ip_nodes = [node for node in nodes if node["type"] == "ip"]
        transaction_edges = [
            edge for edge in edges if edge.get("type") == "transaction"
        ]

        counterparty_totals: dict[str, dict[str, float]] = {}
        for edge in transaction_edges:
            source = edge["source"]
            target = edge["target"]
            if source == account_id:
                other = target
                direction = "outbound"
            elif target == account_id:
                other = source
                direction = "inbound"
            else:
                continue
            bucket = counterparty_totals.setdefault(
                other,
                {"account_id": other, "inbound": 0.0, "outbound": 0.0, "transactions": 0.0},
            )
            bucket[direction] += float(edge.get("amount") or 0.0)
            bucket["transactions"] += 1.0
        top_counterparties = sorted(
            counterparty_totals.values(),
            key=lambda item: item["inbound"] + item["outbound"],
            reverse=True,
        )[:5]

        evidence_notes = [
            f"Subgraph contains {len(account_nodes)} accounts, "
            f"{len(device_nodes)} devices, and {len(ip_nodes)} IP addresses."
        ]
        if feature.get("shared_account_count", 0) > 0:
            evidence_notes.append(
                f"The account shares device/IP infrastructure with "
                f"{int(feature['shared_account_count'])} other account(s)."
            )
        if int(feature.get("has_cycle", 0)) == 1:
            evidence_notes.append(
                f"The account is in a strongly connected component of size "
                f"{int(feature['scc_size'])} with cycle motifs."
            )
        if float(feature.get("pass_through_ratio_24h", 0)) >= 0.5:
            evidence_notes.append(
                f"Median 24h pass-through ratio is "
                f"{float(feature['pass_through_ratio_24h']):.2f}."
            )
        if top_counterparties:
            evidence_notes.append(
                "Largest counterparties by value: "
                + "; ".join(
                    f"{item['account_id']} (in {item['inbound']:,.0f} / "
                    f"out {item['outbound']:,.0f})"
                    for item in top_counterparties[:3]
                )
                + "."
            )

        behavior = {
            key: float(feature.get(key, 0.0))
            for key in (
                "txn_count_total",
                "in_count_total",
                "out_count_total",
                "in_amount_total",
                "out_amount_total",
                "net_amount",
                "velocity_count_1h",
                "velocity_amount_1h",
                "velocity_count_24h",
                "velocity_amount_24h",
                "median_hold_time_hours",
                "pass_through_ratio_24h",
                "balance_std",
                "balance_cv",
                "max_drawdown",
                "max_gap_days",
                "days_since_last_activity",
                "active_days",
                "large_txn_count",
                "sub_threshold_count",
                "after_hours_ratio",
            )
        }
        graph_summary = {
            key: float(feature.get(key, 0.0))
            for key in (
                "pagerank",
                "pagerank_count",
                "betweenness",
                "in_degree",
                "out_degree",
                "in_strength",
                "out_strength",
                "community_size",
                "is_large_community",
                "scc_size",
                "has_cycle",
                "two_cycle_count",
                "three_cycle_count",
                "shared_device_count",
                "shared_ip_count",
                "max_device_account_count",
                "max_ip_account_count",
                "shared_account_count",
            )
        }
        return {
            "account": {
                "account_id": account_id,
                "holder_type": account.account_type,
                "account_type": account.account_type,
                "status": account.status,
                "country": account.country,
                "currency": account.currency,
                "opened_at": account.opened_at.isoformat(),
                "account_age_days": float(
                    (self.dataset.observation_end - account.opened_at).days
                ),
                "kyc_risk_tier": account.kyc.risk_tier,
                "kyc_verified": account.kyc.verified,
                "occupation": account.kyc.occupation,
                "income_band": account.kyc.income_band,
                "device_count": len(account.device_ids),
                "ip_count": len(account.ip_ids),
                "account_age_days_actual": float(
                    (self.dataset.observation_end - account.opened_at).days
                ),
            },
            "behavior": behavior,
            "graph": graph_summary,
            "subgraph": {
                "node_count": len(nodes),
                "account_count": len(account_nodes),
                "device_count": len(device_nodes),
                "ip_count": len(ip_nodes),
                "edge_count": len(edges),
                "transaction_count": len(transaction_edges),
                "transaction_value": float(
                    sum(float(edge.get("amount") or 0.0) for edge in transaction_edges)
                ),
                "top_counterparties": top_counterparties,
                "evidence": evidence_notes,
            },
            "top_drivers": drivers,
            "risk_score": score,
            "threshold": self.settings.llm.trigger_threshold,
            "model_name": self.bundle.metadata.get("trained_at", "trained model"),
        }

    def _mock_report(
        self,
        context: dict[str, Any],
        reason: str | None = None,
    ) -> InvestigationReport:
        behavior = context["behavior"]
        graph = context["graph"]
        account_id = context["account"]["account_id"]
        score = context["risk_score"]

        if graph["shared_device_count"] >= 2 or graph["shared_ip_count"] >= 2 or graph["shared_account_count"] >= 4:
            hypothesis = "shared_infrastructure"
        elif behavior["sub_threshold_count"] >= 5 and behavior["sub_threshold_count"] > 2 * max(
            behavior["large_txn_count"], 1.0
        ):
            hypothesis = "smurfing"
        elif (
            behavior["median_hold_time_hours"] < 24
            and behavior["pass_through_ratio_24h"] > 0.5
            and graph["out_degree"] >= 2
        ):
            hypothesis = "layering"
        elif behavior["max_gap_days"] >= 60 and behavior["velocity_count_24h"] >= 3:
            hypothesis = "dormant_spike"
        else:
            hypothesis = "mixed/complex"

        if hypothesis == "smurfing":
            complicity = "complicit_syndicate_node"
        elif hypothesis == "shared_infrastructure":
            complicity = (
                "complicit_syndicate_node"
                if graph["shared_account_count"] >= 4 and graph["out_degree"] >= 3
                else "unknown"
            )
        elif hypothesis == "layering":
            complicity = (
                "complicit_syndicate_node"
                if graph["shared_account_count"] >= 3 and graph["out_degree"] >= 3
                else "deceived_victim"
            )
        elif hypothesis == "dormant_spike":
            complicity = (
                "unwitting_victim" if behavior["max_gap_days"] >= 60 else "deceived_victim"
            )
        else:
            complicity = "unknown"

        driver_lines = "; ".join(
            f"{item['feature']} ({item['direction']}: {item['shap_value']:.3f})"
            for item in context["top_drivers"][:5]
        )
        narrative = (
            f"Account {account_id} has a calibrated mule risk score of {score:.3f}. "
            f"The transaction and graph evidence is most consistent with {hypothesis.replace('_', ' ')} "
            f"patterns: {behavior['txn_count_total']:.0f} transactions, "
            f"{behavior['in_count_total']:.0f} inbound and {behavior['out_count_total']:.0f} outbound, "
            f"with {behavior['velocity_count_24h']:.0f} activity in the last 24 hours. "
            f"The median hold time before outbound movement is "
            f"{behavior['median_hold_time_hours']:.2f} hours and the 24-hour pass-through ratio is "
            f"{behavior['pass_through_ratio_24h']:.2f}. Graph analysis shows PageRank "
            f"{graph['pagerank']:.4f}, betweenness {graph['betweenness']:.4f}, "
            f"{int(graph['in_degree'])} inbound and {int(graph['out_degree'])} outbound counterparties, "
            f"a community of {int(graph['community_size'])} accounts, and "
            f"{int(graph['shared_account_count'])} account(s) sharing device/IP infrastructure. "
            f"The strongest SHAP drivers are {driver_lines or 'no material drivers'}. "
            f"This pattern warrants scrutiny, but the account could represent a complicit syndicate "
            f"node or an unwitting/deceived participant; the evidence supports "
            f"{complicity.replace('_', ' ')} as the leading assessment. "
            f"A human analyst should validate the narrative before any enforcement action."
        )
        sar_summary = (
            f"Draft SAR summary for {account_id}. The account exhibits a risk score of "
            f"{score:.3f} and activity consistent with {hypothesis.replace('_', ' ')}. "
            f"It recorded {behavior['in_count_total']:.0f} inbound and "
            f"{behavior['out_count_total']:.0f} outbound transactions totaling "
            f"{behavior['in_amount_total']:,.2f} inbound and "
            f"{behavior['out_amount_total']:,.2f} outbound over the observation window. "
            f"Graph analysis identified {int(graph['shared_account_count'])} account(s) sharing "
            f"device/IP infrastructure, a community of {int(graph['community_size'])} accounts, "
            f"and cycle indicators: {int(graph['has_cycle'])}. "
            f"The leading complicity assessment is {complicity.replace('_', ' ')}. "
            f"This draft is provided for analyst review and has not been filed."
        )
        if complicity == "complicit_syndicate_node":
            actions = [
                "Prepare and file a SAR with the observed typology and linked-account indicators.",
                "Place a temporary hold or enhanced-monitoring review on the account.",
                "Map and monitor linked accounts, devices, and IPs for continuing flows.",
                "Share indicators with relevant compliance/partners and consider law-enforcement referral.",
            ]
        elif complicity in {"unwitting_victim", "deceived_victim"}:
            actions = [
                "Contact the account holder through verified, non-accusatory channels.",
                "Place a temporary hold and assist with funds-recovery or victim-support procedures.",
                "Open a fraud/account-takeover review and monitor linked accounts.",
                "File a SAR if the threshold and timing criteria are met.",
            ]
        else:
            actions = [
                "Enhance monitoring and re-score after a short observation window.",
                "Request additional KYC, device, and transaction-context information.",
                "Review linked accounts and shared infrastructure before any account action.",
                "File a SAR if suspicious activity persists or escalates.",
            ]
        confidence = min(
            0.9,
            max(0.55, 0.45 + 0.40 * score + 0.05 * min(graph["shared_account_count"], 4) / 4.0),
        )
        return InvestigationReport(
            account_id=account_id,
            risk_narrative=narrative,
            typology=hypothesis,
            complicity_assessment=complicity,
            sar_summary=sar_summary,
            recommended_actions=actions,
            confidence=round(confidence, 4),
            key_evidence=[
                f"Risk score {score:.3f} above threshold {context['threshold']:.2f}.",
                f"Hypothesis: {hypothesis}.",
                f"Complicity assessment: {complicity}.",
                f"Top drivers: {driver_lines or 'none'}",
                f"Shared accounts: {int(graph['shared_account_count'])}; community size: {int(graph['community_size'])}.",
            ],
            needs_human_review=True,
            analysis_source="mock",
            model_name=None,
            fallback_reason=reason,
        )
