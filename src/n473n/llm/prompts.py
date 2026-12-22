"""Prompt construction for the investigation co-pilot."""

from __future__ import annotations

import json
from typing import Any


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:,.4f}"
    if isinstance(value, (list, tuple)):
        return ", ".join(str(item) for item in value)
    return str(value)


def build_investigation_prompt(context: dict[str, Any]) -> str:
    account = context["account"]
    behavior = context["behavior"]
    graph = context["graph"]
    subgraph = context["subgraph"]
    drivers = context["top_drivers"]

    driver_lines = "\n".join(
        f"- {item['feature']}: value={_fmt(item['value'])}, SHAP={_fmt(item['shap_value'])} "
        f"({item['direction']})"
        for item in drivers
    )
    evidence_lines = "\n".join(f"- {item}" for item in subgraph["evidence"]) or "- None"

    return f"""You are a senior financial-crime analyst assisting a compliance team.
You must reason only from the evidence below. Do not invent account facts, transactions,
parties, or legal conclusions. Distinguish a complicit syndicate node from an unwitting or
deceived victim when the evidence supports it; otherwise state that the assessment is unknown.

ACCOUNT
- Account: {account["account_id"]}
- Holder/type: {account["holder_type"]} / {account["account_type"]}
- Status: {account["status"]}; country: {account["country"]}; currency: {account["currency"]}
- Opened: {account["opened_at"]} (age {account["account_age_days"]:.0f} days)
- KYC risk tier: {account["kyc_risk_tier"]}; verified: {account["kyc_verified"]}
- Occupation: {account["occupation"]}; income band: {account["income_band"]}
- Devices/IPs: {account["device_count"]} device(s), {account["ip_count"]} IP address(es)

RISK
- Calibrated mule risk score: {context["risk_score"]:.4f} (threshold {context["threshold"]:.2f})
- Model: {context["model_name"] or "tree ensemble"}

BEHAVIORAL EVIDENCE
- Transactions: {behavior["txn_count_total"]:.0f} total, {behavior["in_count_total"]:.0f} in / {
        behavior["out_count_total"]:.0f} out
- Amounts: in={_fmt(behavior["in_amount_total"])}, out={_fmt(behavior["out_amount_total"])}, net={
        _fmt(behavior["net_amount"])
    }
- 24h velocity: {behavior["velocity_count_24h"]:.0f} transactions / {
        _fmt(behavior["velocity_amount_24h"])
    }
- 1h velocity: {behavior["velocity_count_1h"]:.0f} transactions / {
        _fmt(behavior["velocity_amount_1h"])
    }
- Median hold time before outbound: {_fmt(behavior["median_hold_time_hours"])} hours
- Pass-through ratio within 24h: {_fmt(behavior["pass_through_ratio_24h"])}
- Balance std/CV: {_fmt(behavior["balance_std"])} / {_fmt(behavior["balance_cv"])}
- Max drawdown: {_fmt(behavior["max_drawdown"])}; max gap: {_fmt(behavior["max_gap_days"])} days
- Days since last activity: {_fmt(behavior["days_since_last_activity"])}; active days: {
        _fmt(behavior["active_days"])
    }
- Large transactions (>= structuring threshold): {_fmt(behavior["large_txn_count"])}
- Sub-threshold transactions: {_fmt(behavior["sub_threshold_count"])}
- After-hours ratio: {_fmt(behavior["after_hours_ratio"])}

GRAPH EVIDENCE
- PageRank (amount/count): {_fmt(graph["pagerank"])} / {_fmt(graph["pagerank_count"])}
- Betweenness: {_fmt(graph["betweenness"])}
- In/out degree: {graph["in_degree"]:.0f}/{graph["out_degree"]:.0f}; in/out strength: {
        _fmt(graph["in_strength"])
    }/{_fmt(graph["out_strength"])}
- Louvain community size: {graph["community_size"]:.0f}; large-community flag: {
        graph["is_large_community"]
    }
- SCC size / cycle flags: {graph["scc_size"]:.0f} / {graph["has_cycle"]:.0f}; 2-cycles: {
        graph["two_cycle_count"]:.0f}; 3-cycles: {graph["three_cycle_count"]:.0f}
- Shared devices/IPs: {graph["shared_device_count"]:.0f}/{
        graph["shared_ip_count"]:.0f}; max device/IP account counts: {
        graph["max_device_account_count"]:.0f}/{graph["max_ip_account_count"]:.0f}
- Accounts sharing any device/IP with this account: {graph["shared_account_count"]:.0f}

SUBGRAPH SUMMARY
- Nodes: {subgraph["node_count"]} total ({subgraph["account_count"]} accounts, {
        subgraph["device_count"]
    } devices, {subgraph["ip_count"]} IPs)
- Edges: {subgraph["edge_count"]} total; transaction value in subgraph: {
        _fmt(subgraph["transaction_value"])
    }
- Top counterparties by value: {json.dumps(subgraph["top_counterparties"], default=_fmt)}
- Evidence notes: {evidence_lines}

TOP SHAP DRIVERS
{driver_lines}

TASKS
1. Write a concise risk narrative (120-260 words) explaining the observed pattern and why it may indicate money-mule activity.
2. State the most likely typology from: layering, smurfing, dormant_spike, shared_infrastructure, or mixed/complex.
3. Assess complicity as complicit_syndicate_node, unwitting_victim, deceived_victim, or unknown. Explicitly distinguish potential unwitting/deceived victims from complicit nodes.
4. Draft a SAR summary suitable for a compliance analyst, including observed behavior, amounts, timing, and why it warrants filing/review. Do not claim a filing has occurred.
5. Recommend 1-6 concrete next steps.

Return ONLY a JSON object with this schema:
{
        json.dumps(
            {
                "account_id": "string",
                "risk_narrative": "string",
                "typology": "string",
                "complicity_assessment": "complicit_syndicate_node | unwitting_victim | deceived_victim | unknown",
                "sar_summary": "string",
                "recommended_actions": ["string"],
                "confidence": "number 0-1",
                "key_evidence": ["string"],
                "needs_human_review": "boolean",
            },
            indent=2,
        )
    }
"""


def response_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "account_id": {"type": "string"},
            "risk_narrative": {"type": "string", "minLength": 80},
            "typology": {"type": "string"},
            "complicity_assessment": {
                "type": "string",
                "enum": [
                    "complicit_syndicate_node",
                    "unwitting_victim",
                    "deceived_victim",
                    "unknown",
                ],
            },
            "sar_summary": {"type": "string", "minLength": 80},
            "recommended_actions": {"type": "array", "items": {"type": "string"}, "minItems": 1},
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            "key_evidence": {"type": "array", "items": {"type": "string"}},
            "needs_human_review": {"type": "boolean"},
        },
        "required": [
            "account_id",
            "risk_narrative",
            "typology",
            "complicity_assessment",
            "sar_summary",
            "recommended_actions",
            "confidence",
        ],
    }
