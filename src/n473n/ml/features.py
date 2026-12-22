"""Behavioral, static, and graph feature assembly for mule-risk modeling."""

from __future__ import annotations

import bisect
import math
import statistics
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Iterable

import pandas as pd

from ..config import Settings
from ..graph.builder import TransactionGraph, build_graph
from ..graph.features import compute_graph_features
from ..ingestion.schemas import Dataset, Transaction


def _rolling_velocity(
    timestamps: list[datetime], amounts: list[float], window: timedelta
) -> tuple[int, float]:
    if not timestamps:
        return 0, 0.0
    order = sorted(range(len(timestamps)), key=lambda index: timestamps[index])
    ordered_times = [timestamps[index] for index in order]
    ordered_amounts = [amounts[index] for index in order]
    left = 0
    total = 0.0
    max_count = 0
    max_amount = 0.0
    for right, timestamp in enumerate(ordered_times):
        total += ordered_amounts[right]
        while timestamp - ordered_times[left] > window:
            total -= ordered_amounts[left]
            left += 1
        max_count = max(max_count, right - left + 1)
        max_amount = max(max_amount, total)
    return max_count, max_amount


def build_behavioral_features(
    dataset: Dataset,
    structuring_threshold: float = 10_000.0,
) -> pd.DataFrame:
    """Derive velocity, hold-time, balance, and activity features per account."""
    end = dataset.observation_end
    inbound: dict[str, list[Transaction]] = defaultdict(list)
    outbound: dict[str, list[Transaction]] = defaultdict(list)
    all_txns: dict[str, list[Transaction]] = defaultdict(list)
    for txn in dataset.transactions:
        inbound[txn.to_account_id].append(txn)
        outbound[txn.from_account_id].append(txn)
        all_txns[txn.from_account_id].append(txn)
        all_txns[txn.to_account_id].append(txn)

    rows: list[dict[str, float]] = []
    for account in dataset.accounts:
        account_id = account.account_id
        ins = sorted(inbound.get(account_id, []), key=lambda txn: txn.timestamp)
        outs = sorted(outbound.get(account_id, []), key=lambda txn: txn.timestamp)
        all_sorted = sorted(all_txns.get(account_id, []), key=lambda txn: txn.timestamp)

        in_counts_7d = sum(1 for txn in ins if txn.timestamp >= end - timedelta(days=7))
        out_counts_7d = sum(1 for txn in outs if txn.timestamp >= end - timedelta(days=7))
        in_amounts_7d = sum(txn.amount for txn in ins if txn.timestamp >= end - timedelta(days=7))
        out_amounts_7d = sum(txn.amount for txn in outs if txn.timestamp >= end - timedelta(days=7))
        in_counts_30d = sum(1 for txn in ins if txn.timestamp >= end - timedelta(days=30))
        out_counts_30d = sum(1 for txn in outs if txn.timestamp >= end - timedelta(days=30))

        times = [txn.timestamp for txn in all_sorted]
        amounts = [txn.amount for txn in all_sorted]
        velocity_count_1h, velocity_amount_1h = _rolling_velocity(
            times, amounts, timedelta(hours=1)
        )
        velocity_count_24h, velocity_amount_24h = _rolling_velocity(
            times, amounts, timedelta(hours=24)
        )

        outbound_times = [txn.timestamp for txn in outs]
        hold_times: list[float] = []
        pass_through_ratios: list[float] = []
        for txn in ins:
            position = bisect.bisect_left(outbound_times, txn.timestamp)
            if position < len(outbound_times):
                hold_times.append(
                    (outbound_times[position] - txn.timestamp).total_seconds() / 3600.0
                )
            cutoff = txn.timestamp + timedelta(hours=24)
            pass_through = sum(
                other.amount
                for other in outs
                if txn.timestamp <= other.timestamp <= cutoff
            )
            if txn.amount > 0:
                pass_through_ratios.append(min(pass_through / txn.amount, 5.0))
        median_hold = float(statistics.median(hold_times)) if hold_times else 0.0
        pass_through = (
            float(statistics.median(pass_through_ratios)) if pass_through_ratios else 0.0
        )

        balance_points: list[tuple[datetime, float]] = [
            (account.opened_at, account.opening_balance)
        ]
        for txn in all_sorted:
            delta = txn.amount if txn.to_account_id == account.account_id else -txn.amount
            balance_points.append((txn.timestamp, delta))
        balance_points.sort(key=lambda item: item[0])
        running = account.opening_balance
        balances = [running]
        for _, delta in balance_points[1:]:
            running += delta
            balances.append(running)
        balance_values = [value for _, value in balance_points]
        mean_balance = statistics.fmean(balances) if balances else 0.0
        std_balance = statistics.pstdev(balances) if len(balances) > 1 else 0.0
        cv = std_balance / abs(mean_balance) if mean_balance else 0.0
        peak = balances[0] if balances else 0.0
        max_drawdown = 0.0
        for value in balances:
            peak = max(peak, value)
            if peak > 0:
                max_drawdown = max(max_drawdown, (peak - value) / peak)

        gaps = [
            (later[0] - earlier[0]).total_seconds() / 86400
            for earlier, later in zip(balance_points, balance_points[1:])
        ]
        max_gap = max(gaps) if gaps else 0.0
        last_activity = max((txn.timestamp for txn in all_sorted), default=None)
        days_since_last = (end - last_activity).days if last_activity else (end - account.opened_at).days
        active_days = len({txn.timestamp.date() for txn in all_sorted})
        after_hours = sum(
            1
            for txn in all_sorted
            if txn.timestamp.hour >= 20 or txn.timestamp.hour < 6
        )
        after_hours_ratio = after_hours / len(all_sorted) if all_sorted else 0.0

        rows.append(
            {
                "txn_count_total": len(all_sorted),
                "in_count_total": len(ins),
                "out_count_total": len(outs),
                "in_amount_total": sum(txn.amount for txn in ins),
                "out_amount_total": sum(txn.amount for txn in outs),
                "net_amount": sum(txn.amount for txn in ins)
                - sum(txn.amount for txn in outs),
                "in_count_7d": in_counts_7d,
                "out_count_7d": out_counts_7d,
                "in_amount_7d": in_amounts_7d,
                "out_amount_7d": out_amounts_7d,
                "in_count_30d": in_counts_30d,
                "out_count_30d": out_counts_30d,
                "velocity_count_1h": velocity_count_1h,
                "velocity_amount_1h": velocity_amount_1h,
                "velocity_count_24h": velocity_count_24h,
                "velocity_amount_24h": velocity_amount_24h,
                "median_hold_time_hours": median_hold,
                "pass_through_ratio_24h": pass_through,
                "balance_std": std_balance,
                "balance_cv": cv,
                "max_drawdown": max_drawdown,
                "max_gap_days": max_gap,
                "days_since_last_activity": float(max(0, days_since_last)),
                "active_days": float(active_days),
                "unique_in_counterparties": float(len({txn.from_account_id for txn in ins})),
                "unique_out_counterparties": float(len({txn.to_account_id for txn in outs})),
                "avg_in_amount": float(statistics.fmean([txn.amount for txn in ins]))
                if ins
                else 0.0,
                "avg_out_amount": float(statistics.fmean([txn.amount for txn in outs]))
                if outs
                else 0.0,
                "large_txn_count": float(
                    sum(1 for txn in all_sorted if txn.amount >= structuring_threshold)
                ),
                "sub_threshold_count": float(
                    sum(1 for txn in all_sorted if txn.amount < structuring_threshold)
                ),
                "after_hours_ratio": after_hours_ratio,
            }
        )
    return pd.DataFrame(
        rows,
        index=pd.Index([account.account_id for account in dataset.accounts], name="account_id"),
    )


def build_static_features(dataset: Dataset, end: datetime | None = None) -> pd.DataFrame:
    """Build account-age and KYC-derived static features."""
    end = end or dataset.observation_end
    risk_scores = {"low": 0.0, "medium": 0.4, "high": 0.8}
    income_scores = {"lt_25k": 0, "25_50k": 1, "50_100k": 2, "gt_100k": 3}
    type_scores = {"checking": 0, "savings": 1, "business": 2, "joint": 3}
    status_scores = {"active": 0, "dormant": 1, "closed": 2}

    rows: list[dict[str, float]] = []
    for account in dataset.accounts:
        rows.append(
            {
                "account_id": account.account_id,
                "account_age_days": float(max(0, (end - account.opened_at).days)),
                "kyc_risk_score": risk_scores.get(account.kyc.risk_tier, 0.0),
                "kyc_verified": float(account.kyc.verified),
                "income_band_ordinal": float(
                    income_scores.get(account.kyc.income_band, 0)
                ),
                "account_type_ordinal": float(
                    type_scores.get(account.account_type, 0)
                ),
                "is_business": float(account.account_type == "business"),
                "is_joint": float(account.account_type == "joint"),
                "account_status_ordinal": float(
                    status_scores.get(account.status, 0)
                ),
            }
        )
    return pd.DataFrame(rows).set_index("account_id", drop=False)


def feature_columns(settings: Settings) -> list[str]:
    """Flatten configured feature groups, preserving order and removing duplicates."""
    columns: list[str] = []
    for group in settings.model.feature_groups.values():
        for column in group:
            if column not in columns:
                columns.append(column)
    return columns


def build_feature_matrix(
    dataset: Dataset,
    graph_features: pd.DataFrame,
    settings: Settings,
) -> pd.DataFrame:
    """Combine behavioral, static, and graph features into a model-ready matrix."""
    behavioral = build_behavioral_features(
        dataset, structuring_threshold=settings.generator.structuring_threshold
    )
    static = build_static_features(dataset)
    combined = behavioral.join(static, how="left").join(graph_features, how="left")
    columns = feature_columns(settings)
    missing = [column for column in columns if column not in combined.columns]
    if missing:
        raise ValueError(f"Missing engineered features: {missing}")
    return combined.reindex(columns=columns).fillna(0.0)


def build_all_features(
    dataset: Dataset, settings: Settings
) -> tuple[TransactionGraph, pd.DataFrame, pd.DataFrame]:
    """Build the graph and the complete account-level feature matrix."""
    graph = build_graph(dataset)
    graph_features = compute_graph_features(graph, seed=settings.seed)
    features = build_feature_matrix(dataset, graph_features, settings)
    return graph, graph_features, features
