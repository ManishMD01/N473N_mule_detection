"""Structural graph features: centrality, communities, SCCs, cycles, and shared infrastructure."""

from __future__ import annotations

from collections import Counter, defaultdict

import networkx as nx
import pandas as pd

from .builder import TransactionGraph


def _pagerank(graph: nx.DiGraph, weight: str | None) -> dict[str, float]:
    if graph.number_of_edges() == 0:
        count = max(graph.number_of_nodes(), 1)
        return {node: 1.0 / count for node in graph.nodes}
    try:
        return nx.pagerank(graph, weight=weight, alpha=0.85, max_iter=1_000, tol=1e-8)
    except nx.PowerIterationFailedConvergence:
        return nx.pagerank(graph, weight=weight, max_iter=10_000, tol=1e-6)


def compute_graph_features(graph: TransactionGraph, seed: int = 42) -> pd.DataFrame:
    """Compute one row per account with structural and motif features."""
    projection = graph.projection
    accounts = list(projection.nodes)
    index = pd.Index(accounts, name="account_id")

    pagerank_amount = _pagerank(projection, "amount_sum")
    pagerank_count = _pagerank(projection, "weight")
    betweenness = nx.betweenness_centrality(projection, normalized=True, weight=None)
    in_degree = dict(projection.in_degree())
    out_degree = dict(projection.out_degree())
    in_strength = {
        node: float(
            sum(
                edge.get("amount_sum", 0.0)
                for _, _, edge in projection.in_edges(node, data=True)
            )
        )
        for node in accounts
    }
    out_strength = {
        node: float(
            sum(
                edge.get("amount_sum", 0.0)
                for _, _, edge in projection.out_edges(node, data=True)
            )
        )
        for node in accounts
    }

    communities = sorted(
        nx.community.louvain_communities(graph.undirected, weight="weight", seed=seed),
        key=len,
        reverse=True,
    )
    community_of: dict[str, int] = {}
    community_size = {node: 1 for node in accounts}
    for community_id, members in enumerate(communities):
        for node in members:
            community_of[node] = community_id
            community_size[node] = len(members)

    scc_size = {node: 1 for node in accounts}
    for component in nx.strongly_connected_components(projection):
        for node in component:
            scc_size[node] = len(component)

    successors = {node: set(projection.successors(node)) for node in accounts}
    two_cycles = {node: 0 for node in accounts}
    three_cycles = {node: 0 for node in accounts}
    for node in accounts:
        for successor in successors[node]:
            if projection.has_edge(successor, node):
                two_cycles[node] += 1
        seen = set()
        for middle in successors[node]:
            for target in successors.get(middle, set()):
                if target == node or target == middle or target in seen:
                    continue
                if target in successors[node] and projection.has_edge(target, node):
                    seen.add(target)
                    three_cycles[node] += 1

    device_counts = {device: len(members) for device, members in graph.device_accounts.items()}
    ip_counts = {ip: len(members) for ip, members in graph.ip_accounts.items()}
    account_map = graph.dataset.account_map()
    shared_device_count: dict[str, int] = defaultdict(int)
    shared_ip_count: dict[str, int] = defaultdict(int)
    max_device_account_count: dict[str, int] = defaultdict(int)
    max_ip_account_count: dict[str, int] = defaultdict(int)
    shared_accounts: dict[str, set[str]] = defaultdict(set)
    for account_id in accounts:
        account = account_map[account_id]
        for device_id in account.device_ids:
            count = device_counts.get(device_id, 1)
            if count > 1:
                shared_device_count[account_id] += 1
                max_device_account_count[account_id] = max(max_device_account_count[account_id], count)
                shared_accounts[account_id].update(graph.device_accounts[device_id])
        for ip_id in account.ip_ids:
            count = ip_counts.get(ip_id, 1)
            if count > 1:
                shared_ip_count[account_id] += 1
                max_ip_account_count[account_id] = max(max_ip_account_count[account_id], count)
                shared_accounts[account_id].update(graph.ip_accounts[ip_id])
        shared_accounts[account_id].discard(account_id)

    frame = pd.DataFrame(index=index)
    frame["pagerank"] = pd.Series(pagerank_amount).reindex(accounts)
    frame["pagerank_count"] = pd.Series(pagerank_count).reindex(accounts)
    frame["betweenness"] = pd.Series(betweenness).reindex(accounts)
    frame["in_degree"] = pd.Series(in_degree).reindex(accounts)
    frame["out_degree"] = pd.Series(out_degree).reindex(accounts)
    frame["in_strength"] = pd.Series(in_strength).reindex(accounts)
    frame["out_strength"] = pd.Series(out_strength).reindex(accounts)
    frame["in_out_degree_ratio"] = frame["in_degree"] / frame["out_degree"].clip(lower=1)
    frame["in_out_weight_ratio"] = frame["in_strength"] / frame["out_strength"].clip(lower=1)
    frame["community_id"] = pd.Series(community_of).reindex(accounts).fillna(-1).astype(int)
    frame["community_size"] = pd.Series(community_size).reindex(accounts).fillna(0).astype(int)
    frame["is_large_community"] = (frame["community_size"] >= 5).astype(int)
    frame["scc_size"] = pd.Series(scc_size).reindex(accounts).fillna(1).astype(int)
    frame["has_cycle"] = (frame["scc_size"] > 1).astype(int)
    frame["two_cycle_count"] = pd.Series(two_cycles).reindex(accounts).fillna(0).astype(int)
    frame["three_cycle_count"] = pd.Series(three_cycles).reindex(accounts).fillna(0).astype(int)
    frame["fan_in"] = frame["in_degree"]
    frame["fan_out"] = frame["out_degree"]
    frame["shared_device_count"] = pd.Series(shared_device_count).reindex(accounts).fillna(0).astype(int)
    frame["shared_ip_count"] = pd.Series(shared_ip_count).reindex(accounts).fillna(0).astype(int)
    frame["max_device_account_count"] = (
        pd.Series(max_device_account_count).reindex(accounts).fillna(1).astype(int)
    )
    frame["max_ip_account_count"] = (
        pd.Series(max_ip_account_count).reindex(accounts).fillna(1).astype(int)
    )
    frame["shared_account_count"] = pd.Series(
        {account: len(members) for account, members in shared_accounts.items()}
    ).reindex(accounts).fillna(0).astype(int)
    return frame.astype(float)


def graph_feature_columns() -> list[str]:
    """Return the graph feature names in canonical order."""
    return [
        "pagerank",
        "pagerank_count",
        "betweenness",
        "in_degree",
        "out_degree",
        "in_strength",
        "out_strength",
        "in_out_degree_ratio",
        "in_out_weight_ratio",
        "community_id",
        "community_size",
        "is_large_community",
        "scc_size",
        "has_cycle",
        "two_cycle_count",
        "three_cycle_count",
        "fan_in",
        "fan_out",
        "shared_device_count",
        "shared_ip_count",
        "max_device_account_count",
        "max_ip_account_count",
        "shared_account_count",
    ]
