"""Heterogeneous NetworkX construction for accounts, devices, IPs, and transactions."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import combinations
from typing import Any

import networkx as nx

from ..ingestion.schemas import Dataset


@dataclass(frozen=True)
class SubgraphResult:
    """Serializable subgraph plus truncation metadata."""

    nodes: list[dict[str, Any]]
    edges: list[dict[str, Any]]
    truncated: bool
    max_nodes: int
    included_nodes: int


class TransactionGraph:
    """Build and query a heterogeneous transaction/entity graph."""

    def __init__(self, dataset: Dataset) -> None:
        self.dataset = dataset
        self.graph = nx.MultiDiGraph()
        self.projection = nx.DiGraph()
        self.undirected = nx.Graph()
        self.device_accounts: dict[str, set[str]] = defaultdict(set)
        self.ip_accounts: dict[str, set[str]] = defaultdict(set)
        self._account_map = dataset.account_map()
        self._build()

    def _build(self) -> None:
        for account in self.dataset.accounts:
            self.graph.add_node(
                account.account_id,
                type="account",
                account_type=account.account_type,
                status=account.status,
                country=account.country,
                kyc_risk_tier=account.kyc.risk_tier,
                opened_at=account.opened_at.isoformat(),
                opening_balance=account.opening_balance,
            )
            self.projection.add_node(account.account_id)
            self.undirected.add_node(account.account_id)
            for device_id in account.device_ids:
                self.graph.add_node(
                    device_id,
                    type="device",
                    device_type=self._device_type(device_id),
                )
                self.graph.add_edge(
                    account.account_id,
                    device_id,
                    key=f"member:{device_id}",
                    edge_type="shares_device",
                )
                self.device_accounts[device_id].add(account.account_id)
            for ip_id in account.ip_ids:
                self.graph.add_node(
                    ip_id,
                    type="ip",
                    country=self._ip_country(ip_id),
                )
                self.graph.add_edge(
                    account.account_id,
                    ip_id,
                    key=f"member:{ip_id}",
                    edge_type="shares_ip",
                )
                self.ip_accounts[ip_id].add(account.account_id)

        aggregated: dict[tuple[str, str], dict[str, Any]] = {}
        for txn in self.dataset.transactions:
            key = (txn.from_account_id, txn.to_account_id)
            bucket = aggregated.setdefault(
                key,
                {
                    "amount_sum": 0.0,
                    "count": 0,
                    "first_ts": txn.timestamp,
                    "last_ts": txn.timestamp,
                    "channels": set(),
                },
            )
            bucket["amount_sum"] += txn.amount
            bucket["count"] += 1
            bucket["first_ts"] = min(bucket["first_ts"], txn.timestamp)
            bucket["last_ts"] = max(bucket["last_ts"], txn.timestamp)
            bucket["channels"].add(txn.channel)
            self.graph.add_edge(
                txn.from_account_id,
                txn.to_account_id,
                key=txn.transaction_id,
                edge_type="transaction",
                amount=txn.amount,
                timestamp=txn.timestamp.isoformat(),
                channel=txn.channel,
            )

        for (source, destination), bucket in aggregated.items():
            self.projection.add_edge(
                source,
                destination,
                weight=bucket["count"],
                amount_sum=bucket["amount_sum"],
                first_ts=bucket["first_ts"].isoformat(),
                last_ts=bucket["last_ts"].isoformat(),
                channels="|".join(sorted(bucket["channels"])),
            )
            if self.undirected.has_edge(source, destination):
                self.undirected[source][destination]["weight"] += bucket["count"]
                self.undirected[source][destination]["amount_sum"] += bucket["amount_sum"]
            else:
                self.undirected.add_edge(
                    source,
                    destination,
                    weight=bucket["count"],
                    amount_sum=bucket["amount_sum"],
                    edge_type="transaction",
                )

        shared_weights: dict[frozenset[str], int] = defaultdict(int)
        for members in self.device_accounts.values():
            if len(members) > 1:
                for left, right in combinations(members, 2):
                    shared_weights[frozenset((left, right))] += 1
        for members in self.ip_accounts.values():
            if len(members) > 1:
                for left, right in combinations(members, 2):
                    shared_weights[frozenset((left, right))] += 1
        for pair, weight in shared_weights.items():
            left, right = tuple(pair)
            if self.undirected.has_edge(left, right):
                self.undirected[left][right]["weight"] += weight
                self.undirected[left][right]["shared_infrastructure"] = True
            else:
                self.undirected.add_edge(
                    left,
                    right,
                    weight=weight,
                    edge_type="shared_infrastructure",
                    shared_infrastructure=True,
                )

    def _device_type(self, device_id: str) -> str:
        for account in self.dataset.accounts:
            if device_id in account.device_ids:
                for device in self.dataset.devices:
                    if device.device_id == device_id:
                        return device.device_type
        return "unknown"

    def _ip_country(self, ip_id: str) -> str:
        for ip in self.dataset.ips:
            if ip.ip_id == ip_id:
                return ip.country
        return "Unknown"

    def _node_score(self, node: str) -> float:
        """Rank nodes so bounded subgraphs retain the most connected entities."""
        if node in self._account_map:
            try:
                return float(self.projection.degree(node, weight="weight"))
            except (KeyError, TypeError):
                return 1.0
        if node in self.device_accounts:
            return float(len(self.device_accounts[node]))
        if node in self.ip_accounts:
            return float(len(self.ip_accounts[node]))
        return 0.0

    def _neighbors(self, node: str) -> set[str]:
        """Return heterogeneous neighbors, including device/IP entities."""
        account = self._account_map.get(node)
        if account is not None:
            neighbors = set(self.projection.successors(node))
            neighbors.update(self.projection.predecessors(node))
            neighbors.update(account.device_ids)
            neighbors.update(account.ip_ids)
            return neighbors
        if node in self.device_accounts:
            return set(self.device_accounts[node])
        if node in self.ip_accounts:
            return set(self.ip_accounts[node])
        return set()

    def _reachable(self, account_id: str, depth: int) -> set[str]:
        seen = {account_id}
        frontier = {account_id}
        for _ in range(max(0, depth)):
            next_frontier: set[str] = set()
            for node in frontier:
                next_frontier.update(self._neighbors(node))
            next_frontier.discard(account_id)
            seen.update(next_frontier)
            frontier = next_frontier
            if not frontier:
                break
        return seen

    def _bounded_reachable(
        self, account_id: str, depth: int, max_nodes: int
    ) -> tuple[set[str], bool]:
        """Expand by distance, then by connectivity score, up to ``max_nodes``."""
        if max_nodes < 1:
            raise ValueError("max_nodes must be at least 1")
        selected = {account_id}
        if max_nodes == 1:
            return selected, False

        enqueued = {account_id}
        expanded: set[str] = set()
        heap: list[tuple[int, float, str]] = [
            (0, -self._node_score(account_id), account_id)
        ]
        truncated = False
        while heap:
            if len(selected) >= max_nodes:
                truncated = True
                break
            distance, _negative_score, node = heappop(heap)
            if node in expanded:
                continue
            expanded.add(node)
            if node not in selected:
                selected.add(node)
            if distance >= depth:
                continue
            for neighbor in self._neighbors(node):
                if neighbor not in selected and neighbor not in enqueued:
                    enqueued.add(neighbor)
                    heappush(
                        heap,
                        (distance + 1, -self._node_score(neighbor), neighbor),
                    )
        return selected, truncated

    def _build_nodes(self, seen: set[str]) -> list[dict[str, Any]]:
        nodes: list[dict[str, Any]] = []
        for node_id in sorted(seen):
            account = self._account_map.get(node_id)
            if account is not None:
                nodes.append(
                    {
                        "id": account.account_id,
                        "type": "account",
                        "account_type": account.account_type,
                        "status": account.status,
                        "country": account.country,
                        "kyc_risk_tier": account.kyc.risk_tier,
                        "opened_at": account.opened_at.isoformat(),
                    }
                )
            elif node_id in self.device_accounts:
                nodes.append({"id": node_id, "type": "device"})
            elif node_id in self.ip_accounts:
                nodes.append({"id": node_id, "type": "ip"})
        return nodes

    def _build_edges(self, seen: set[str]) -> list[dict[str, Any]]:
        edges: list[dict[str, Any]] = []
        for source, destination, key, data in self.graph.edges(keys=True, data=True):
            if source in seen and destination in seen:
                edges.append(
                    {
                        "source": source,
                        "target": destination,
                        "key": key,
                        "type": data.get("edge_type", "edge"),
                        "amount": data.get("amount"),
                        "timestamp": data.get("timestamp"),
                        "channel": data.get("channel"),
                    }
                )
        return edges

    def subgraph_detail(
        self,
        account_id: str,
        depth: int = 2,
        max_nodes: int = 300,
    ) -> SubgraphResult:
        """Return a bounded heterogeneous subgraph and truncation metadata."""
        if account_id not in self._account_map:
            raise KeyError(f"unknown account: {account_id}")
        seen, truncated = self._bounded_reachable(account_id, depth, max_nodes)
        return SubgraphResult(
            nodes=self._build_nodes(seen),
            edges=self._build_edges(seen),
            truncated=truncated,
            max_nodes=max_nodes,
            included_nodes=len(seen),
        )

    def subgraph(
        self,
        account_id: str,
        depth: int = 2,
        max_nodes: int = 300,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Return a serializable node/edge subgraph around an account."""
        result = self.subgraph_detail(
            account_id, depth=depth, max_nodes=max_nodes
        )
        return result.nodes, result.edges


def build_graph(dataset: Dataset) -> TransactionGraph:
    """Convenience constructor for a :class:`TransactionGraph`."""
    return TransactionGraph(dataset)
