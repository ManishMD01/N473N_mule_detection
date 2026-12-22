"""Heterogeneous NetworkX construction for accounts, devices, IPs, and transactions."""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from typing import Any

import networkx as nx

from ..ingestion.schemas import Dataset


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

    def subgraph(
        self, account_id: str, depth: int = 2
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Return a serializable node/edge subgraph around an account."""
        if account_id not in self._account_map:
            raise KeyError(f"unknown account: {account_id}")
        seen = {account_id}
        frontier = {account_id}
        for _ in range(max(0, depth)):
            next_frontier: set[str] = set()
            for frontier_account in frontier:
                next_frontier.update(self.projection.successors(frontier_account))
                next_frontier.update(self.projection.predecessors(frontier_account))
                for device_id in self._account_map[frontier_account].device_ids:
                    next_frontier.update(self.device_accounts.get(device_id, set()))
                for ip_id in self._account_map[frontier_account].ip_ids:
                    next_frontier.update(self.ip_accounts.get(ip_id, set()))
            next_frontier.discard(account_id)
            seen.update(next_frontier)
            frontier = next_frontier
            if not frontier:
                break

        nodes: list[dict[str, Any]] = []
        for account_id in sorted(seen):
            account = self._account_map[account_id]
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
        for device_id in sorted({d for a in seen for d in self._account_map[a].device_ids}):
            nodes.append({"id": device_id, "type": "device"})
        for ip_id in sorted({i for a in seen for i in self._account_map[a].ip_ids}):
            nodes.append({"id": ip_id, "type": "ip"})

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
        return nodes, edges


def build_graph(dataset: Dataset) -> TransactionGraph:
    """Convenience constructor for a :class:`TransactionGraph`."""
    return TransactionGraph(dataset)
