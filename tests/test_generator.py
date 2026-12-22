from __future__ import annotations

import pytest

from n473n.graph.builder import build_graph
from n473n.graph.features import compute_graph_features
from n473n.ingestion.generator import generate_dataset
from n473n.ingestion.validation import validate_dataset


def test_generator_invariants(settings):
    dataset = generate_dataset(
        settings,
        num_accounts=160,
        observation_days=90,
        mule_ratio=0.25,
    )
    validate_dataset(dataset)

    labels = {label.account_id: label for label in dataset.labels}
    assert len(labels) == len(dataset.accounts)
    assert any(label.is_mule for label in dataset.labels)
    assert any(not label.is_mule for label in dataset.labels)

    mule_typologies = {label.typology for label in dataset.labels if label.is_mule}
    assert mule_typologies == {
        "layering",
        "smurfing",
        "dormant_spike",
        "shared_infrastructure",
    }

    txn_accounts = {txn.from_account_id for txn in dataset.transactions} | {
        txn.to_account_id for txn in dataset.transactions
    }
    for label in dataset.labels:
        if label.is_mule:
            assert label.account_id in txn_accounts
    assert all(txn.amount > 0 for txn in dataset.transactions)
    assert all(txn.from_account_id != txn.to_account_id for txn in dataset.transactions)

    assert all(0.0 <= label.confidence <= 1.0 for label in dataset.labels)
    assert set(label.complicity for label in dataset.labels if label.is_mule) <= {
        "complicit",
        "unwitting",
        "deceived",
        "unknown",
    }


def test_generator_reproducible(settings):
    first = generate_dataset(
        settings,
        num_accounts=120,
        observation_days=90,
        mule_ratio=0.2,
    )
    second = generate_dataset(
        settings,
        num_accounts=120,
        observation_days=90,
        mule_ratio=0.2,
    )
    assert [txn.transaction_id for txn in first.transactions] == [
        txn.transaction_id for txn in second.transactions
    ]
    assert [account.account_id for account in first.accounts] == [
        account.account_id for account in second.accounts
    ]


def test_graph_features_and_subgraph(settings, dataset):
    graph = build_graph(dataset)
    features = compute_graph_features(graph, seed=settings.seed)

    assert len(features) == len(dataset.accounts)
    assert features.index.name == "account_id"
    assert not features.isna().any().any()
    assert features["pagerank"].sum() == pytest.approx(1.0, abs=1e-6)
    assert (features["shared_account_count"] > 0).any()
    assert features["has_cycle"].sum() > 0

    account_id = dataset.accounts[0].account_id
    nodes, edges = graph.subgraph(account_id, depth=2)
    node_ids = {node["id"] for node in nodes}
    assert account_id in node_ids
    assert all(edge["source"] in node_ids for edge in edges)
    assert all(edge["target"] in node_ids for edge in edges)

    nodes_zero, edges_zero = graph.subgraph(account_id, depth=0)
    assert account_id in {node["id"] for node in nodes_zero}
    assert all(edge["source"] in {node["id"] for node in nodes_zero} for edge in edges_zero)
    assert all(edge["target"] in {node["id"] for node in nodes_zero} for edge in edges_zero)


def test_subgraph_detail_is_bounded(settings, dataset):
    graph = build_graph(dataset)
    account_id = dataset.accounts[0].account_id
    result = graph.subgraph_detail(account_id, depth=2, max_nodes=5)

    assert result.max_nodes == 5
    assert result.included_nodes == len(result.nodes)
    assert len(result.nodes) <= 5
    assert account_id in {node["id"] for node in result.nodes}

    node_ids = {node["id"] for node in result.nodes}
    assert all(edge["source"] in node_ids for edge in result.edges)
    assert all(edge["target"] in node_ids for edge in result.edges)
