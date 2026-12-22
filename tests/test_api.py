from __future__ import annotations

import json

from fastapi.testclient import TestClient

from n473n.api.app import create_app
from n473n.api.deps import PlatformService


def test_api_endpoints(service, settings):
    app = create_app(service=service, settings=settings)
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        payload = health.json()
        assert payload["status"] == "ok"
        assert payload["model_loaded"] is True
        assert payload["accounts"] == len(service.dataset.accounts)

        high = service.scores_df.nlargest(1, "mule_risk_score").iloc[0]
        score = client.get(f"/score/{high['account_id']}")
        assert score.status_code == 200
        score_body = score.json()
        assert 0.0 <= score_body["mule_risk_score"] <= 1.0
        assert score_body["top_drivers"]

        network = client.get(f"/network/{high['account_id']}?depth=1")
        assert network.status_code == 200
        network_body = network.json()
        assert network_body["account_id"] == high["account_id"]
        assert network_body["nodes"]
        assert network_body["edges"]
        assert any(
            edge["type"] in {"shares_device", "shares_ip"}
            for edge in network_body["edges"]
        )

        bounded = client.get(
            f"/network/{high['account_id']}?depth=3&max_nodes=50"
        )
        assert bounded.status_code == 200
        bounded_body = bounded.json()
        assert bounded_body["truncated"] is True
        assert len(bounded_body["nodes"]) <= 50
        assert bounded_body["included_nodes"] == len(bounded_body["nodes"])

        investigation = client.post(f"/investigate/{high['account_id']}")
        assert investigation.status_code == 200
        report = investigation.json()["report"]
        assert report["analysis_source"] in {"llm", "mock"}
        assert report["risk_narrative"]

        low = service.scores_df.nsmallest(1, "mule_risk_score").iloc[0]
        skipped = client.post(f"/investigate/{low['account_id']}")
        assert skipped.status_code == 409

        flagged = client.get("/flagged?limit=5")
        assert flagged.status_code == 200
        assert len(flagged.json()) <= 5

        metrics = client.get("/model/metrics")
        assert metrics.status_code == 200
        assert "metrics_at_threshold" in metrics.json()["metadata"]


def test_ingest_regenerate(settings, dataset):
    service = PlatformService.build(settings, dataset=dataset)
    app = create_app(service=service, settings=settings)
    with TestClient(app) as client:
        response = client.post(
            "/ingest",
            params={
                "regenerate": "true",
                "num_accounts": 120,
                "observation_days": 90,
            },
        )
        assert response.status_code == 200
        body = response.json()
        assert body["accounts"] == 120
        assert body["retrained"] is False
        assert client.get("/health").json()["accounts"] == 120


def test_ingest_file_and_malformed(settings, dataset):
    service = PlatformService.build(settings, dataset=dataset)
    app = create_app(service=service, settings=settings)
    with TestClient(app) as client:
        valid = client.post(
            "/ingest",
            files={
                "file": (
                    "dataset.json",
                    json.dumps(dataset.to_dict()),
                    "application/json",
                )
            },
        )
        assert valid.status_code == 200
        assert valid.json()["accounts"] == len(dataset.accounts)

        malformed = client.post(
            "/ingest",
            files={"file": ("bad.json", b"{not-json", "application/json")},
        )
        assert malformed.status_code == 400
