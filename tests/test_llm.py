from __future__ import annotations

import pytest

from n473n.llm.investigator import InvestigationSkipped
from n473n.llm.schemas import InvestigationReport


def test_mock_investigation_and_threshold_skip(service):
    low = service.scores_df.nsmallest(1, "mule_risk_score").iloc[0]
    high = service.scores_df.nlargest(1, "mule_risk_score").iloc[0]
    threshold = service.settings.ml.threshold

    assert low["mule_risk_score"] < threshold
    with pytest.raises(InvestigationSkipped):
        service.investigate(low["account_id"], force=False)

    result = service.investigate(high["account_id"], force=True)
    report = InvestigationReport.model_validate(result["report"])
    assert report.analysis_source == "mock"
    assert report.fallback_reason
    assert len(report.risk_narrative) >= 80
    assert len(report.sar_summary) >= 80
    assert report.recommended_actions
    assert report.complicity_assessment in {
        "complicit_syndicate_node",
        "unwitting_victim",
        "deceived_victim",
        "unknown",
    }
    assert report.needs_human_review is True
