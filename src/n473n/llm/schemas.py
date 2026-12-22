"""Structured output schema for LLM-assisted investigations."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

ComplicityAssessment = Literal[
    "complicit_syndicate_node",
    "unwitting_victim",
    "deceived_victim",
    "unknown",
]


class InvestigationReport(BaseModel):
    account_id: str
    risk_narrative: str = Field(min_length=80)
    typology: str = Field(min_length=2, max_length=80)
    complicity_assessment: ComplicityAssessment
    sar_summary: str = Field(min_length=80)
    recommended_actions: list[str] = Field(min_length=1, max_length=12)
    confidence: float = Field(ge=0.0, le=1.0)
    key_evidence: list[str] = Field(default_factory=list, max_length=20)
    needs_human_review: bool = True
    analysis_source: Literal["llm", "mock"] = "mock"
    model_name: str | None = None
    fallback_reason: str | None = None
