"""API request/response schemas."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from ..llm.schemas import InvestigationReport


class AccountSummary(BaseModel):
    account_id: str
    account_type: str
    status: str
    country: str
    currency: str
    opened_at: str
    account_age_days: float
    kyc_risk_tier: str
    kyc_verified: bool
    occupation: str
    income_band: str
    device_count: int
    ip_count: int


class Driver(BaseModel):
    feature: str
    value: float
    shap_value: float
    abs_shap: float
    direction: str


class ScoreResponse(BaseModel):
    account_id: str
    mule_risk_score: float
    raw_risk_score: float
    threshold: float
    flagged: bool
    account: AccountSummary
    features: dict[str, float]
    top_drivers: list[Driver]


class NetworkResponse(BaseModel):
    account_id: str
    depth: int
    mule_risk_score: float
    community_size: int
    truncated: bool = False
    max_nodes: int = 300
    included_nodes: int = 0
    nodes: list[dict[str, Any]]
    edges: list[dict[str, Any]]


class InvestigationResponse(BaseModel):
    report: InvestigationReport
    risk_score: float
    threshold: float
    forced: bool


class FlaggedAccount(BaseModel):
    rank: int
    account_id: str
    mule_risk_score: float
    account: AccountSummary
    top_driver: str | None = None


class IngestResponse(BaseModel):
    status: str
    accounts: int
    devices: int
    ips: int
    transactions: int
    scores_updated: int
    retrained: bool


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    accounts: int
    transactions: int
    flagged_count: int
    threshold: float
    data_dir: str
    models_dir: str


class ModelMetricsResponse(BaseModel):
    metadata: dict[str, Any]
