"""Typed configuration loaded from YAML files and environment variables."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class PathsSettings:
    data_dir: Path
    artifacts_dir: Path

    @property
    def synthetic_dir(self) -> Path:
        return self.data_dir / "synthetic"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def reports_dir(self) -> Path:
        return self.data_dir / "reports"

    @property
    def models_dir(self) -> Path:
        return self.artifacts_dir / "models"


@dataclass(frozen=True)
class GeneratorSettings:
    num_accounts: int
    observation_days: int
    mule_ratio: float
    typology_weights: Mapping[str, float]
    min_ring_size: int
    max_ring_size: int
    structuring_threshold: float
    dormant_gap_days: tuple[int, int]
    transaction_jitter_days: int


@dataclass(frozen=True)
class MLSettings:
    test_size: float
    calibration_size: float
    random_state: int
    threshold: float
    calibration: str
    scale_pos_weight: str
    n_estimators: int
    max_depth: int
    learning_rate: float
    subsample: float
    colsample_bytree: float
    min_child_weight: float
    reg_lambda: float
    smote: bool


@dataclass(frozen=True)
class ModelSettings:
    algorithm: str
    feature_groups: Mapping[str, tuple[str, ...]]
    shap_top_k: int
    shap_sample_size: int


@dataclass(frozen=True)
class LLMSettings:
    provider: str
    model: str
    base_url: str
    api_key_env: str
    temperature: float
    max_tokens: int
    timeout_seconds: int
    max_retries: int
    fallback: str
    trigger_threshold: float


@dataclass(frozen=True)
class APISettings:
    risk_threshold: float
    host: str
    port: int


@dataclass(frozen=True)
class UISettings:
    api_base_url: str


@dataclass(frozen=True)
class Settings:
    seed: int
    paths: PathsSettings
    generator: GeneratorSettings
    ml: MLSettings
    model: ModelSettings
    llm: LLMSettings
    api: APISettings
    ui: UISettings

    def ensure_directories(self) -> None:
        for path in (
            self.paths.data_dir,
            self.paths.synthetic_dir,
            self.paths.processed_dir,
            self.paths.reports_dir,
            self.paths.models_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)


def _load_yaml(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Configuration file {path} must contain a mapping")
    return data


def _merge(*sections: Mapping) -> dict:
    merged: dict = {}
    for section in sections:
        for key, value in section.items():
            if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
                merged[key] = {**merged[key], **value}
            else:
                merged[key] = value
    return merged


def _tuple_ints(value: list[int] | tuple[int, int]) -> tuple[int, int]:
    return int(value[0]), int(value[1])


def load_settings(config_path: str | Path | None = None) -> Settings:
    """Load and validate configuration, with environment overrides for paths."""
    root = PROJECT_ROOT
    default_path = Path(config_path) if config_path else root / "configs" / "default.yaml"
    model_path = root / "configs" / "model.yaml"

    raw = _load_yaml(default_path)
    model_raw = _load_yaml(model_path)
    merged = _merge(raw, {"model": model_raw.get("model", {})})

    data_dir = Path(os.getenv("MULE_DATA_DIR", merged.get("paths", {}).get("data_dir", "data")))
    artifacts_dir = Path(
        os.getenv("MULE_ARTIFACTS_DIR", merged.get("paths", {}).get("artifacts_dir", "artifacts"))
    )
    if not data_dir.is_absolute():
        data_dir = root / data_dir
    if not artifacts_dir.is_absolute():
        artifacts_dir = root / artifacts_dir

    gen_raw = merged.get("generator", {})
    ml_raw = merged.get("ml", {})
    llm_raw = merged.get("llm", {})
    api_raw = merged.get("api", {})
    ui_raw = merged.get("ui", {})
    model_block = merged.get("model", {})
    shap_raw = model_block.get("shap", {})

    typology_weights = {
        str(key): float(value)
        for key, value in gen_raw.get(
            "typology_weights",
            {
                "layering": 0.3,
                "smurfing": 0.25,
                "dormant_spike": 0.2,
                "shared_infrastructure": 0.25,
            },
        ).items()
    }

    feature_groups_raw = model_block.get(
        "feature_groups",
        {
            "behavioral": [],
            "static": [],
            "graph": [],
        },
    )
    feature_groups = {str(group): tuple(columns) for group, columns in feature_groups_raw.items()}

    return Settings(
        seed=int(merged.get("seed", 42)),
        paths=PathsSettings(data_dir=data_dir, artifacts_dir=artifacts_dir),
        generator=GeneratorSettings(
            num_accounts=int(gen_raw.get("num_accounts", 600)),
            observation_days=int(gen_raw.get("observation_days", 180)),
            mule_ratio=float(gen_raw.get("mule_ratio", 0.22)),
            typology_weights=typology_weights,
            min_ring_size=int(gen_raw.get("min_ring_size", 3)),
            max_ring_size=int(gen_raw.get("max_ring_size", 10)),
            structuring_threshold=float(gen_raw.get("structuring_threshold", 10_000)),
            dormant_gap_days=_tuple_ints(gen_raw.get("dormant_gap_days", [60, 150])),
            transaction_jitter_days=int(gen_raw.get("transaction_jitter_days", 2)),
        ),
        ml=MLSettings(
            test_size=float(ml_raw.get("test_size", 0.2)),
            calibration_size=float(ml_raw.get("calibration_size", 0.15)),
            random_state=int(ml_raw.get("random_state", 42)),
            threshold=float(ml_raw.get("threshold", 0.75)),
            calibration=str(ml_raw.get("calibration", "isotonic")),
            scale_pos_weight=str(ml_raw.get("scale_pos_weight", "auto")),
            n_estimators=int(ml_raw.get("n_estimators", 350)),
            max_depth=int(ml_raw.get("max_depth", 4)),
            learning_rate=float(ml_raw.get("learning_rate", 0.05)),
            subsample=float(ml_raw.get("subsample", 0.85)),
            colsample_bytree=float(ml_raw.get("colsample_bytree", 0.85)),
            min_child_weight=float(ml_raw.get("min_child_weight", 3)),
            reg_lambda=float(ml_raw.get("reg_lambda", 1.0)),
            smote=bool(ml_raw.get("smote", False)),
        ),
        model=ModelSettings(
            algorithm=str(model_block.get("algorithm", "xgboost")),
            feature_groups=feature_groups,
            shap_top_k=int(shap_raw.get("top_k", 8)),
            shap_sample_size=int(shap_raw.get("sample_size", 200)),
        ),
        llm=LLMSettings(
            provider=str(llm_raw.get("provider", "openai_compatible")),
            model=str(llm_raw.get("model", "gpt-4o-mini")),
            base_url=str(llm_raw.get("base_url", "https://api.openai.com/v1")),
            api_key_env=str(llm_raw.get("api_key_env", "OPENAI_API_KEY")),
            temperature=float(llm_raw.get("temperature", 0.2)),
            max_tokens=int(llm_raw.get("max_tokens", 1500)),
            timeout_seconds=int(llm_raw.get("timeout_seconds", 30)),
            max_retries=int(llm_raw.get("max_retries", 2)),
            fallback=str(llm_raw.get("fallback", "mock")),
            trigger_threshold=float(llm_raw.get("trigger_threshold", 0.75)),
        ),
        api=APISettings(
            risk_threshold=float(api_raw.get("risk_threshold", 0.75)),
            host=str(api_raw.get("host", "0.0.0.0")),
            port=int(api_raw.get("port", 8000)),
        ),
        ui=UISettings(api_base_url=str(ui_raw.get("api_base_url", "http://localhost:8000"))),
    )
