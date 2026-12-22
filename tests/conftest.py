from __future__ import annotations

import dataclasses
import os

import pytest

from n473n.api.deps import PlatformService
from n473n.config import load_settings
from n473n.ingestion.generator import generate_dataset
from n473n.ml.train import train_model

os.environ.pop("OPENAI_API_KEY", None)


@pytest.fixture(scope="session")
def settings(tmp_path_factory):
    base = load_settings()
    root = tmp_path_factory.mktemp("n473n-tests")
    settings = dataclasses.replace(
        base,
        paths=dataclasses.replace(
            base.paths,
            data_dir=root / "data",
            artifacts_dir=root / "artifacts",
        ),
    )
    settings.ensure_directories()
    return settings


@pytest.fixture(scope="session")
def dataset(settings):
    return generate_dataset(
        settings,
        num_accounts=240,
        observation_days=120,
        mule_ratio=0.22,
    )


@pytest.fixture(scope="session")
def trained(settings, dataset):
    bundle, metadata = train_model(settings, dataset=dataset)
    return bundle, metadata


@pytest.fixture(scope="session")
def service(settings, dataset, trained):
    return PlatformService.build(settings, dataset=dataset)
