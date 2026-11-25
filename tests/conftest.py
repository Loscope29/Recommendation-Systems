"""Fixtures partagées : un mini-projet complet construit sur données synthétiques.

Aucun test ne dépend des 900 Mo de données réelles : la CI tourne sans elles.
"""

from pathlib import Path

import pandas as pd
import pytest

from recommendationsystem import dataset
from recommendationsystem.synthetic import write_raw


@pytest.fixture(scope="session")
def synthetic_project(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("synthetic")
    write_raw(root / "raw", n_visitors=4000, days=50)
    dataset.main(
        raw_dir=root / "raw",
        interim_dir=root / "interim",
        processed_dir=root / "processed",
        metrics_dir=root / "metrics",
    )
    return root


@pytest.fixture(scope="session")
def events(synthetic_project) -> pd.DataFrame:
    return pd.read_parquet(synthetic_project / "processed" / "events.parquet")


@pytest.fixture(scope="session")
def trained_artifact(synthetic_project) -> Path:
    from recommendationsystem.modeling.train import run

    art = synthetic_project / "artifact"
    run(
        synthetic_project / "processed",
        synthetic_project / "interim",
        art,
        synthetic_project / "metrics",
    )
    return art
