"""Suivi MLflow local (base SQLite dans le projet). Silencieux si MLflow est absent."""

from __future__ import annotations

import math

from recommendationsystem.config import PROJ_ROOT

TRACKING_URI = f"sqlite:///{(PROJ_ROOT / 'mlflow.db').as_posix()}"


def log_run(experiment: str, run_name: str, params: dict, metrics: dict) -> None:
    try:
        import mlflow
    except ImportError:
        return
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(experiment)
    clean = {
        k.replace("@", "_at_"): float(v)
        for k, v in metrics.items()
        if isinstance(v, (int, float)) and not (isinstance(v, float) and math.isnan(v))
    }
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(params)
        mlflow.log_metrics(clean)
