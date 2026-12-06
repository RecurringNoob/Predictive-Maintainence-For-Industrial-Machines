"""Optional MLflow experiment tracking.

Every entry point (train, compare_models) wraps its work in `track_run(...)`. If MLflow is not installed
or tracking is switched off (`--no-track`), the returned Tracker silently does nothing, so tracking is never
a hard dependency of training.

    python -m ml.train                                  # logs to ml/mlflow.db (SQLite), artefacts in ml/mlartifacts/
    mlflow ui --backend-store-uri sqlite:///ml/mlflow.db   # browse runs at http://localhost:5000
    MLFLOW_TRACKING_URI=http://my-server:5000 python -m ml.train   # or log to a remote server
"""
from __future__ import annotations

import contextlib
import logging
import math
import os
from pathlib import Path

logger = logging.getLogger(__name__)
HERE = Path(__file__).parent
DEFAULT_URI = f"sqlite:///{HERE / 'mlflow.db'}"
EXPERIMENT = "predictive-maintenance"


def flatten_numeric(d: dict, prefix: str = "") -> dict[str, float]:
    """{'a': {'b': 1.5, 'c': 'x'}} -> {'a.b': 1.5}. Keeps only finite numbers/bools; skips lists and strings."""
    out: dict[str, float] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten_numeric(v, f"{key}."))
        elif isinstance(v, bool):
            out[key] = float(v)
        elif isinstance(v, (int, float)) and math.isfinite(v):
            out[key] = float(v)
    return out


class Tracker:
    """Thin wrapper so callers never touch mlflow directly (and never crash when it is absent)."""

    def __init__(self, mlflow=None, run=None):
        self._mlflow, self.run = mlflow, run

    @property
    def enabled(self) -> bool:
        return self._mlflow is not None

    def params(self, d: dict) -> None:
        if self.enabled:
            self._mlflow.log_params({k: str(v)[:500] for k, v in d.items()})

    def metrics(self, d: dict) -> None:
        if self.enabled:
            self._mlflow.log_metrics(flatten_numeric(d))

    def tags(self, d: dict) -> None:
        if self.enabled:
            self._mlflow.set_tags({k: str(v) for k, v in d.items()})

    def artifact(self, path: Path, artifact_path: str | None = None) -> None:
        if self.enabled and Path(path).exists():
            self._mlflow.log_artifact(str(path), artifact_path)

    @contextlib.contextmanager
    def child(self, name: str):
        """A nested run (e.g. one per model inside a comparison)."""
        if not self.enabled:
            yield Tracker()
            return
        with self._mlflow.start_run(run_name=name, nested=True) as run:
            yield Tracker(self._mlflow, run)


@contextlib.contextmanager
def track_run(name: str, enabled: bool = True, tags: dict | None = None):
    if not enabled:
        yield Tracker()
        return
    try:
        import mlflow
    except ImportError:
        logger.warning("mlflow is not installed: experiment tracking disabled (pip install -r requirements-dev.txt)")
        yield Tracker()
        return
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_URI))
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=(HERE / "mlartifacts").as_uri())
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=name) as run:
        t = Tracker(mlflow, run)
        t.tags(tags or {})
        yield t
