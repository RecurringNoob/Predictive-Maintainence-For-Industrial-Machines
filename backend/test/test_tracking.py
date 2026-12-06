"""MLflow wrapper: must be harmless when MLflow is absent or disabled."""
import sys
from pathlib import Path

import pytest

from ml.tracking import Tracker, flatten_numeric, track_run


def test_flatten_keeps_only_finite_numbers():
    nested = {"a": {"b": 1, "c": "text", "d": [1, 2]}, "e": True, "f": float("nan"), "g": 2.5, "h": float("inf")}
    assert flatten_numeric(nested) == {"a.b": 1.0, "e": 1.0, "g": 2.5}


def test_disabled_tracker_is_a_silent_no_op():
    with track_run("x", enabled=False) as t:
        assert isinstance(t, Tracker) and not t.enabled
        t.params({"a": 1}); t.metrics({"b": {"c": 2}}); t.tags({"k": "v"}); t.artifact(Path("does-not-exist"))
        with t.child("nested") as c:
            c.metrics({"z": 1})


def test_missing_mlflow_degrades_gracefully(monkeypatch):
    monkeypatch.setitem(sys.modules, "mlflow", None)          # makes `import mlflow` raise ImportError
    with track_run("x") as t:
        assert not t.enabled
        t.metrics({"a": 1})


def test_runs_are_recorded_in_a_sqlite_store(tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    with track_run("unit-test", tags={"sklearn": "x"}) as t:
        assert t.enabled
        t.params({"rf.min_samples_leaf": 3})
        t.metrics({"test": {"pr_auc": 0.9, "label": "ignored"}})
        with t.child("child-run") as c:
            c.metrics({"score": 0.5})
        run_id = t.run.info.run_id
    client = mlflow.tracking.MlflowClient(f"sqlite:///{tmp_path / 'mlflow.db'}")
    run = client.get_run(run_id)
    assert run.data.params["rf.min_samples_leaf"] == "3"
    assert run.data.metrics["test.pr_auc"] == pytest.approx(0.9) and "test.label" not in run.data.metrics
    assert run.data.tags["sklearn"] == "x"
    children = client.search_runs([run.info.experiment_id], filter_string=f"tags.mlflow.parentRunId = '{run_id}'")
    assert len(children) == 1 and children[0].data.metrics["score"] == pytest.approx(0.5)
