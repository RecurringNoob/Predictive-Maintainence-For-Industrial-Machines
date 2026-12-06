"""Optuna tuning module (dev-only dependency)."""
import json

import pytest

optuna = pytest.importorskip("optuna")

from ml import tune  # noqa: E402
from ml.pipeline import make_random_forest  # noqa: E402
from ml.train_config import load_config  # noqa: E402


@pytest.fixture(scope="module")
def small(dataset):
    X, y = dataset
    return X.iloc[:2500].reset_index(drop=True), y.iloc[:2500].reset_index(drop=True)


@pytest.fixture
def cfg():
    c = load_config()
    c["tuning"] = {**c["tuning"], "n_trials": 3, "tune_estimators": 10}
    return c


def test_search_space_stays_in_bounds():
    seen = []

    def objective(trial):
        seen.append(tune.sample_params(trial))
        return 0.0

    optuna.create_study().optimize(objective, n_trials=25)
    assert all(1 <= p["min_samples_leaf"] <= 8 and 0.2 <= p["max_features"] <= 1.0 for p in seen)
    assert {p["class_weight"] for p in seen} <= {"balanced", "balanced_subsample"}
    assert {p["criterion"] for p in seen} <= {"gini", "entropy"}


def test_cv_score_is_a_valid_pr_auc(small, cfg):
    score = tune.cv_pr_auc(*small, tune.BASELINE, cfg, n_estimators=10)
    assert 0.0 < score <= 1.0


def test_study_is_resumable_and_trial_zero_is_the_baseline(small, cfg, tmp_path):
    storage = f"sqlite:///{tmp_path / 'study.db'}"
    first = tune.tune(*small, cfg, n_trials=3, storage=storage)
    assert first["n_total"] == 3
    assert first["study"].trials[0].params["min_samples_leaf"] == tune.BASELINE["min_samples_leaf"]
    again = tune.tune(*small, cfg, n_trials=3, storage=storage)         # already done: must not add trials
    assert again["n_total"] == 3
    more = tune.tune(*small, cfg, n_trials=4, storage=storage)          # raising the target continues the same study
    assert more["n_total"] == 4


def test_load_best_params_reads_the_params_key(tmp_path):
    f = tmp_path / "best.json"
    f.write_text(json.dumps({"params": {"min_samples_leaf": 3}, "search": {}}))
    assert tune.load_best_params(f) == {"min_samples_leaf": 3}


def test_shipped_best_params_build_a_forest():
    params = tune.load_best_params()
    assert {"min_samples_leaf", "max_features", "class_weight", "criterion"} <= set(params)
    rf = make_random_forest(0, 5, **params)          # raises if the JSON schema drifts from what the forest accepts
    assert rf.min_samples_leaf == params["min_samples_leaf"]
