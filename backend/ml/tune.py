"""Hyper-parameter search with Optuna (TPE sampler + median pruning), resumable.

    cd backend
    python -m ml.tune                       # run until cfg.tuning.n_trials trials exist (or --timeout)
    python -m ml.tune --timeout 240         # stop after ~240 s; run again later to continue the SAME study

Objective: mean PR-AUC of P(any failure) over stratified 5-fold CV on the TRAINING split only, so the
held-out test rows never influence the search. The study lives in ml/optuna_study.db (SQLite); the
result is written to ml/best_params.json, which ml/train.py reads.

The previous grid-search winner is enqueued as trial 0, so the report can say honestly whether the
search beat it (it may not).
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import optuna
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold

from ml.data import DATA_PATH, NO_FAIL, load_clean, split
from ml.evaluate import p_fail
from ml.pipeline import build_pipeline, make_random_forest
from ml.train_config import load_config

warnings.filterwarnings("ignore")
HERE = Path(__file__).parent
BEST_PARAMS_PATH = HERE / "best_params.json"
STORAGE = f"sqlite:///{HERE / 'optuna_study.db'}"
BASELINE = {"min_samples_leaf": 2, "max_features": 0.5, "max_depth": None, "class_weight": "balanced", "criterion": "gini"}


def sample_params(trial: optuna.Trial) -> dict:
    return {
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 8),
        "max_features": trial.suggest_float("max_features", 0.2, 1.0),
        "max_depth": trial.suggest_categorical("max_depth", [None, 8, 12, 16, 24]),
        "class_weight": trial.suggest_categorical("class_weight", ["balanced", "balanced_subsample"]),
        "criterion": trial.suggest_categorical("criterion", ["gini", "entropy"]),
    }


def cv_pr_auc(X, y, params: dict, cfg: dict, n_estimators: int, trial: optuna.Trial | None = None) -> float:
    """Mean PR-AUC over 5 stratified folds. Reports running means so unpromising trials are pruned."""
    scores = []
    folds = StratifiedKFold(5, shuffle=True, random_state=cfg["seed"]).split(X, y)
    for i, (tr, va) in enumerate(folds):
        m = build_pipeline(make_random_forest(cfg["seed"], n_estimators, **params)).fit(X.iloc[tr], y.iloc[tr])
        scores.append(average_precision_score((y.iloc[va] != NO_FAIL).to_numpy(), p_fail(m.predict_proba(X.iloc[va]), m.classes_)))
        if trial is not None:
            trial.report(float(np.mean(scores)), i)
            if trial.should_prune():
                raise optuna.TrialPruned()
    return float(np.mean(scores))


def tune(X, y, cfg: dict, n_trials: int | None = None, timeout: float | None = None, storage: str | None = STORAGE) -> dict:
    n_trials = n_trials or cfg["tuning"]["n_trials"]
    ne = cfg["tuning"]["tune_estimators"]
    study = optuna.create_study(
        study_name=cfg["tuning"]["study_name"], storage=storage, direction="maximize", load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=cfg["seed"]),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1))
    if len(study.trials) == 0:
        study.enqueue_trial(BASELINE)          # trial 0 = the old grid-search winner
    remaining = n_trials - len([t for t in study.trials if t.state.is_finished()])
    if remaining > 0:
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study.optimize(lambda t: cv_pr_auc(X, y, sample_params(t), cfg, ne, t), n_trials=remaining, timeout=timeout)
    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    return {"study": study, "n_complete": len(done), "n_total": len(study.trials)}


def write_best(X, y, cfg: dict, study: optuna.Study) -> dict:
    best = dict(study.best_trial.params)
    best.setdefault("max_depth", None)
    base_trial = next((t for t in study.trials if t.number == 0 and t.state == optuna.trial.TrialState.COMPLETE), None)
    try:
        importances = {k: float(v) for k, v in optuna.importance.get_param_importances(study).items()}
    except Exception:
        importances = {}
    final_ne = cfg["rf"]["n_estimators"]
    out = {
        "params": best,
        "search": {"n_trials_complete": len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]),
                   "n_trials_pruned": len([t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]),
                   "tune_estimators": cfg["tuning"]["tune_estimators"],
                   "best_cv_pr_auc": float(study.best_value),
                   "baseline_params": BASELINE, "baseline_cv_pr_auc": float(base_trial.value) if base_trial else None,
                   "param_importance": importances},
        # same CV, final forest size, for the headline comparison
        "final_forest_cv_pr_auc": {"tuned": cv_pr_auc(X, y, best, cfg, final_ne), "baseline": cv_pr_auc(X, y, BASELINE, cfg, final_ne)},
    }
    BEST_PARAMS_PATH.write_text(json.dumps(out, indent=2))
    return out


def load_best_params(path: Path = BEST_PARAMS_PATH) -> dict:
    return json.loads(path.read_text())["params"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=None, help="total trials in the study (default: config)")
    ap.add_argument("--timeout", type=float, default=None, help="stop after this many seconds; re-run to continue")
    ap.add_argument("--finalize", action="store_true", help="only (re)write best_params.json from the existing study")
    a = ap.parse_args()
    cfg = load_config()
    X, y = load_clean(DATA_PATH)
    X_tr, _, y_tr, _ = split(X, y, cfg)           # training split only
    t0 = time.time()
    res = tune(X_tr, y_tr, cfg, a.trials, None if a.finalize else a.timeout)
    study = res["study"]
    print(f"{res['n_complete']} complete / {res['n_total']} total trials in {time.time()-t0:.0f}s | best PR-AUC {study.best_value:.4f} {study.best_trial.params}")
    target = a.trials or cfg["tuning"]["n_trials"]
    if res["n_total"] >= target or a.finalize:
        out = write_best(X_tr, y_tr, cfg, study)
        print("wrote", BEST_PARAMS_PATH.name, json.dumps({k: out[k] for k in ("params", "final_forest_cv_pr_auc")}, indent=2))
    else:
        print(f"study has {res['n_total']}/{target} trials: run again to continue (best_params.json not written yet)")


if __name__ == "__main__":
    main()
