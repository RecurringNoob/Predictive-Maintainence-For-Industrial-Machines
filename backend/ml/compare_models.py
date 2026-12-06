"""Compare baseline models under identical repeated stratified cross-validation.

    python -m ml.compare_models

Writes ml/model_comparison.csv and ml/model_comparison.md.

Every model sees the same folds. 'raw' rows use the 6 sensor inputs only; '+features' rows add the
engineered features (temp_diff, power_w, strain). Class imbalance is handled with class weights
(never resampling), so no synthetic rows can leak across folds. The Random Forest uses the Optuna-tuned
parameters in ml/best_params.json; the other models use sensible fixed hyperparameters and are NOT tuned.
"""
import argparse
import time
import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from ml.data import DATA_PATH, NO_FAIL, load_clean
from ml.evaluate import any_failure_rates, failure_f1, p_fail
from ml.pipeline import build_pipeline, make_random_forest
from ml.tracking import track_run
from ml.train_config import load_config
from ml.tune import load_best_params

warnings.filterwarnings("ignore")
HERE = DATA_PATH.parent.parent


def _to_numpy(df):
    return np.asarray(df, dtype=float)


def numpy_pipeline(estimator) -> Pipeline:
    """Like build_pipeline, but hands the booster a plain array: XGBoost/LightGBM reject '[' and ']'
    in column names, which this dataset uses ('Air temperature [K]')."""
    from sklearn.preprocessing import FunctionTransformer
    from ml.features import add_features
    return Pipeline([("features", FunctionTransformer(add_features, validate=False)),
                     ("to_numpy", FunctionTransformer(_to_numpy, validate=False)),
                     ("model", estimator)])


def candidates(seed: int, rf_params: dict) -> dict:
    """name -> (pipeline, needs_sample_weight)."""
    from sklearn.preprocessing import FunctionTransformer
    from ml.features import add_features

    def lr(with_features: bool):
        steps = ([("features", FunctionTransformer(add_features, validate=False))] if with_features else [])
        steps += [("scale", StandardScaler()),
                  ("model", LogisticRegression(class_weight="balanced", max_iter=3000, C=1.0))]
        return Pipeline(steps)

    raw_rf = Pipeline([("model", make_random_forest(seed, **rf_params))])
    return {
        "Logistic regression (raw)":        (lr(False), False),
        "Logistic regression (+features)":  (lr(True), False),
        "Random Forest (raw)":              (raw_rf, False),
        "Random Forest (+features)":        (build_pipeline(make_random_forest(seed, **rf_params)), False),
        "HistGradientBoosting (+features)": (build_pipeline(HistGradientBoostingClassifier(
            class_weight="balanced", learning_rate=0.08, max_iter=250, random_state=seed)), False),
        "XGBoost (+features)":              (numpy_pipeline(XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
            objective="multi:softprob", n_jobs=4, random_state=seed, verbosity=0)), True),
        "LightGBM (+features)":             (numpy_pipeline(LGBMClassifier(
            n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=5,
            class_weight="balanced", n_jobs=4, random_state=seed, verbose=-1)), False),
    }


def main(track: bool = True) -> None:
    cfg = load_config()
    rf_params = load_best_params()
    X, y = load_clean(DATA_PATH)
    le = LabelEncoder().fit(y)
    y_int, classes = le.transform(y), le.classes_
    cv = RepeatedStratifiedKFold(n_splits=cfg["cv"]["folds"], n_repeats=cfg["cv"]["repeats"], random_state=cfg["seed"])
    folds = list(cv.split(X, y_int))

    rows = []
    with track_run("compare_models", enabled=track, tags={"folds": f"{cfg['cv']['folds']}x{cfg['cv']['repeats']}"}) as parent:
        for name, (pipe, weighted) in candidates(cfg["seed"], rf_params).items():
            t0 = time.time()
            per_fold = []
            for tr, va in folds:
                fit_kw = {"model__sample_weight": compute_sample_weight("balanced", y_int[tr])} if weighted else {}
                pipe.fit(X.iloc[tr], y_int[tr], **fit_kw)
                proba = pipe.predict_proba(X.iloc[va])
                pred = classes[proba.argmax(1)]
                truth = classes[y_int[va]]
                pf = p_fail(proba, classes)
                is_fail = truth != NO_FAIL
                r = any_failure_rates(truth, pred)
                per_fold.append({"failure_recall": r["recall"], "failure_precision": r["precision"],
                                 "failure_f1_macro": failure_f1(truth, pred),
                                 "pr_auc": average_precision_score(is_fail, pf),
                                 "brier": brier_score_loss(is_fail, pf)})
            d = pd.DataFrame(per_fold)
            rows.append({"model": name, **{f"{c}_mean": d[c].mean() for c in d}, **{f"{c}_std": d[c].std() for c in d}})
            print(f"{name:36s} recall={d.failure_recall.mean():.3f} prec={d.failure_precision.mean():.3f} "
                  f"prAUC={d.pr_auc.mean():.3f} brier={d.brier.mean():.4f} ({time.time()-t0:.0f}s)", flush=True)
            with parent.child(name) as ch:
                ch.params({"model": name, "folds": len(folds)})
                ch.metrics({k: v for k, v in rows[-1].items() if k != "model"})


    res = pd.DataFrame(rows)
    res.to_csv(HERE / "model_comparison.csv", index=False)
    lines = ["| Model | Failure recall | Failure precision | Failure-class F1 (macro) | PR-AUC | Brier |",
             "|---|---|---|---|---|---|"]
    for r in rows:
        f = lambda k, p=3: f"{r[k+'_mean']:.{p}f} ± {r[k+'_std']:.{p}f}"
        lines.append(f"| {r['model']} | {f('failure_recall')} | {f('failure_precision')} | {f('failure_f1_macro')} | {f('pr_auc')} | {f('brier', 4)} |")
    (HERE / "model_comparison.md").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-track", action="store_true", help="do not log to MLflow")
    main(track=not ap.parse_args().no_track)
