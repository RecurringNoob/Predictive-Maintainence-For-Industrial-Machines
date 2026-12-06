"""How much failure-detection ability does each sensor set support?

    python -m ml.sensor_ablation          # writes ml/sensor_ablation.md

The IoT rig currently measures only air temperature; process temperature, RPM and torque are
filled with constants. This script quantifies what each additional real sensor would buy, using
the same Random Forest settings and the same cross-validation protocol as the main model.
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from ml.data import DATA_PATH, NO_FAIL, load_clean
from ml.evaluate import any_failure_rates, p_fail
from ml.features import add_features
from ml.pipeline import make_random_forest
from ml.train_config import load_config
from ml.tune import load_best_params

warnings.filterwarnings("ignore")
A, P, R, T, W, TY = ("Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]",
                     "Torque [Nm]", "Tool wear [min]", "Type")

SETS = {
    "Today's rig: air temp + machine type + wear counter": [TY, A, W],
    "+ real process temperature (thermocouple)": [TY, A, P, W],
    "+ real RPM (hall sensor)": [TY, A, P, R, W],
    "+ torque (e.g. from motor current): all 5 signals": [TY, A, P, R, T, W],
}


def subset_features(cols):
    def f(df: pd.DataFrame) -> pd.DataFrame:
        full = add_features(df)
        keep = list(cols)
        if {A, P} <= set(cols): keep.append("temp_diff")
        if {R, T} <= set(cols): keep.append("power_w")
        if {W, T} <= set(cols): keep.append("strain")
        return full[keep]
    return f


def main() -> None:
    cfg = load_config()
    X, y = load_clean(DATA_PATH)
    is_fail = (y != NO_FAIL).to_numpy()
    rf_params = load_best_params()                      # same Optuna-tuned settings as the shipped model
    folds = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=1, random_state=cfg["seed"]).split(X, y))
    rows = []
    for name, cols in SETS.items():
        pipe = Pipeline([("features", FunctionTransformer(subset_features(cols), validate=False)),
                         ("model", make_random_forest(cfg["seed"], 200, **rf_params))])
        per = []
        for tr, va in folds:
            m = clone(pipe).fit(X.iloc[tr], y.iloc[tr])
            proba = m.predict_proba(X.iloc[va])
            r = any_failure_rates(y.iloc[va], m.classes_[proba.argmax(1)])
            per.append([average_precision_score(is_fail[va], p_fail(proba, m.classes_)), r["recall"], r["precision"]])
        a = np.array(per)
        rows.append({"Sensors available": name, "PR-AUC": f"{a[:,0].mean():.2f}",
                     "Failure recall": f"{a[:,1].mean():.2f}", "Failure precision": f"{a[:,2].mean():.2f}"})
        print(rows[-1], flush=True)
    md = pd.DataFrame(rows).to_markdown(index=False) if hasattr(pd.DataFrame, "to_markdown") else None
    if md is None:
        hdr = "| " + " | ".join(rows[0]) + " |\n|" + "---|" * len(rows[0]) + "\n"
        md = hdr + "\n".join("| " + " | ".join(r.values()) + " |" for r in rows)
    (DATA_PATH.parent.parent / "sensor_ablation.md").write_text(md + "\n")


if __name__ == "__main__":
    main()
