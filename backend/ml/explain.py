"""SHAP explanations for the shipped model (dev-time tool: `shap` is NOT a runtime dependency).

    cd backend
    python -m ml.explain                                   # global + example explanations -> ml/figures, ml/shap_summary.json
    python -m ml.explain --type M --air 300 --process 310 --rpm 2800 --torque 60 --wear 50   # explain ONE reading

TreeSHAP on the Random Forest is exact, so for every row:  base value + sum(SHAP values) == predicted class probability.
Because P(any failure) = 1 - P('No Failure'), the SHAP values of 'No Failure' with the sign flipped are exactly the
SHAP values of "how much did each feature push the failure risk up". (They explain the raw forest probability; the
isotonic calibrator that follows is a monotone re-mapping, so it does not change which features drive a prediction.)
"""
import argparse
import json
import warnings
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd

from ml.data import DATA_PATH, NO_FAIL, load_clean
from ml.features import RAW_COLUMNS, TYPE_ENCODING

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore")
HERE = Path(__file__).parent
MODEL_PATH = HERE / "predictive_maintenance.pkl"


def compute_shap(model, X_raw: pd.DataFrame):
    """Return (engineered features, SHAP array (rows, features, classes), base values (classes,), forest)."""
    import shap  # imported lazily: dev-only dependency

    feats = model.pipeline.named_steps["features"].transform(X_raw)
    rf = model.pipeline.named_steps["model"]
    explainer = shap.TreeExplainer(rf)
    sv = np.asarray(explainer.shap_values(feats, check_additivity=False))
    return feats, sv, np.asarray(explainer.expected_value), rf


def additivity_error(feats, sv, base, rf) -> float:
    """Max |base + sum(SHAP) - predict_proba| over all rows and classes (should be ~1e-10)."""
    return float(np.abs(base + sv.sum(axis=1) - rf.predict_proba(feats)).max())


def top_drivers(shap_row: np.ndarray, feats_row: pd.Series, k: int = 3) -> list[dict]:
    """Largest-magnitude contributions for one row/class, as plain dicts."""
    order = np.argsort(-np.abs(shap_row))[:k]
    return [{"feature": feats_row.index[i], "value": round(float(feats_row.iloc[i]), 3), "shap": round(float(shap_row[i]), 4)} for i in order]


def explain_reading(model, reading: dict, k: int = 4) -> dict:
    """Explain one raw reading: calibrated risk, most likely failure class, and the features driving it."""
    row = pd.DataFrame([[TYPE_ENCODING[reading["machine_type"].upper()], reading["air_temp_k"], reading["process_temp_k"],
                         reading["rpm"], reading["torque_nm"], reading["tool_wear_min"]]], columns=RAW_COLUMNS)
    feats, sv, base, rf = compute_shap(model, row)
    proba, p = model.predict_proba(row)
    classes = list(model.classes_)
    nf = classes.index(NO_FAIL)
    fail_idx = [i for i, c in enumerate(classes) if c != NO_FAIL]
    top = fail_idx[int(np.argmax(proba[0, fail_idx]))]
    return {"failure_probability": float(p[0]), "alert": bool(p[0] >= model.threshold), "most_likely_failure_class": classes[top],
            "drivers_of_failure_risk": top_drivers(-sv[0, :, nf], feats.iloc[0], k),            # + = pushes risk UP
            "drivers_of_top_class": top_drivers(sv[0, :, top], feats.iloc[0], k)}


def main_global(model) -> dict:
    import shap

    X, y = load_clean(DATA_PATH, verbose=False)
    rng = np.random.default_rng(42)
    healthy = np.flatnonzero((y == NO_FAIL).to_numpy())
    idx = np.sort(np.concatenate([np.flatnonzero((y != NO_FAIL).to_numpy()), rng.choice(healthy, 700, replace=False)]))
    Xs, ys = X.iloc[idx], y.iloc[idx]
    feats, sv, base, rf = compute_shap(model, Xs)
    classes = list(model.classes_); nf = classes.index(NO_FAIL)
    names = list(feats.columns)
    risk = -sv[:, :, nf]                                   # SHAP values of P(any failure)

    out_dir = HERE / "figures"; out_dir.mkdir(exist_ok=True)
    # 1) mean |SHAP|: any-failure (bar) and per class
    mean_abs = np.abs(risk).mean(axis=0)
    order = np.argsort(mean_abs)
    per_class = {c: np.abs(sv[:, :, i]).mean(axis=0) for i, c in enumerate(classes) if c != NO_FAIL}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    axes[0].barh([names[i] for i in order], mean_abs[order], color="#3b6ea8")
    axes[0].set_title("Drivers of P(any failure)"); axes[0].set_xlabel("mean |SHAP|")
    left = np.zeros(len(names)); colors = ["#c0504d", "#4f81bd", "#9bbb59", "#8064a2"]
    for (c, vals), col in zip(per_class.items(), colors):
        axes[1].barh([names[i] for i in order], vals[order], left=left[order], color=col, label=c.replace(" Failure", ""))
        left += vals
    axes[1].set_title("Per failure class"); axes[1].set_xlabel("mean |SHAP| (stacked)"); axes[1].legend(fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(out_dir / "shap_importance.png", dpi=130); plt.close(fig)

    # 2) beeswarm of P(any failure)
    plt.figure(figsize=(8, 4.6))
    shap.summary_plot(risk, feats, show=False, plot_size=None)
    plt.title("How each feature moves P(any failure)  (right = more risk)")
    plt.tight_layout(); plt.savefig(out_dir / "shap_beeswarm.png", dpi=130, bbox_inches="tight"); plt.close()

    # 3) one worked example: a Power Failure row, explained for its class
    pf = classes.index("Power Failure")
    cand = np.flatnonzero((ys == "Power Failure").to_numpy())
    i = int(cand[np.argmax(rf.predict_proba(feats.iloc[cand])[:, pf])])
    plt.figure()
    shap.plots.waterfall(shap.Explanation(values=sv[i, :, pf], base_values=base[pf], data=feats.iloc[i].values,
                                          feature_names=names), show=False, max_display=9)
    plt.title("Why this reading is a Power Failure"); plt.tight_layout()
    plt.savefig(out_dir / "shap_example_power_failure.png", dpi=130, bbox_inches="tight"); plt.close()

    # 4) one local example per failure class, as data
    examples = {}
    for c in classes:
        if c == NO_FAIL:
            continue
        ci = classes.index(c)
        rows = np.flatnonzero((ys == c).to_numpy())
        j = int(rows[np.argmax(rf.predict_proba(feats.iloc[rows])[:, ci])])
        examples[c] = {"input": {k: round(float(v), 2) for k, v in Xs.iloc[j].items()},
                       "p_class": round(float(rf.predict_proba(feats.iloc[[j]])[0, ci]), 3),
                       "top_drivers": top_drivers(sv[j, :, ci], feats.iloc[j], 3)}
    summary = {
        "n_rows_explained": int(len(Xs)), "n_failures": int((ys != NO_FAIL).sum()),
        "additivity_max_abs_error": additivity_error(feats, sv, base, rf),
        "mean_abs_shap_any_failure": dict(sorted(zip(names, np.round(mean_abs, 4).tolist()), key=lambda t: -t[1])),
        "mean_abs_shap_by_class": {c: dict(zip(names, np.round(v, 4).tolist())) for c, v in per_class.items()},
        "examples": examples,
    }
    (HERE / "shap_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for k, d in (("type", "M"), ("air", None), ("process", None), ("rpm", None), ("torque", None), ("wear", None)):
        ap.add_argument(f"--{k}", default=d)
    a = ap.parse_args()
    model = joblib.load(MODEL_PATH)
    if a.air is not None:
        r = explain_reading(model, {"machine_type": a.type, "air_temp_k": float(a.air), "process_temp_k": float(a.process),
                                    "rpm": float(a.rpm), "torque_nm": float(a.torque), "tool_wear_min": float(a.wear)})
        print(json.dumps(r, indent=2))
    else:
        s = main_global(model)
        print("additivity error:", s["additivity_max_abs_error"])
        print("mean |SHAP| for P(any failure):", s["mean_abs_shap_any_failure"])


if __name__ == "__main__":
    main()
