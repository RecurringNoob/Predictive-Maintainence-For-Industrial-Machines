"""Train, evaluate and package the failure-risk model.

    cd backend && python -m ml.train            # full run (~3-5 min on 1 CPU); reads ml/best_params.json
    python -m ml.tune                           # re-run the Optuna search first for new hyper-parameters
    python -m ml.train --no-track               # skip MLflow logging

Outputs (backend/ml/):
    predictive_maintenance.pkl   FailureRiskModel (pipeline + isotonic calibrator + cost-optimal threshold)
    metrics.json                 every number quoted in the README
    classification_report.txt    held-out per-class report + confusion matrix
    best_params.json             Optuna result (written by ml.tune)
    figures/*.png                feature importance, cost curve, calibration

Method, in order
  1. Stratified 80/20 split. The 20% test set is touched exactly once, at the end.
  2. Hyper-parameters come from ml/best_params.json: an Optuna search on the training split only (PR-AUC of P(any failure)).
  3. fit_risk_model(): out-of-fold probabilities (repeated CV) -> nested calibration study ->
     cost-optimal alert threshold -> final fit. Run on the training split to evaluate the WHOLE
     procedure on the test set, then re-run on all data for the shipped artefact.
  No resampling is used anywhere; class imbalance is handled with class weights.
"""
import argparse
import json
import warnings
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, classification_report,
                             confusion_matrix, log_loss)
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold

from ml.data import DATA_PATH, NO_FAIL, load_clean, split
from ml.evaluate import any_failure_rates, cost_curve, expected_calibration_error, failure_f1, p_fail
from ml.features import add_features
from ml.model import FailureRiskModel, fit_isotonic
from ml.pipeline import build_pipeline, make_random_forest
from ml.train_config import load_config
from ml.tracking import track_run
from ml.tune import BEST_PARAMS_PATH, tune, write_best

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore")
HERE = Path(__file__).parent
THRESHOLDS = np.round(np.arange(0.01, 0.91, 0.01), 2)


def ap_scorer(est, X, y) -> float:
    """PR-AUC of P(any failure): threshold-free and robust to the 3% class imbalance."""
    return float(average_precision_score(np.asarray(y) != NO_FAIL, p_fail(est.predict_proba(X), est.classes_)))


# ───────────────────────────── out-of-fold probabilities ─────────────────────────────
def oof_predictions(pipe, X, y, cfg, importance: bool = False) -> dict:
    folds, repeats, seed = cfg["cv"]["folds"], cfg["cv"]["repeats"], cfg["seed"]
    cv = RepeatedStratifiedKFold(n_splits=folds, n_repeats=repeats, random_state=seed)
    oof = np.zeros((repeats, len(y)))
    imp = []
    for i, (tr, va) in enumerate(cv.split(X, y)):
        m = clone(pipe).fit(X.iloc[tr], y.iloc[tr])
        oof[i // folds, va] = p_fail(m.predict_proba(X.iloc[va]), m.classes_)
        if importance and i // folds == 0:   # permutation importance on validation folds of repeat 0
            r = permutation_importance(m, X.iloc[va], y.iloc[va], scoring=ap_scorer, n_repeats=5, random_state=seed)
            imp.append(r.importances_mean)
    out = {"oof": oof}
    if imp:
        imp = np.array(imp)
        out["importance"] = {c: {"mean": float(imp[:, j].mean()), "std": float(imp[:, j].std())}
                             for j, c in enumerate(X.columns)}
    return out


# ───────────────────────────── calibration study ─────────────────────────────
def _logit(q, eps=1e-6):
    q = np.clip(q, eps, 1 - eps)
    return np.log(q / (1 - q))


def calibration_study(oof: np.ndarray, is_fail: np.ndarray, cfg: dict) -> dict:
    """Nested CV: every calibrator is scored on rows it was NOT fitted on."""
    seed, rows, nested_iso = cfg["seed"], [], []
    for r in range(oof.shape[0]):
        p = oof[r]
        for k in range(2):  # 2 calibrator-CV seeds per repeat -> 6 estimates in total
            iso, platt = np.zeros_like(p), np.zeros_like(p)
            for tr, va in StratifiedKFold(5, shuffle=True, random_state=seed + k).split(p.reshape(-1, 1), is_fail):
                iso[va] = fit_isotonic(p[tr], is_fail[tr]).predict(p[va])
                platt[va] = LogisticRegression(C=1e6).fit(_logit(p[tr]).reshape(-1, 1), is_fail[tr]) \
                    .predict_proba(_logit(p[va]).reshape(-1, 1))[:, 1]
            if k == 0:
                nested_iso.append(iso)
            b0 = brier_score_loss(is_fail, p)
            rows.append({"iso_gain": (b0 - brier_score_loss(is_fail, iso)) / b0,
                         "platt_gain": (b0 - brier_score_loss(is_fail, platt)) / b0,
                         "brier_raw": b0, "brier_iso": brier_score_loss(is_fail, iso), "brier_platt": brier_score_loss(is_fail, platt),
                         "ece_raw": expected_calibration_error(is_fail, p), "ece_iso": expected_calibration_error(is_fail, iso),
                         "ece_platt": expected_calibration_error(is_fail, platt),
                         "ll_raw": log_loss(is_fail, np.clip(p, 1e-6, 1 - 1e-6)), "ll_iso": log_loss(is_fail, np.clip(iso, 1e-6, 1 - 1e-6)),
                         "ll_platt": log_loss(is_fail, np.clip(platt, 1e-6, 1 - 1e-6))})
    d = pd.DataFrame(rows)
    min_gain = cfg["calibration"]["min_relative_brier_gain"]
    adopt = bool(d.iso_gain.mean() >= min_gain and d.ece_iso.mean() < d.ece_raw.mean())
    return {
        "adopt_isotonic": adopt,
        "rule": f"adopt isotonic if mean relative Brier gain >= {min_gain:.0%} and ECE decreases",
        "n_estimates": len(d),
        "raw": {"brier": d.brier_raw.mean(), "log_loss": d.ll_raw.mean(), "ece": d.ece_raw.mean()},
        "isotonic": {"brier": d.brier_iso.mean(), "log_loss": d.ll_iso.mean(), "ece": d.ece_iso.mean(),
                     "rel_brier_gain_mean": d.iso_gain.mean(), "rel_brier_gain_std": d.iso_gain.std(),
                     "runs_passing_rule": int((d.iso_gain >= min_gain).sum())},
        "platt": {"brier": d.brier_platt.mean(), "log_loss": d.ll_platt.mean(), "ece": d.ece_platt.mean(),
                  "rel_brier_gain_mean": d.platt_gain.mean(), "rel_brier_gain_std": d.platt_gain.std()},
        "_nested_iso": np.array(nested_iso),
    }


# ───────────────────────────── cost analysis ─────────────────────────────
def advisory_rule(X, y, cfg: dict, c_miss: float | None = None) -> dict:
    """Replace-early advice for worn tools: worthwhile iff P(tool-wear failure | wear >= 200) * C_miss > C_replace."""
    c_miss = cfg["costs"]["missed_failure"] if c_miss is None else c_miss
    hi = X["Tool wear [min]"] >= 200
    rate = float((y[hi] == "Tool Wear Failure").mean())
    return {"rows_wear_ge_200": int(hi.sum()), "tool_wear_failure_rate": rate,
            "expected_failure_cost_if_ignored": rate * c_miss, "replacement_cost": cfg["costs"]["tool_replacement"],
            "enabled": bool(rate * c_miss > cfg["costs"]["tool_replacement"])}


def cost_analysis(is_fail: np.ndarray, p: np.ndarray, cfg: dict, wear: np.ndarray, adv: dict) -> dict:
    """p: (repeats, n) probabilities. Returns cost per 1,000 readings for each policy."""
    c_miss, c_fa, c_rep = cfg["costs"]["missed_failure"], cfg["costs"]["false_alarm"], cfg["costs"]["tool_replacement"]
    reps = p.shape[0]
    y_all, p_all, wear_all = np.tile(is_fail, reps), p.reshape(-1), np.tile(wear, reps)
    forced = (wear_all >= 200) & adv["enabled"]
    curve = cost_curve(y_all, p_all, c_miss, c_fa, THRESHOLDS, forced, c_rep) * 1000
    best = int(curve.argmin()); thr = float(THRESHOLDS[best])
    near = THRESHOLDS[curve <= curve[best] * 1.05]
    no_adv = cost_curve(y_all, p_all, c_miss, c_fa, THRESHOLDS) * 1000   # same model, advisory switched off
    at = lambda t: float(curve[int(np.argmin(np.abs(THRESHOLDS - t)))])

    def rates(t):
        a = (p_all >= t) | forced
        return {"recall": float((a & y_all).sum() / y_all.sum()), "precision": float((a & y_all).sum() / max(a.sum(), 1)),
                "alerts_per_1000": float(a.mean() * 1000)}

    sens = []
    for ratio in (2, 5, 10, 20, 50, 100):          # how fragile is the optimum?
        # advisory decision under this ratio (uses the tool-wear failure rate measured in `adv`)
        enabled_r = bool(adv["tool_wear_failure_rate"] * ratio * c_fa > c_rep)
        forced_r = (wear_all >= 200) & enabled_r
        cv_ = cost_curve(y_all, p_all, ratio * c_fa, c_fa, THRESHOLDS, forced_r, c_rep) * 1000
        b = int(cv_.argmin()); a = (p_all >= THRESHOLDS[b]) | forced_r
        sens.append({"miss_to_false_alarm_ratio": ratio, "advisory_enabled": enabled_r, "model_threshold": float(THRESHOLDS[b]),
                     "cost_per_1000": float(cv_[b]), "recall": float((a & y_all).sum() / y_all.sum()),
                     "precision": float((a & y_all).sum() / max(a.sum(), 1)), "alerts_per_1000": float(a.mean() * 1000)})
    n_fail = y_all.mean()
    return {
        "costs": {"missed_failure": c_miss, "false_alarm": c_fa, "tool_replacement": c_rep},
        "advisory": adv,
        "optimal_threshold": thr, "near_optimal_range_within_5pct": [float(near.min()), float(near.max())],
        "theoretical_threshold_if_calibrated": c_fa / (c_fa + c_miss),
        "cost_per_1000": {"never_alert": float(n_fail * c_miss * 1000), "always_alert": float((1 - n_fail) * c_fa * 1000),
                          "threshold_0.50": at(0.5), "threshold_0.30": at(0.3), "optimal": float(curve[best]),
                          "optimal_without_advisory": float(no_adv.min()),
                          "optimal_threshold_without_advisory": float(THRESHOLDS[int(no_adv.argmin())])},
        "at_optimal": rates(thr), "at_0.30": rates(0.30), "at_0.50": rates(0.5),
        "sensitivity_to_cost_ratio": sens, "_curve": curve,
    }


# ───────────────────────────── the whole procedure ─────────────────────────────
def fit_risk_model(X, y, params: dict, cfg: dict, importance: bool = False):
    is_fail = (y != NO_FAIL).to_numpy()
    pipe = build_pipeline(make_random_forest(cfg["seed"], cfg["rf"]["n_estimators"], **params))
    oo = oof_predictions(pipe, X, y, cfg, importance)
    cal = calibration_study(oo["oof"], is_fail, cfg)
    probs_for_cost = cal["_nested_iso"] if cal["adopt_isotonic"] else oo["oof"]
    adv = advisory_rule(X, y, cfg)
    cost = cost_analysis(is_fail, probs_for_cost, cfg, X["Tool wear [min]"].to_numpy(), adv)
    calibrator = fit_isotonic(oo["oof"].reshape(-1), np.tile(is_fail, oo["oof"].shape[0])) if cal["adopt_isotonic"] else None
    meta = {"sklearn": sklearn.__version__, "seed": cfg["seed"], "rf_params": params, "calibrated": cal["adopt_isotonic"],
            "costs": cost["costs"], "n_train": int(len(y)), "advisory": adv}
    model = FailureRiskModel(clone(pipe).fit(X, y), calibrator, cost["optimal_threshold"], meta,
                             advisory_min_wear=200.0, advisory_enabled=adv["enabled"])
    return model, {"oof": oo["oof"], "importance": oo.get("importance"), "calibration": cal, "cost": cost}


def evaluate_on(model: FailureRiskModel, X, y, cfg: dict) -> dict:
    proba, p = model.predict_proba(X)
    labels, _ = model.decide(proba, p)                      # labels from the learned alert only
    is_fail = (y != NO_FAIL).to_numpy()
    raw_p = p_fail(proba, model.classes_)
    c_miss, c_fa, c_rep = (cfg["costs"][k] for k in ("missed_failure", "false_alarm", "tool_replacement"))
    adv = model.advisory(X["Tool wear [min]"].to_numpy())
    model_alert = p >= model.threshold

    def cost(alert, forced=None):
        forced = np.zeros(len(y), bool) if forced is None else forced
        fa = np.where(forced, c_rep, c_fa)
        return float(((is_fail & ~alert).sum() * c_miss + (fa * (~is_fail & alert)).sum()) / len(y) * 1000)

    twf = (y == "Tool Wear Failure").to_numpy()
    policy = model_alert | adv
    return {"labels": labels, "p": p, "metrics": {
        "threshold": model.threshold, "n_test": int(len(y)), "n_test_failures": int(is_fail.sum()),
        "model_alert_only": {**any_failure_rates(y, labels), "alerts_per_1000": float(model_alert.mean() * 1000)},
        "model_alert_non_tool_wear_recall": float((model_alert & is_fail & ~twf).sum() / max((is_fail & ~twf).sum(), 1)),
        "with_advisory": {"recall": float((policy & is_fail).sum() / is_fail.sum()),
                          "precision": float((policy & is_fail).sum() / max(policy.sum(), 1)),
                          "alerts_per_1000": float(policy.mean() * 1000),
                          "tool_wear_failures_caught": f"{int((adv & twf).sum())}/{int(twf.sum())}"},
        "failure_f1_macro": failure_f1(y, labels), "pr_auc": float(average_precision_score(is_fail, p)),
        "brier_raw": float(brier_score_loss(is_fail, raw_p)), "brier_final": float(brier_score_loss(is_fail, p)),
        "cost_per_1000": {"model_alert_plus_advisory": cost(policy, adv), "model_alert_only": cost(model_alert),
                          "never_alert": cost(np.zeros(len(y), bool)), "always_alert": cost(np.ones(len(y), bool))},
    }}


# ───────────────────────────── figures ─────────────────────────────
def make_figures(an: dict, is_fail: np.ndarray, out: Path) -> None:
    out.mkdir(exist_ok=True)
    # 1) permutation importance
    imp = an["importance"]
    names = sorted(imp, key=lambda k: imp[k]["mean"])
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.barh(names, [imp[n]["mean"] for n in names], xerr=[imp[n]["std"] for n in names], color="#3b6ea8")
    ax.set_xlabel("Drop in PR-AUC when the input is shuffled (higher = more important)")
    ax.set_title("Permutation importance (validation folds)")
    fig.tight_layout(); fig.savefig(out / "feature_importance.png", dpi=130); plt.close(fig)
    # 2) cost curve (zoomed: 'never alert' is ~9x higher and would flatten the interesting part)
    c = an["cost"]
    lo, hi = c["_curve"].min(), c["_curve"].max()
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.plot(THRESHOLDS, c["_curve"], color="#3b6ea8", lw=2, label="alert + tool-wear advisory")
    ax.axhline(c["cost_per_1000"]["optimal_without_advisory"], color="#888", ls="-.", label="same model, no advisory")
    ax.axvline(c["optimal_threshold"], color="k", ls=":", label=f"optimum = {c['optimal_threshold']:.2f}")
    ax.set_ylim(lo - 0.15 * (hi - lo), hi + 0.25 * (hi - lo))
    ax.text(0.5, 0.93, f"never alerting costs {c['cost_per_1000']['never_alert']:,.0f} per 1,000 readings (off scale)",
            transform=ax.transAxes, ha="center", fontsize=9, color="#b04a4a")
    ax.set_xlabel("Alert threshold on calibrated P(failure)"); ax.set_ylabel("Cost per 1,000 readings")
    ax.legend(loc="center right", fontsize=8); ax.set_title("Choosing the alert threshold by cost")
    fig.tight_layout(); fig.savefig(out / "cost_curve.png", dpi=130); plt.close(fig)
    # 3) reliability diagram, raw vs nested isotonic
    cal = an["calibration"]; p_raw = an["oof"][0]; p_iso = cal["_nested_iso"][0]
    edges = [0, .02, .05, .1, .2, .4, .6, .8, 1.0001]
    fig, ax = plt.subplots(figsize=(5.2, 5))
    ax.plot([0, 1], [0, 1], "k:", label="perfect")
    for p, lab, col in [(p_raw, "raw Random Forest", "#b04a4a"), (p_iso, "isotonic (nested CV)", "#3b6ea8")]:
        b = np.digitize(p, edges) - 1
        xs = [p[b == k].mean() for k in range(len(edges) - 1) if (b == k).sum() >= 5]
        ys = [is_fail[b == k].mean() for k in range(len(edges) - 1) if (b == k).sum() >= 5]
        ax.plot(xs, ys, "o-", color=col, label=lab)
    ax.set_xlabel("Predicted P(failure)"); ax.set_ylabel("Observed failure rate"); ax.legend(); ax.set_title("Reliability (out-of-fold)")
    fig.tight_layout(); fig.savefig(out / "calibration.png", dpi=130); plt.close(fig)


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items() if not k.startswith("_")}
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, float):
        return round(o, 6)
    return o


def get_params(X_tr, y_tr, cfg: dict) -> tuple[dict, dict]:
    """Hyper-parameters + tuning summary. Runs the Optuna search first if best_params.json is missing."""
    if not BEST_PARAMS_PATH.exists():
        print("best_params.json not found: running the Optuna search (python -m ml.tune)")
        res = tune(X_tr, y_tr, cfg)
        write_best(X_tr, y_tr, cfg, res["study"])
    info = json.loads(BEST_PARAMS_PATH.read_text())
    return info["params"], info


def main(data_path: Path, track: bool = True) -> None:
    cfg = load_config()
    X, y = load_clean(data_path)
    X_tr, X_te, y_tr, y_te = split(X, y, cfg)

    # 1) hyper-parameters (Optuna, training split only)
    params, tuning = get_params(X_tr, y_tr, cfg)
    print("Hyper-parameters:", params)

    # 2) evaluate the WHOLE procedure on the untouched test set
    m_tr, _ = fit_risk_model(X_tr, y_tr, params, cfg)
    ev = evaluate_on(m_tr, X_te, y_te, cfg)
    report = classification_report(y_te, ev["labels"], zero_division=0)
    cm = pd.DataFrame(confusion_matrix(y_te, ev["labels"], labels=list(m_tr.classes_)), index=m_tr.classes_, columns=m_tr.classes_)
    print(report); print(cm.to_string())

    # 3) ship: same procedure on all data
    model, an = fit_risk_model(X, y, params, cfg, importance=True)
    make_figures(an, (y != NO_FAIL).to_numpy(), HERE / "figures")
    joblib.dump(model, HERE / "predictive_maintenance.pkl")

    rf = model.pipeline.named_steps["model"]
    eng_cols = list(add_features(X.head(1)).columns)
    metrics = _clean({
        "tuning": {"params": tuning["params"], **{k: tuning["search"][k] for k in ("n_trials_complete", "n_trials_pruned", "best_cv_pr_auc", "baseline_cv_pr_auc")},
                   "final_forest_cv_pr_auc": tuning["final_forest_cv_pr_auc"]},
        "held_out_test": ev["metrics"],
        "calibration": an["calibration"], "cost_analysis": an["cost"],
        "permutation_importance": an["importance"],
        "impurity_importance_engineered": dict(sorted(zip(eng_cols, rf.feature_importances_.round(4).tolist()), key=lambda t: -t[1])),
        "shipped_model": model.meta | {"threshold": model.threshold, "advisory_enabled": model.advisory_enabled},
    })
    (HERE / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (HERE / "classification_report.txt").write_text(
        f"Held-out test set (n={len(y_te)}, {int((y_te != NO_FAIL).sum())} failures); learned-alert threshold {m_tr.threshold:.2f}\n"
        f"Labels below come from the learned alert ONLY. The separate tool-wear advisory (wear >= 200 min) is evaluated in "
        f"metrics.json: it catches {ev['metrics']['with_advisory']['tool_wear_failures_caught']} tool-wear failures at "
        f"{ev['metrics']['with_advisory']['alerts_per_1000']:.0f} alerts per 1,000 readings.\n\n"
        f"{report}\nConfusion matrix (rows = true, columns = predicted)\n{cm.to_string()}\n")
    print(json.dumps({k: metrics[k] for k in ("held_out_test", "shipped_model")}, indent=2))

    # 4) experiment tracking (no-op when MLflow is missing or --no-track)
    with track_run("train", enabled=track, tags={"sklearn": sklearn.__version__, "calibrated": model.meta["calibrated"]}) as tr:
        tr.params({**{f"rf.{k}": v for k, v in params.items()}, "rf.n_estimators": cfg["rf"]["n_estimators"], "seed": cfg["seed"],
                   "test_size": cfg["test_size"], "cv": f"{cfg['cv']['folds']}x{cfg['cv']['repeats']}",
                   **{f"cost.{k}": v for k, v in cfg["costs"].items()}})
        tr.metrics({k: metrics[k] for k in ("held_out_test", "calibration", "tuning")} |
                   {"cost": {k: v for k, v in metrics["cost_analysis"].items() if k in ("optimal_threshold", "cost_per_1000", "at_optimal")},
                    "alert_threshold": model.threshold})
        for f in ("metrics.json", "classification_report.txt", "best_params.json"):
            tr.artifact(HERE / f)
        for f in (HERE / "figures").glob("*.png"):
            tr.artifact(f, "figures")
        tr.artifact(HERE / "predictive_maintenance.pkl", "model")
        print("MLflow run:", tr.run.info.run_id if tr.enabled else "(tracking disabled)")
    print("Calibration adopted:", an["calibration"]["adopt_isotonic"], "| threshold:", model.threshold)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=DATA_PATH)
    ap.add_argument("--no-track", action="store_true", help="do not log to MLflow")
    a = ap.parse_args()
    main(a.data, track=not a.no_track)
