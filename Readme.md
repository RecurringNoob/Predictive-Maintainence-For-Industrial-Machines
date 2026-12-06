# 🔧 Predictive Maintenance for Industrial Machines

> IoT sensor stream → FastAPI → calibrated ML failure-risk model → live dashboard.

An end-to-end demo: an ESP32 publishes readings to ThingSpeak, a FastAPI backend polls them, runs a scikit-learn model,
stores everything in PostgreSQL, and a Next.js dashboard shows live machine health, failure risk, and maintenance advisories.

> ### ⚠️ Read this first: what is real and what is not
> * The model is trained on **AI4I 2020, a *synthetic* dataset** whose failures follow fixed rules. Strong scores
>   show the model recovers those rules, **not** that it will predict failures on a physical machine.
> * The current ESP32 rig **measures only air temperature**. Process temperature, RPM and torque are filled with
>   constants and tool wear is a counter, so **live predictions on that data are not meaningful**
>   (see [What the hardware can support](#what-the-hardware-can-support)). Every such reading carries `assumed_features`.
> * Cost figures below use **illustrative costs**, not measured ones. Edit `backend/ml/config.yaml`.

---

## Table of contents
[Architecture](#architecture) · [Repository layout](#repository-layout) · [Getting started](#getting-started) · [Dashboard](#dashboard) ·
[API](#api) · [ML model](#ml-model) · [Limitations](#limitations) · [Hardware](#hardware) · [Testing](#testing) · [Known issues](#known-issues)

## Architecture

```
ESP32 (DHT11, INA219)  ──MQTT──▶  ThingSpeak  ──REST poll (15 s)──▶  FastAPI backend ──▶ PostgreSQL
                                                                       │  IoT poller · MLService · REST + SSE
                                                                       ▼
                                                              Next.js dashboard (live + history + manual predict)
```

| Layer | Technology |
|---|---|
| Firmware | ESP32 + Arduino (*source not included in this repository*) |
| Backend | FastAPI, SQLAlchemy (async), APScheduler, Python 3.11 image (tests run on 3.12) |
| ML | scikit-learn Random Forest + isotonic calibration; Optuna (tuning), SHAP (explanations), MLflow (tracking), XGBoost / LightGBM (comparison only) |
| Database | PostgreSQL / TimescaleDB (SQLite in tests) |
| Frontend | Next.js 15 (standalone build), React 18, Tailwind, Recharts |

## Repository layout

```
docker-compose.yml · .env.example          whole stack: db + backend + dashboard
backend/
├── main.py · config.py · database.py      app factory, settings, async engine + column migration
├── routers/ · schemas/ · models/          REST + SSE, pydantic, SQLAlchemy
├── services/ml_service.py                 the ONLY code that loads or calls the model
├── services/thingspeak.py · iot_poller.py · sse_manager.py
├── ml/
│   ├── config.yaml                        seed, CV, tuning, cost assumptions
│   ├── data/ai4i2020.csv                  training data (see Dataset)
│   ├── data.py · features.py · pipeline.py · model.py · evaluate.py
│   ├── tune.py                            Optuna search  -> best_params.json
│   ├── train.py                           calibrate -> choose threshold -> explain -> save -> log to MLflow
│   ├── explain.py                         SHAP (dev-time)
│   ├── tracking.py                        optional MLflow wrapper
│   ├── compare_models.py · sensor_ablation.py
│   ├── predictive_maintenance.pkl         shipped FailureRiskModel
│   ├── metrics.json · classification_report.txt · shap_summary.json · best_params.json
│   ├── model_comparison.{csv,md} · sensor_ablation.md
│   └── figures/                           importance, SHAP, cost curve, calibration
├── test/                                  112 pytest tests
├── Dockerfile · .dockerignore
├── requirements.txt                       runtime only
└── requirements-dev.txt                   tests + training + Optuna/SHAP/MLflow
frontend/                                  Next.js app + Dockerfile
```

## Getting started

### With Docker
```bash
cp .env.example .env            # set THINGSPEAK_* (optional) and POSTGRES_PASSWORD
docker compose up --build
# dashboard  http://localhost:9002        API docs  http://localhost:8000/docs
```
`NEXT_PUBLIC_API_URL` is baked into the dashboard image **at build time** and must be the API URL as seen from *your browser*.
The model is mounted from `backend/ml/`, so a retrained model takes effect after `docker compose restart backend`.

### Without Docker
```bash
# Backend
cd backend
python -m venv venv && source venv/bin/activate
pip install -r requirements-dev.txt        # runtime only: requirements.txt
uvicorn main:app --reload --port 8000      # run from backend/: the model imports the `ml` package

# Frontend
cd frontend && npm install
NEXT_PUBLIC_API_URL=http://localhost:8000 npm run dev      # http://localhost:9002
```

| Variable | Purpose |
|---|---|
| `DATABASE_URL` | `postgresql+asyncpg://user:pass@localhost:5432/maintenance` |
| `THINGSPEAK_CHANNEL_ID`, `THINGSPEAK_READ_API_KEY` | ingest |
| `POLL_INTERVAL_SECONDS` | default 15 (ThingSpeak's free tier is rate-limited to about this) |
| `MODEL_PATH` | default `ml/predictive_maintenance.pkl` |
| `MODEL_VERSION` | stored with every prediction |
| `CORS_ORIGINS` | JSON list of allowed browser origins; default `["http://localhost:9002","http://localhost:5173","http://localhost:3000"]` |

Existing databases are upgraded automatically on startup: `init_db()` adds the new `predictions` columns without touching existing rows.
The backend runs **one** uvicorn worker on purpose: every worker would start its own ThingSpeak poller and ingest each reading once per worker.

## Dashboard

The *Latest ML Prediction* card (and the *Manual Prediction* result) now show, beside the label and confidence:

* **Failure risk**: the calibrated P(any failure), with an **ALERT** badge when it crosses the cost-optimal threshold (0.09);
* a **tool-worn advisory** (amber) when wear ≥ 200 min, independent of the alert;
* the existing *Incomplete Sensor Data* warning when inputs are assumed.

`/v1/status` escalates a healthy machine with a worn tool to *Attention Required*. Predictions stored before these fields existed show no risk row.
The *Manual Prediction* page no longer falls back to a **random simulated result** when the API is unreachable: it shows an error instead.

## API

Base path `/v1`. `GET /readings`, `/readings/latest`, `POST /readings`, `GET /predictions`, `/predictions/latest`,
`GET /status`, `GET /stream` (SSE: `reading` and `prediction` events), and `POST /predict`:

```jsonc
// POST /v1/predict  → 200
{
  "reading": { ... },
  "prediction": { "failure_type": "Power Failure", "confidence": 0.87, "model_version": "v1",
                  "failure_probability": 0.87, "alert": true, "tool_wear_advisory": false, ... },
  "failure_probability": 0.87,     // calibrated P(any failure)
  "alert": true,                   // failure_probability >= the cost-optimal threshold (0.09)
  "tool_wear_advisory": false      // worn tool: replace soon (separate from `alert`)
}
```
`failure_probability`, `alert` and `tool_wear_advisory` are also on `/predictions/*`, `/status` and the SSE `prediction` event
(`null` for rows created before they existed).

---

## ML model

### Problem and data
Classify a machine reading into **No Failure / Heat Dissipation / Power / Overstrain / Tool Wear**.
Data: the **AI4I 2020 Predictive Maintenance Dataset** (S. Matzka, *Explainable Artificial Intelligence for Predictive
Maintenance Applications*, AI4I 2020; [UCI repository](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset),
CC BY 4.0). `ml/data/ai4i2020.csv` is a bundled copy of the 10,000-row table: verify it against the official source before publishing.
Only 330 of 9,973 rows are failures (3.3%), so **accuracy is meaningless**; we report precision, recall, PR-AUC and Brier score.

Cleaning (`ml/data.py`): the 18 *Random Failures* rows are dropped (injected at random, so unpredictable by construction)
and 9 rows labelled failure-but-"No Failure" are dropped as contradictory.

### Method, and why the numbers can be trusted
1. **No resampling anywhere.** Imbalance is handled with class weights. (The previously committed model's scaler statistics
   matched an *oversampled* dataset, which inflates scores and distorts probabilities.)
2. **Stratified 80/20 split; the test set is used once**, after every choice (hyper-parameters, calibration, threshold) is fixed.
   Tuning and training share one `split()` so the search never sees test rows. The *whole* procedure is evaluated on the test set, then re-run on all data for the shipped model.
3. **Repeated stratified 5-fold CV (×3)** for every comparison; mean ± std reported.
4. Feature engineering lives **inside the pipeline** (`ml/features.py`), so inference cannot drift from training.

Engineered features: `temp_diff` = process − air temperature, `power_w` = torque × angular speed, `strain` = wear × torque.

### Model comparison (5-fold × 3 CV)

| Model | Failure recall | Failure precision | Failure-class F1 (macro) | PR-AUC | Brier |
|---|---|---|---|---|---|
| Logistic regression (raw) | 0.997 ± 0.006 | 0.182 ± 0.010 | 0.376 ± 0.018 | 0.683 ± 0.063 | 0.1113 ± 0.0076 |
| Logistic regression (+features) | 0.997 ± 0.006 | 0.190 ± 0.010 | 0.377 ± 0.016 | 0.659 ± 0.066 | 0.1069 ± 0.0069 |
| Random Forest (raw) | 0.747 ± 0.051 | 0.818 ± 0.061 | 0.593 ± 0.050 | 0.832 ± 0.034 | 0.0135 ± 0.0011 |
| Random Forest (+features) | 0.860 ± 0.013 | 0.931 ± 0.023 | 0.716 ± 0.020 | 0.928 ± 0.011 | 0.0070 ± 0.0008 |
| HistGradientBoosting (+features) | 0.833 ± 0.015 | 0.889 ± 0.042 | 0.694 ± 0.021 | 0.902 ± 0.015 | 0.0081 ± 0.0014 |
| XGBoost (+features) | 0.878 ± 0.024 | 0.707 ± 0.050 | 0.729 ± 0.021 | 0.924 ± 0.012 | 0.0121 ± 0.0016 |
| LightGBM (+features) | 0.839 ± 0.024 | 0.870 ± 0.036 | 0.695 ± 0.035 | 0.907 ± 0.015 | 0.0086 ± 0.0011 |

* "Failure recall / precision" = *a failure of any type is flagged*, using the argmax label. Prefer **PR-AUC and Brier** for comparison:
  class-weighted models such as logistic regression flag almost everything (100% recall, 19% precision), which argmax recall hides.
* **Feature engineering matters most**: Random Forest on raw inputs gets PR-AUC 0.83, with engineered features 0.93.
* Random Forest and XGBoost are tied on PR-AUC (0.928 vs 0.924, std ≈ 0.01); LightGBM (0.907) and HistGradientBoosting (0.902) trail slightly.
  The Random Forest has the best **Brier score** among them (0.0070) and the highest precision, so it is shipped. Only the Random Forest was tuned; the others use fixed, reasonable settings, so a tuned booster might close the gap.

### Hyper-parameter tuning (Optuna)
`python -m ml.tune` runs a resumable Optuna study (TPE sampler, median pruning; stored in `ml/optuna_study.db`) on the **training split only**, maximising CV PR-AUC of P(any failure).
The previous grid-search winner is enqueued as trial 0, so the report can say whether the search beat it.

| | CV PR-AUC (100 trees, search) | CV PR-AUC (300 trees, final) |
|---|---|---|
| Previous grid-search winner | 0.9267 | 0.9304 |
| **Optuna best** (15 complete + 25 pruned trials) | 0.9294 | 0.9309 |

Best parameters: `min_samples_leaf=3`, `max_features=0.567`, `max_depth=None`, `class_weight=balanced`, `criterion=gini`. **The improvement is +0.0006 PR-AUC, far below the fold-to-fold spread (≈ 0.01): in practice the Random Forest is insensitive to these settings on this dataset.**
The tuned values are used because they are no worse, not because they are meaningfully better. (Optuna optimised ranking quality, so the raw forest's Brier score is slightly worse than before; the calibration step below corrects probabilities.)

### Held-out test results
1,995 rows, 66 failures. Labels come from the learned alert at its cost-chosen threshold (0.08 for this split).

```
                          precision    recall  f1-score   support

Heat Dissipation Failure       0.85      1.00      0.92        22
              No Failure       1.00      1.00      1.00      1929
      Overstrain Failure       0.76      1.00      0.86        16
           Power Failure       0.95      1.00      0.97        19
       Tool Wear Failure       0.00      0.00      0.00         9

                accuracy                           0.99      1995
               macro avg       0.71      0.80      0.75      1995
            weighted avg       0.99      0.99      0.99      1995

Confusion matrix (rows = true, columns = predicted)
                          Heat Dissipation Failure  No Failure  Overstrain Failure  Power Failure  Tool Wear Failure
Heat Dissipation Failure                        22           0                   0              0                  0
No Failure                                       4        1921                   3              1                  0
Overstrain Failure                               0           0                  16              0                  0
Power Failure                                    0           0                   0             19                  0
Tool Wear Failure                                0           7                   2              0                  0
```

* Heat, power and overstrain failures: **100% recall** (all caught).
* Tool-wear failures are **not** predicted by the classifier (0/9): see [the tool-wear advisory](#tool-wear-is-a-coin-flip-so-it-is-an-advisory-not-a-prediction).
* Only 66 test failures exist, so single-class numbers are noisy; the CV table above is the more stable estimate.

### Explainability

#### Permutation importance
![feature importance](backend/ml/figures/feature_importance.png)

Drop in PR-AUC when a raw input is shuffled (validation folds, mean ± std):

| Input | Importance |
|---|---|
| Torque [Nm] | 0.76 ± 0.01 |
| Rotational speed [rpm] | 0.56 ± 0.02 |
| Air temperature [K] | 0.54 ± 0.03 |
| Process temperature [K] | 0.36 ± 0.05 |
| Tool wear [min] | 0.36 ± 0.02 |
| Type | 0.04 ± 0.01 |

Shuffling a raw input also breaks every engineered feature built from it, so importance is **shared**: air and process temperature matter *together* through `temp_diff`;
torque matters through `power_w` and `strain`.

#### SHAP (`python -m ml.explain`)
![SHAP importance](backend/ml/figures/shap_importance.png)

TreeSHAP on the Random Forest is **exact**: for every row, base value + Σ SHAP = predicted class probability (max error over 1,030 rows: 2e-14).
Because P(any failure) = 1 − P(No Failure), the sign-flipped SHAP values of *No Failure* are exactly the SHAP values of failure risk. Mean |SHAP| for P(any failure), over all 330 failures plus 700 random healthy rows:

| Feature | mean abs SHAP |
|---|---|
| `power_w` | 0.191 |
| `strain` | 0.158 |
| `temp_diff` | 0.113 |
| `Rotational speed [rpm]` | 0.097 |
| `Tool wear [min]` | 0.085 |
| `Torque [Nm]` | 0.061 |
| `Air temperature [K]` | 0.017 |
| `Process temperature [K]` | 0.014 |
| `Type` | 0.009 |

The per-class panel shows the physics the model learned: `power_w` drives power failures, `strain` overstrain, `temp_diff` and RPM heat dissipation, tool wear the tool-wear class.
Highest-confidence example per class:

| Class | Reading | Top drivers (SHAP) |
|---|---|---|
| Heat Dissipation | air 302.4 K, process 310.7 K, 1362 rpm, 54.8 Nm, wear 155 min | `temp_diff` (+0.47), `Rotational speed [rpm]` (+0.15), `Tool wear [min]` (+0.06) |
| Overstrain | air 299.1 K, process 310.0 K, 1367 rpm, 56.3 Nm, wear 203 min | `strain` (+0.43), `Tool wear [min]` (+0.11), `power_w` (+0.09) |
| Power | air 298.9 K, process 309.1 K, 2861 rpm, 4.6 Nm, wear 143 min | `power_w` (+0.19), `Torque [Nm]` (+0.19), `Rotational speed [rpm]` (+0.15) |
| Tool Wear | air 300.5 K, process 309.9 K, 1397 rpm, 45.9 Nm, wear 210 min | `Tool wear [min]` (+0.28), `Torque [Nm]` (+0.09), `strain` (+0.08) |

![SHAP beeswarm](backend/ml/figures/shap_beeswarm.png)
![SHAP example](backend/ml/figures/shap_example_power_failure.png)

Explain a single reading: `python -m ml.explain --type M --air 300 --process 310 --rpm 2800 --torque 60 --wear 50`.
Notes: SHAP explains the **raw, class-weighted forest score** (its base value is inflated by the balanced class weights, which is exactly why calibration is needed); the isotonic calibrator that follows is monotone, so it does not change which features drive a prediction.
`shap` is a dev-time dependency: **the API does not return per-prediction explanations.**

### Probability calibration

![calibration](backend/ml/figures/calibration.png)

Calibrators are scored with **nested cross-validation** on out-of-fold probabilities (6 independent estimates), so they are always
evaluated on rows they never saw. Rule fixed in `config.yaml` *before* running: adopt only if the mean relative Brier gain ≥ 5 % **and** ECE falls.

| P(any failure) | Brier | Log-loss | ECE | Brier gain vs raw |
|---|---|---|---|---|
| Raw Random Forest | 0.00699 | 0.0281 | 0.0066 | n/a |
| Platt (sigmoid) | 0.00617 | 0.0264 | 0.0041 | 11.7% ± 0.2% |
| **Isotonic** | **0.00595** | **0.0268** | **0.0013** | **14.8% ± 1.0%** (6/6 runs pass) |

**Decision: isotonic calibration is adopted** and shipped inside the model. Independent confirmation on the held-out test set: Brier
0.00666 → 0.00541. Caveats: the improvement is concentrated at low probabilities, and the mid-range bins in the reliability plot hold few rows, so they are noisy.
Platt scaling cleared the bar.

### Choosing the alert threshold by cost

![cost curve](backend/ml/figures/cost_curve.png)

A missed failure and a false alarm have very different costs, so the alert threshold is chosen to **minimise expected cost**, not to maximise F1.
**Assumed (illustrative) costs:** missed failure = 10,000, false alarm = 500,
early tool replacement = 500 (a 20:1 ratio). **Replace these in `backend/ml/config.yaml` and re-run `python -m ml.train`.**
For perfectly calibrated probabilities the optimum is C_fa / (C_fa + C_miss) = 0.048; the empirical optimum on out-of-fold
probabilities is **0.09**, and every threshold from 0.06 to 0.15 is within 5 % of the best cost, so the choice is not knife-edge.

Expected cost per 1,000 readings (out-of-fold, all data; alert = learned alert **or** tool-wear advisory):

| Policy | Cost | vs. never alerting |
|---|---|---|
| Never alert (run to failure) | 330,893 | n/a |
| Always alert | 483,455 | +46% |
| Threshold 0.50 | 37,819 | -89% |
| Threshold 0.30 | 37,835 | -89% |
| **Cost-optimal (0.09)** | **35,863** | **-89%** |

At the optimum the system raises about 103 alerts per 1,000 readings and catches 99.7% of failures
(precision 32%, including advisories). **Business impact under these assumptions:** about 89% lower expected cost than running to failure
(held-out test: 37,594 vs 330,827 per 1,000, 89% lower).
This is only as good as the cost numbers: it is a framework for your plant's figures, not a forecast.

**Sensitivity: the cost ratio changes the policy.** Re-optimising under other miss-to-false-alarm ratios:

| Miss : false-alarm | Tool-wear advisory | Alert threshold | Cost / 1,000 | Recall | Precision | Alerts / 1,000 |
|---|---|---|---|---|---|---|
| 2:1 | off | 0.34 | 5,749 | 85% | 94% | 30 |
| 5:1 | off | 0.29 | 13,085 | 85% | 94% | 30 |
| 10:1 | off | 0.10 | 24,917 | 87% | 83% | 35 |
| 20:1 | on | 0.09 | 35,863 | 100% | 32% | 103 |
| 50:1 | on | 0.09 | 37,368 | 100% | 32% | 103 |
| 100:1 | on | 0.09 | 39,874 | 100% | 32% | 103 |

#### Tool wear is a coin-flip, so it is an advisory, not a prediction
In AI4I, once a tool passes ≈200 min of wear it fails at random. Of the 799 rows at ≥ 200 min only 5.5% are tool-wear failures, and no model can tell which.
So the learned alert covers heat, power and overstrain, and a **separate advisory** ("replace tool at ≥ 200 min")
is switched on only when it pays for itself: expected failure cost avoided = 5.5% × 10,000 = 551 against 500 to replace.
**That is a near-tie** (advisory on at 20:1, 50:1, 100:1; off at 2:1, 5:1, 10:1): it lowers cost by 4% in cross-validation but was +1% on the small test set
(9 events), so treat it as break-even and decide it with real costs. Keeping it separate also keeps the learned alert's threshold stable (0.10 at 10:1, 0.09 at 100:1);
folded into one threshold, the optimum would collapse to 0.03, below the 5.5% tool-wear failure rate, so it would alert on worn tools indiscriminately.

### What the hardware can support

`python -m ml.sensor_ablation`, same tuned model, same CV:

| Sensors available                                   |   PR-AUC |   Failure recall |   Failure precision |
|:----------------------------------------------------|---------:|-----------------:|--------------------:|
| Today's rig: air temp + machine type + wear counter |     0.14 |             0.18 |                0.19 |
| + real process temperature (thermocouple)           |     0.15 |             0.17 |                0.19 |
| + real RPM (hall sensor)                            |     0.67 |             0.56 |                0.69 |
| + torque (e.g. from motor current): all 5 signals   |     0.93 |             0.86 |                0.93 |

The shipped rig sits on the first row: **PR-AUC 0.14 against a chance level of 0.03, with 18% recall and 19% precision**. The model is not the bottleneck: **real RPM and torque are**.
The plan in the hardware section (hall sensor for RPM, motor current for a torque proxy, thermocouple for process temperature) is what moves it to the last row (PR-AUC 0.93).
Better still, collect labelled data from your own machine (even a test rig with induced faults) and retrain on the signals you actually measure.

### Experiment tracking (MLflow)

`train.py` and `compare_models.py` log to MLflow (SQLite store `backend/ml/mlflow.db`, artefacts in `backend/ml/mlartifacts/`; both git-ignored):
hyper-parameters, cost assumptions, every held-out / calibration / cost metric, `metrics.json`, the report, figures, and the model file. `compare_models` writes one nested run per model.

```bash
cd backend && mlflow ui --backend-store-uri sqlite:///ml/mlflow.db      # http://localhost:5000
MLFLOW_TRACKING_URI=http://my-server:5000 python -m ml.train          # or log to a remote server
python -m ml.train --no-track                                          # or skip it; training works without MLflow installed
```

### Retraining and reproducing

```bash
cd backend
python -m ml.tune              # optional: Optuna search (resumable; --timeout 240 per call) -> ml/best_params.json
python -m ml.train             # ~3-5 min on 1 CPU: calibrate, choose threshold, evaluate, save, log
python -m ml.explain           # SHAP figures + ml/shap_summary.json
python -m ml.compare_models    # baseline comparison  -> ml/model_comparison.{csv,md}
python -m ml.sensor_ablation   # sensor-set ablation  -> ml/sensor_ablation.md
```
`scikit-learn` must match the version that produced the pickle (pinned to 1.4.2). The shipped model was trained and verified in an environment with the pinned numpy 1.26.4 / pandas 2.2.2.
The README's numbers are copied from the generated files; re-running a script changes the files, not this text.

## Limitations

* **Synthetic data.** Failures follow fixed rules; performance on real machines is unknown and likely lower. The engineered features effectively encode those rules.
* **Live inputs are mostly assumed** (see above); until RPM and torque are measured, live predictions carry no information.
* **Tool wear is not predictable** from this data (random once worn); handled by an advisory, which is a near cost tie.
* **Cost numbers are illustrative.** The threshold, the advisory and every "saving" figure depend on them.
* **Small event counts** (330 failures; 66 in the test set; 45 tool-wear), so per-class results are noisy.
* **Optuna found no meaningful improvement** over the grid-search winner (see above).
* **SHAP explains the raw class-weighted forest score**, is computed offline, and is not exposed per prediction by the API.
* **Not time-series:** AI4I rows are independent snapshots, so there is no temporal split, rolling-window features, drift monitoring or remaining-useful-life model.
* **Baselines other than the Random Forest are untuned**; calibration gains are small in absolute terms.
* Single dataset, single random seed for the held-out split (CV variance is reported separately).

## Hardware

| Sensor | Interface | Pin |
|---|---|---|
| DHT11 (air temperature) | Digital | GPIO4 |
| INA219 (voltage / current) | I²C | SDA GPIO21, SCL GPIO22 |

Recommended additions: an **AS5600 / hall sensor** for RPM, the INA219 current as a **torque proxy**, and a **MAX6675 thermocouple** for process temperature.
The firmware source is not in this repository.

## Testing

```bash
cd backend
pip install -r requirements-dev.txt
pytest                      # 112 tests, ~10 s
```

| File | What it covers |
|---|---|
| `test_features.py` | engineered-feature maths, no input mutation, missing columns |
| `test_pipeline.py` | cleaning, pipeline probabilities, pickle round-trip, determinism, calibrator, `decide()` logic, held-out quality gate |
| `test_evaluate.py` | metric and cost-curve helpers with hand-computed values |
| `test_ml_service.py` | loading errors, known failure modes alert with the right label, alert/label consistency, tool-wear boundary |
| `test_api.py` | REST endpoints, `/v1/predict` regressions, persisted risk fields, deterministic "latest" (SQLite, real tiny model) |
| `test_database.py` | the column migration: adds columns, keeps rows, idempotent |
| `test_sse.py` | the live stream carries the risk fields |
| `test_tune.py` · `test_explain.py` · `test_tracking.py` | Optuna study (bounds, resumability), SHAP additivity and driver ranking, MLflow logging and graceful no-op |
| `test_config.py` · `test_processing.py` | CORS defaults, request validation |

Tests train a small real model once per session instead of pickling mocks; tests for Optuna / SHAP / MLflow skip themselves if those dev packages are missing.
Verified under Python 3.12 in a fresh environment built from `requirements-dev.txt` (numpy 1.26.4, pandas 2.2.2, scikit-learn 1.4.2).
The frontend type-checks (`npx tsc --noEmit`) and builds in standalone mode.

## Known issues
* The Docker setup was validated piece by piece (compose file against the compose-spec schema, `next build` standalone output, backend startup against a legacy database) but **not built end-to-end with a Docker daemon**; expect to fix small things on the first `docker compose up --build`.
* **Mock data in the dashboard:** the *History* page renders `historicalReadings` from `src/lib/data.ts` and never calls the API (`fetchHistoricalReadings` exists but is unused); the *Alerts* panel, *Admin* page and user menu are mock too; the header status falls back to a random value when the API is unreachable.
* `backend/maintenance.db` (demo data) is committed; it is now git-ignored by its correct name, but a tracked file stays tracked until you `git rm --cached` it.
* `anyio==4.6.2` is marked *yanked* on PyPI.
* No CI workflow or firmware source in the repository.
* Five unused imports remain in `routers/readings.py` and `services/iot_poller.py` (pre-existing).
