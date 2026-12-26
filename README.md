# DeliveryIQ — Late-Delivery Warning App (Week 3, Track A)

An end-to-end, leakage-safe tabular ML app built on the **DeliveryIQ** starter
(`week3/day2/08_deliveryiq_starter` of the NED AI Bootcamp repo). At checkout it estimates
the probability that a QuickBite order will arrive more than 30 minutes late, flags
high-risk orders, and explains every decision through a Streamlit UI with single-order and
batch-CSV scoring.

All four starter TODOs are completed, plus tests, a metrics/metadata artifact and this
documentation.

| TODO | Where | Status |
| --- | --- | --- |
| 1. `estimated_total_mins` feature | `pipeline.py` | Done — `estimated_prep_mins + 2 × distance_km`, with a one-hot branch for the 0/1 flags |
| 2. Model comparison | `train.py` | Done — Dummy vs LogisticRegression vs DecisionTree vs RandomForest on the same split, PR-AUC selection, validation-tuned cutoff |
| 3. Clean rejected-row logging | `predict.py` | Done — per-row Pydantic rejection reasons, kept in the output table and summarized |
| 4. Batch CSV upload + Model Card | `app.py` | Done — upload tab with rejection reporting and CSV download, plus a metrics / Model Card tab |
| Model card | `MODEL_CARD.md` | Filled in with metrics, cutoff trade-off, mistakes, fairness, drift, when not to use ML |

## Results at a glance

Stratified 60/20/20 split (180 train / 60 validation / 60 sealed test), `random_state=42`.

| Model (validation, default 0.50 cutoff) | Precision | Recall | F1 | ROC-AUC | PR-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| DummyClassifier (most frequent) | 0.000 | 0.000 | 0.000 | 0.500 | 0.117 |
| **LogisticRegression** ← winner | 0.600 | 0.429 | 0.500 | 0.887 | 0.756 |
| DecisionTree (max_depth=3) | 0.500 | 0.714 | 0.588 | 0.832 | 0.413 |
| RandomForest (100 trees) | 0.556 | 0.714 | 0.625 | 0.863 | 0.694 |

The winner was chosen by validation **PR-AUC** (late orders are only ~12% of rows), then
one cutoff was tuned on validation: max F1 with recall ≥ 0.70 → **0.35**.

| Locked cutoff 0.35 | TN | FP | FN | TP | Precision | Recall | F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Validation (n=60, 7 late) | 51 | 2 | 1 | 6 | 0.750 | 0.857 | 0.800 | 0.887 |
| Sealed test — scored once after locking (n=60, 7 late) | 51 | 2 | 2 | 5 | 0.714 | 0.714 | 0.714 | 0.900 |

> These splits contain only 7 late orders each, so the estimates are uncertain (95%
> interval for validation recall ≈ 0.49–0.97). Full discussion, error analysis,
> subgroup table and limitations are in [`MODEL_CARD.md`](MODEL_CARD.md).

## Problem framing & leakage check

- **Target `y`:** `is_late` (1 = `delivery_mins > 30`).
- **Prediction moment:** immediately after checkout.
- **Safe features `X` (6):** `distance_km`, `item_count`, `estimated_prep_mins`,
  `estimated_total_mins` (engineered), `is_rainy`, `is_peak_hour`. All are known at
  checkout.
- **Rejected columns:** `delivery_mins` (target leakage — `is_late` is derived from it),
  `actual_prep_mins` (future leakage — only known after cooking), `order_id` (identifier,
  no generalisable signal), `is_late` (the target).
- **Split before fitting:** the stratified split happens before any imputer, encoder or
  scaler is fitted. All preprocessing lives inside the `Pipeline`, fitted on `X_train`
  only.
- **Enforced in code:** `SAFE_FEATURES` excludes every rejected column,
  `ColumnTransformer(remainder="drop")` drops anything else, and the Pydantic input model
  ignores extra columns such as `delivery_mins` if they appear in an uploaded CSV.

## Project structure

```
.
├── app.py                  # Streamlit UI: single order, batch CSV, Model Card & metrics
├── predict.py              # Pydantic validation + joblib.load scoring (CLI + functions)
├── pipeline.py             # safe features, estimated_total_mins, ColumnTransformer + Pipeline
├── train.py                # split, compare 4 models, tune cutoff, sealed test, save artifacts
├── MODEL_CARD.md           # intended use, metrics, cutoff, mistakes, fairness, limitations
├── README.md
├── requirements.txt
├── .gitignore              # ignores artifacts/, *.joblib, .venv/, __pycache__/ ...
├── data/
│   ├── delivery_orders.csv # 300 fictional training orders
│   └── new_orders.csv      # 6 unlabelled orders for batch-scoring demos
├── tests/
│   └── test_deliveryiq.py  # 24 pytest tests
└── artifacts/              # created by train.py, gitignored (model + metadata + scoreboard)
```

## Setup

Requires Python 3.10+ (tested on Python 3.15.2 with scikit-learn 1.10.0, pandas 3.1.2,
numpy 2.5.5, streamlit 1.69.0, joblib 1.6.0).

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

(If you activate the environment, the `python ...` commands below work as written.)

## Run

Run everything from the repository root, in this order:

```bash
# 1. Train, compare models, tune the cutoff, evaluate the sealed test once, save artifacts
python train.py

# 2. Fresh-process reload + validated batch scoring of data/new_orders.csv
python predict.py

# 3. Tests (trains once, then checks 24 behaviours)
python -m pytest -q

# 4. Launch the Streamlit app
streamlit run app.py
```

`train.py` writes three gitignored files:

- `artifacts/deliveryiq_v1.joblib` — the winning fitted `Pipeline`
- `artifacts/deliveryiq_metadata.json` — cutoff, split sizes, metrics, scoreboard, error rows, subgroup table, library versions
- `artifacts/validation_scoreboard.csv` — the model comparison table

## Streamlit app

`streamlit run app.py` opens a three-tab UI:

1. **Single order** — enter distance, items, estimated prep, rain and peak-hour flags. The
   app validates the inputs, adds `estimated_total_mins`, shows the late probability and
   the warning decision at the sidebar cutoff. If you move the slider away from the
   validated `0.35`, it also shows what the tuned cutoff would have decided.
2. **Batch CSV** — download the example template, upload your own CSV (up to 200 MB), and
   see: rows in file, scored OK, flagged for warning, rejected. The full table shows
   `prob_late`, `warn_late`, `threshold` and `status`; rejected rows list the exact reason
   and are never passed to `.predict_proba()`. Results can be downloaded as CSV. With no
   upload, the bundled `data/new_orders.csv` is scored so the output format is visible
   immediately.
3. **Model Card & Metrics** — validation scoreboard, validation vs sealed-test metrics,
   confusion matrices, and the full `MODEL_CARD.md`.

The sidebar holds the dashboard theme switcher (**Daylight** light mode by default, plus
the dark **Midnight** and **Aurora** palettes — presentation only, no model changes), the
shared threshold slider and a short model summary. Changing the number inputs or the
slider re-runs predictions live. The visual system lives in `ui_theme.py` (palettes + CSS)
and `ui_components.py` (HTML fragments), keeping `app.py` focused on behaviour.

## Input validation (before the model is called)

`OrderInput` in `predict.py` uses Pydantic v2. Invalid single orders raise
`ValidationError`; in batch scoring the row is marked `REJECTED: <field>: <reason>`.

| Field | Rule | Example rejection reason |
| --- | --- | --- |
| `distance_km` | number, `> 0` and `<= 50`, finite | `distance_km: Input should be greater than 0` |
| `item_count` | integer, `1 … 50` | `item_count: Input should be less than or equal to 50` |
| `estimated_prep_mins` | number, `1 … 120`, finite | `estimated_prep_mins: Input should be a finite number` |
| `is_rainy` | integer `0` or `1` | `is_rainy: Input should be less than or equal to 1` |
| `is_peak_hour` | integer `0` or `1` | `is_peak_hour: Input should be less than or equal to 1` |

Extra columns (e.g. `order_id`) are kept in the output table but ignored by the model.
Missing values, NaN/Inf, text in numeric columns and missing required columns are all
rejected per row without crashing the batch.

## How the pieces fit together

- **`pipeline.py`** — `SAFE_FEATURES`, `REJECTED_COLUMNS`, `add_domain_features()` and
  `build_pipeline(classifier)`. Numeric branch: `SimpleImputer(median)` → `StandardScaler`.
  Categorical branch: `SimpleImputer(most_frequent)` → `OneHotEncoder(handle_unknown="ignore")`.
  Both are inside a `ColumnTransformer` inside a `Pipeline`.
- **`train.py`** — `split_orders()` (60/20/20 stratified, seed 42), `classification_metrics()`,
  `cutoff_table()`, `select_cutoff()`, `error_analysis()`, `subgroup_report()` and
  `train_and_save()`. The sealed test set is touched exactly once, after the winning
  model and cutoff are locked. Subgroup error rates are an exploratory post-lock
  diagnostic on pooled validation + test, never a selection signal.
- **`predict.py`** — `OrderInput`, `score_order()`, `score_dataframe()`, `score_csv()`.
  `score_order(..., threshold=None)` uses the validation-tuned cutoff stored in
  `artifacts/deliveryiq_metadata.json` (fallback 0.35, identical to the starter default).
- **`app.py`** — Streamlit UI importing `score_order`, `score_dataframe` and the saved
  pipeline; it never re-implements preprocessing.

## Tests

`python -m pytest -q` runs 24 tests:

- training saves a `Pipeline` artifact, metadata is consistent with the scoreboard and
  confusion-matrix arithmetic, rejected columns never appear in fitted feature names;
- every invalid-input case (negative/zero/huge distance, NaN, Inf, fractional or
  out-of-range items, missing field, out-of-range flags) raises `ValidationError` and a
  "bomb" model proves `.predict_proba()` is **not** called;
- extra/leaky CSV columns (`order_id`, `delivery_mins`, `actual_prep_mins`) are ignored;
- batch scoring scores valid rows, rejects invalid rows with field-specific reasons, and
  survives a CSV containing bad rows and an empty DataFrame;
- `estimated_total_mins` is computed correctly and the input DataFrame is not mutated;
- the `ColumnTransformer` contains `SimpleImputer`, `StandardScaler` and `OneHotEncoder`,
  and unseen flag combinations remain scoreable after fitting;
- cutoff selection maximises F1 subject to the recall floor and handles an unreachable
  floor.

## Stretch goals

Not implemented: `GridSearchCV` tuning and the K-Means customer-grouping tab. With 180
training rows and 23 late orders, cross-validated hyperparameter tuning would mostly fit
noise; the effort went into the validation-tuned cutoff and into honest evaluation
instead. The app and `train.py` are structured so either stretch can be added later.

## Data & attribution

- Starter code, brief and synthetic QuickBite data: NED AI Bootcamp, Week 3
  (`week3/day2/08_deliveryiq_starter`), used for Track A of the Week 3 assignment.
- Data is fictional; no real customers, riders, phone numbers, CNICs or addresses exist in
  the dataset.
- Model Card: [`MODEL_CARD.md`](MODEL_CARD.md).
