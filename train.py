"""
DeliveryIQ - File 2 of 4: train.py
==================================
Run from the repository root:
  python train.py

What happens here (in this order)
---------------------------------
1. Load the 300 orders and add the checkout-safe ``estimated_total_mins`` feature.
2. Split 60 / 20 / 20 (train / validation / sealed test), stratified on ``is_late``,
   with ``random_state=42`` - BEFORE any imputer, encoder or scaler is fitted.
3. Fit the Dummy baseline + 3 candidate pipelines on the SAME training rows and score
   them on the SAME validation rows at the default 0.50 cutoff.
4. Pick the winner by validation PR-AUC (average precision) - a threshold-free metric
   that behaves better than F1 on a 12% positive class with only 7 late validation orders.
5. Tune ONE decision cutoff on validation: maximise F1 subject to recall >= 0.70.
6. Lock the model + cutoff, then evaluate ONCE on the sealed test rows.
7. Save the winning Pipeline with joblib.dump() plus a JSON metadata file (cutoff,
   metrics, split sizes, error examples) used by predict.py and app.py.

TODO 2 (completed): candidates are compared on the exact same split using PR-AUC/ROC-AUC
in addition to the default-cutoff Precision/Recall/F1, and the cutoff is tuned on validation.
"""

from __future__ import annotations

import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from pipeline import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    REJECTED_COLUMNS,
    SAFE_FEATURES,
    TARGET_COL,
    add_domain_features,
    build_pipeline,
)

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "delivery_orders.csv"
ARTIFACT_DIR = ROOT / "artifacts"
ARTIFACT_PATH = ARTIFACT_DIR / "deliveryiq_v1.joblib"
METADATA_PATH = ARTIFACT_DIR / "deliveryiq_metadata.json"
SCOREBOARD_PATH = ARTIFACT_DIR / "validation_scoreboard.csv"

RANDOM_STATE = 42
DEFAULT_CUTOFF = 0.50  # used only for the apples-to-apples scoreboard

# Cutoff search on validation: candidate grid, and the recall floor we refuse to go below.
CUTOFF_GRID = [round(0.05 * i, 2) for i in range(4, 14)]  # 0.20, 0.25, ..., 0.65
MIN_RECALL = 0.70

# Candidate models. Dummy is the baseline; it is never eligible to be saved.
CANDIDATES = [
    ("DummyClassifier", DummyClassifier(strategy="most_frequent")),
    ("LogisticRegression", LogisticRegression(max_iter=1000)),
    ("DecisionTree(depth=3)", DecisionTreeClassifier(max_depth=3, random_state=RANDOM_STATE)),
    (
        "RandomForest(100)",
        RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE),
    ),
]


# ---------------------------------------------------------------------------
# Splitting and metrics helpers
# ---------------------------------------------------------------------------
def split_orders(orders: pd.DataFrame):
    """Stratified 60/20/20 split (train / validation / sealed test), random_state=42.

    Nothing is fitted here: this function only returns row slices. All preprocessing is
    fitted later, inside the Pipeline, on X_train alone.
    """
    X = orders[SAFE_FEATURES]
    y = orders[TARGET_COL]

    X_pool, X_test, y_pool, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_pool, y_pool, test_size=0.25, random_state=RANDOM_STATE, stratify=y_pool
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def classification_metrics(y_true, proba, threshold: float) -> dict:
    """Confusion matrix counts + precision, recall, F1, ROC-AUC and PR-AUC at a cutoff."""
    y_true = np.asarray(y_true)
    proba = np.asarray(proba, dtype=float)
    preds = (proba >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    return {
        "cutoff": round(float(threshold), 2),
        "accuracy": round(float(accuracy_score(y_true, preds)), 3),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 3),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 3),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 3),
        "roc_auc": round(float(roc_auc_score(y_true, proba)), 3),
        "pr_auc": round(float(average_precision_score(y_true, proba)), 3),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def cutoff_table(y_true, proba, grid=CUTOFF_GRID) -> pd.DataFrame:
    """Precision / recall / F1 for every candidate cutoff on the validation rows."""
    rows = []
    for cutoff in grid:
        m = classification_metrics(y_true, proba, cutoff)
        rows.append({
            "Cutoff": m["cutoff"],
            "Precision": m["precision"],
            "Recall": m["recall"],
            "F1": m["f1"],
            "TP": m["tp"],
            "FP": m["fp"],
            "FN": m["fn"],
            "Recall>=floor": m["recall"] >= MIN_RECALL,
        })
    return pd.DataFrame(rows)


def select_cutoff(y_true, proba, grid=CUTOFF_GRID, min_recall: float = MIN_RECALL) -> float:
    """Pick ONE cutoff on validation: highest F1 with recall >= floor.

    Tie-breaks (in order): higher precision, then higher cutoff. The "higher cutoff"
    tie-break makes the warning more conservative when two cutoffs give the same F1,
    i.e. it prefers fewer false alarms for the same F1.
    """
    table = cutoff_table(y_true, proba, grid=grid)
    eligible = table[table["Recall"] >= min_recall]
    if eligible.empty:  # fall back to the best F1 overall if the floor is unreachable
        eligible = table
    eligible = eligible.sort_values(
        ["F1", "Precision", "Cutoff"], ascending=[False, False, False]
    )
    return float(eligible.iloc[0]["Cutoff"])


def error_analysis(
    orders: pd.DataFrame,
    X: pd.DataFrame,
    y: pd.Series,
    proba,
    threshold: float,
) -> pd.DataFrame:
    """Return misclassified rows with their inputs and (post-hoc) realised outcomes.

    ``actual_prep_mins`` and ``delivery_mins`` are joined here ONLY to explain mistakes
    after the fact. They are never passed to the model.
    """
    frame = orders.loc[
        X.index,
        ["order_id", "actual_prep_mins", "delivery_mins", *SAFE_FEATURES],
    ].copy()
    frame["actual_late"] = y.loc[X.index].astype(int).to_numpy()
    frame["prob_late"] = np.round(np.asarray(proba, dtype=float), 3)
    frame["predicted_late"] = (
        np.asarray(proba, dtype=float) >= threshold
    ).astype(int)

    frame["error_type"] = ""
    frame.loc[
        (frame["actual_late"] == 0) & (frame["predicted_late"] == 1), "error_type"
    ] = "FP (false alarm)"
    frame.loc[
        (frame["actual_late"] == 1) & (frame["predicted_late"] == 0), "error_type"
    ] = "FN (missed late order)"

    errors = frame[frame["error_type"] != ""].sort_values(
        ["error_type", "prob_late"], ascending=[True, False]
    )
    return errors


def _records(df: pd.DataFrame) -> list[dict]:
    """JSON-safe list of records (converts numpy scalars to plain Python types)."""
    return json.loads(df.to_json(orient="records"))


def _subgroup_stats(flags: pd.Series, y: pd.Series, preds: np.ndarray) -> dict:
    """Counts and error rates for one binary group mask."""
    f = np.asarray(flags, dtype=bool)
    y_arr = np.asarray(y, dtype=int)
    tp = int(((y_arr == 1) & (preds == 1) & f).sum())
    fn = int(((y_arr == 1) & (preds == 0) & f).sum())
    fp = int(((y_arr == 0) & (preds == 1) & f).sum())
    tn = int(((y_arr == 0) & (preds == 0) & f).sum())
    return {
        "n": int(f.sum()),
        "late": tp + fn,
        "predicted_positive": tp + fp,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "recall": round(tp / (tp + fn), 3) if (tp + fn) else None,
        "precision": round(tp / (tp + fp), 3) if (tp + fp) else None,
        "false_positive_rate": round(fp / (fp + tn), 3) if (fp + tn) else None,
    }


def subgroup_report(
    X_val: pd.DataFrame,
    y_val: pd.Series,
    proba_val,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    proba_test,
    threshold: float,
) -> list[dict]:
    """Exploratory error-rate breakdown by subgroup on pooled validation + test rows.

    Runs ONLY after the model and cutoff are locked. It is a diagnostic for fairness
    and limitations, never a model-selection signal. Pools validation + test (n=120)
    because each split alone has only 7 late orders.
    """
    X = pd.concat([X_val, X_test])
    y = pd.concat([y_val, y_test])
    proba = np.concatenate([np.asarray(proba_val), np.asarray(proba_test)])
    preds = (proba >= threshold).astype(int)

    groups: list[tuple[str, str, pd.Series]] = [
        ("is_rainy=0 (dry)", "is_rainy", X["is_rainy"] == 0),
        ("is_rainy=1 (rainy)", "is_rainy", X["is_rainy"] == 1),
        ("is_peak_hour=0 (off-peak)", "is_peak_hour", X["is_peak_hour"] == 0),
        ("is_peak_hour=1 (peak)", "is_peak_hour", X["is_peak_hour"] == 1),
        ("distance <= 3 km", "distance_band", X["distance_km"] <= 3),
        ("distance 3-6 km", "distance_band", (X["distance_km"] > 3) & (X["distance_km"] <= 6)),
        ("distance > 6 km", "distance_band", X["distance_km"] > 6),
        ("items 1-2", "item_count_band", X["item_count"] <= 2),
        ("items 3-4", "item_count_band", (X["item_count"] >= 3) & (X["item_count"] <= 4)),
        ("items 5-6", "item_count_band", X["item_count"] >= 5),
    ]

    report: list[dict] = []
    for label, dimension, mask in groups:
        report.append({
            "group": label,
            "dimension": dimension,
            **_subgroup_stats(mask, y, preds),
        })
    return report


# ---------------------------------------------------------------------------
# Main training routine
# ---------------------------------------------------------------------------
def train_and_save() -> pd.DataFrame:
    """Compare baseline + candidate pipelines on validation and save the best model."""
    # 1. Data + domain feature ---------------------------------------------------------
    orders = add_domain_features(pd.read_csv(DATA_PATH))

    # 2. Leakage-aware split BEFORE any preprocessing is fitted ------------------------
    X_train, X_val, X_test, y_train, y_val, y_test = split_orders(orders)

    # 3. Fit every candidate on the SAME training rows, score on the SAME validation rows
    rows: list[dict] = []
    fitted: dict[str, tuple] = {}  # name -> (fitted pipeline, validation probabilities)

    for name, clf in CANDIDATES:
        pipe = build_pipeline(clf).fit(X_train, y_train)
        val_proba = pipe.predict_proba(X_val)[:, 1]
        at_default = classification_metrics(y_val, val_proba, DEFAULT_CUTOFF)

        rows.append({
            "Model": name,
            "Val Precision": at_default["precision"],
            "Val Recall": at_default["recall"],
            "Val F1": at_default["f1"],
            "Val ROC-AUC": at_default["roc_auc"],
            "Val PR-AUC": at_default["pr_auc"],
        })
        fitted[name] = (pipe, val_proba)

    scoreboard = pd.DataFrame(rows)

    # 4. Winner = best real model by validation PR-AUC (average precision); tie-break ROC-AUC
    real_rows = scoreboard[scoreboard["Model"] != "DummyClassifier"]
    real_rows = real_rows.sort_values(
        ["Val PR-AUC", "Val ROC-AUC", "Val F1"], ascending=False
    )
    best_name = str(real_rows.iloc[0]["Model"])
    best_pipe, best_val_proba = fitted[best_name]

    # 5. Tune ONE cutoff on validation (never on test) --------------------------------
    cutoff = select_cutoff(y_val, best_val_proba)
    val_metrics = classification_metrics(y_val, best_val_proba, cutoff)
    val_cutoffs = cutoff_table(y_val, best_val_proba)

    # 6. Lock model + cutoff, then evaluate ONCE on the sealed test rows --------------
    test_proba = best_pipe.predict_proba(X_test)[:, 1]
    test_metrics = classification_metrics(y_test, test_proba, cutoff)

    val_errors = error_analysis(orders, X_val, y_val, best_val_proba, cutoff)
    test_errors = error_analysis(orders, X_test, y_test, test_proba, cutoff)

    # Exploratory subgroup error rates on pooled validation + test (after lock; diagnostic
    # only, never used to pick the model or cutoff).
    subgroups = subgroup_report(
        X_val, y_val, best_val_proba, X_test, y_test, test_proba, cutoff
    )

    # 7. Persist the winning Pipeline + metadata --------------------------------------
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipe, ARTIFACT_PATH)
    scoreboard.to_csv(SCOREBOARD_PATH, index=False)

    metadata = {
        "model_name": best_name,
        "selection_metric": "validation PR-AUC (average precision), ROC-AUC as tie-break",
        "decision_threshold": cutoff,
        "threshold_rule": f"max validation F1 subject to recall >= {MIN_RECALL:.2f}; "
                          "tie-break: higher precision, then higher cutoff",
        "min_recall_floor": MIN_RECALL,
        "cutoff_grid": CUTOFF_GRID,
        "default_scoreboard_cutoff": DEFAULT_CUTOFF,
        "random_state": RANDOM_STATE,
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "split": {
            "strategy": "stratified 60/20/20 on is_late, random_state=42",
            "train_rows": int(len(X_train)),
            "validation_rows": int(len(X_val)),
            "sealed_test_rows": int(len(X_test)),
            "late_in_train": int(y_train.sum()),
            "late_in_validation": int(y_val.sum()),
            "late_in_test": int(y_test.sum()),
        },
        "features": {
            "safe_features": SAFE_FEATURES,
            "numeric_features": NUMERIC_FEATURES,
            "categorical_features": CATEGORICAL_FEATURES,
            "engineered": [
                "estimated_total_mins = estimated_prep_mins + 2.0 * distance_km"
            ],
            "rejected_columns": REJECTED_COLUMNS,
        },
        "scoreboard": _records(scoreboard),
        "validation_metrics_at_cutoff": val_metrics,
        "test_metrics_at_cutoff": test_metrics,
        "validation_cutoff_table": _records(val_cutoffs),
        "error_analysis": {
            "validation": _records(val_errors),
            "sealed_test": _records(test_errors),
        },
        "subgroup_report_pooled_val_test": {
            "note": "Exploratory, post-lock diagnostic on pooled validation+test "
                    "(n=120, 14 late); not used for model or cutoff selection.",
            "rows": subgroups,
        },
        "library_versions": {
            "python": platform.python_version(),
            "scikit-learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "joblib": joblib.__version__,
        },
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # ---------------------------------------------------------------------------
    # Console report
    # ---------------------------------------------------------------------------
    print("=== DeliveryIQ Validation Scoreboard (default cutoff 0.50, "
          f"n={len(y_val)}, late={int(y_val.sum())}) ===")
    print(scoreboard.to_string(index=False))
    print(
        f"\nWinner by validation PR-AUC: {best_name} "
        f"(PR-AUC={real_rows.iloc[0]['Val PR-AUC']:.3f}, "
        f"ROC-AUC={real_rows.iloc[0]['Val ROC-AUC']:.3f})"
    )

    print("\n--- Validation cutoff search (winner) ---")
    print(val_cutoffs.to_string(index=False))
    print(
        f"Chosen cutoff = {cutoff:.2f} "
        f"(F1={val_metrics['f1']:.3f}, recall={val_metrics['recall']:.3f} "
        f">= floor {MIN_RECALL:.2f})"
    )

    print(f"\n--- Validation @ cutoff {cutoff:.2f} ---")
    print(
        f"TN={val_metrics['tn']} FP={val_metrics['fp']} "
        f"FN={val_metrics['fn']} TP={val_metrics['tp']} | "
        f"Precision={val_metrics['precision']:.3f} "
        f"Recall={val_metrics['recall']:.3f} "
        f"F1={val_metrics['f1']:.3f} "
        f"ROC-AUC={val_metrics['roc_auc']:.3f}"
    )

    print(f"\n--- Sealed test @ cutoff {cutoff:.2f} (evaluated once, after locking) ---")
    print(
        f"TN={test_metrics['tn']} FP={test_metrics['fp']} "
        f"FN={test_metrics['fn']} TP={test_metrics['tp']} | "
        f"Precision={test_metrics['precision']:.3f} "
        f"Recall={test_metrics['recall']:.3f} "
        f"F1={test_metrics['f1']:.3f} "
        f"ROC-AUC={test_metrics['roc_auc']:.3f}"
    )

    if not val_errors.empty:
        print("\n--- Validation mistakes (for error analysis) ---")
        cols = ["order_id", "distance_km", "item_count", "estimated_prep_mins",
                "is_rainy", "is_peak_hour", "actual_prep_mins", "delivery_mins",
                "actual_late", "prob_late", "error_type"]
        print(val_errors[cols].to_string(index=False))
    if not test_errors.empty:
        print("\n--- Sealed-test mistakes (for error analysis) ---")
        print(test_errors[cols].to_string(index=False))

    print("\n--- Exploratory subgroup error rates (pooled validation+test, post-lock) ---")
    print(pd.DataFrame(subgroups).to_string(index=False))

    print(f"\nSaved winner ({best_name}) -> {ARTIFACT_PATH}")
    print(f"Saved metadata -> {METADATA_PATH}")
    print(f"Saved scoreboard -> {SCOREBOARD_PATH}")
    return scoreboard


if __name__ == "__main__":
    train_and_save()
