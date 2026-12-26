"""Unit tests for the DeliveryIQ app (Track A starter, all 4 TODOs completed)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

STARTER_DIR = Path(__file__).resolve().parent.parent
if str(STARTER_DIR) not in sys.path:
    sys.path.insert(0, str(STARTER_DIR))

import pipeline
import predict
import train

VALID_ORDER = {
    "distance_km": 6.8,
    "item_count": 3,
    "estimated_prep_mins": 11,
    "is_rainy": 1,
    "is_peak_hour": 1,
}

INVALID_ORDERS = [
    pytest.param({**VALID_ORDER, "distance_km": -5.0}, id="negative-distance"),
    pytest.param({**VALID_ORDER, "distance_km": 0.0}, id="zero-distance"),
    pytest.param({**VALID_ORDER, "distance_km": 50.1}, id="distance-above-max"),
    pytest.param({**VALID_ORDER, "distance_km": float("nan")}, id="nan-distance"),
    pytest.param({**VALID_ORDER, "item_count": 0}, id="zero-items"),
    pytest.param({**VALID_ORDER, "item_count": 51}, id="items-above-max"),
    pytest.param({**VALID_ORDER, "item_count": 2.5}, id="fractional-items"),
    pytest.param({**VALID_ORDER, "estimated_prep_mins": 0.5}, id="prep-below-min"),
    pytest.param({**VALID_ORDER, "estimated_prep_mins": 121}, id="prep-above-max"),
    pytest.param({**VALID_ORDER, "estimated_prep_mins": float("inf")}, id="inf-prep"),
    pytest.param({**VALID_ORDER, "is_rainy": 2}, id="rainy-out-of-range"),
    pytest.param({**VALID_ORDER, "is_peak_hour": -1}, id="peak-out-of-range"),
    pytest.param(
        {k: v for k, v in VALID_ORDER.items() if k != "distance_km"},
        id="missing-distance",
    ),
]


class _BombModel:
    """If this is ever called, invalid input reached the model - test should fail."""

    def predict_proba(self, X):  # pragma: no cover - only runs on a bug
        raise AssertionError("predict_proba() must not be called for invalid input")


@pytest.fixture(scope="module", autouse=True)
def trained():
    """Train once per test module (also re-creates artifacts/deliveryiq_v1.joblib)."""
    scoreboard = train.train_and_save()
    return scoreboard


# ---------------------------------------------------------------------------
# 1. Training, saved artifact and fresh reload
# ---------------------------------------------------------------------------
def test_train_and_fresh_predict(trained):
    """train.py saves the winning Pipeline; predict.py reloads it and scores valid rows."""
    scoreboard = trained
    assert train.ARTIFACT_PATH.exists()
    assert train.METADATA_PATH.exists()
    assert len(scoreboard) == 4
    assert {
        "Model", "Val Precision", "Val Recall", "Val F1", "Val ROC-AUC", "Val PR-AUC"
    }.issubset(scoreboard.columns)
    assert "DummyClassifier" in set(scoreboard["Model"])

    # Reload from disk in this fresh process and confirm it is a full Pipeline.
    reloaded = joblib.load(train.ARTIFACT_PATH)
    assert isinstance(reloaded, Pipeline)
    assert "prep" in reloaded.named_steps and "model" in reloaded.named_steps

    # score_order(model=None) loads the artifact from disk itself.
    res = predict.score_order(VALID_ORDER, threshold=0.35)
    assert set(res) >= {"prob_late", "warn_late"}
    assert 0.0 <= res["prob_late"] <= 1.0
    assert res["warn_late"] == (res["prob_late"] >= 0.35)

    # No rejected column leaked into the fitted preprocessor's feature names.
    fitted_names = list(reloaded.named_steps["prep"].get_feature_names_out())
    assert "estimated_total_mins" in fitted_names
    for rejected in ["order_id", "actual_prep_mins", "delivery_mins", "is_late"]:
        assert all(rejected not in name for name in fitted_names)


def test_metadata_is_consistent_with_scoreboard_and_metrics():
    meta = json.loads(train.METADATA_PATH.read_text(encoding="utf-8"))

    assert meta["model_name"] != "DummyClassifier"
    assert meta["model_name"] in {row["Model"] for row in meta["scoreboard"]}
    assert meta["decision_threshold"] in meta["cutoff_grid"]
    assert predict.load_threshold() == meta["decision_threshold"]

    split = meta["split"]
    assert (split["train_rows"], split["validation_rows"], split["sealed_test_rows"]) == (180, 60, 60)
    assert (split["late_in_validation"], split["late_in_test"]) == (7, 7)
    assert split["train_rows"] + split["validation_rows"] + split["sealed_test_rows"] == 300

    for key in ["validation_metrics_at_cutoff", "test_metrics_at_cutoff"]:
        m = meta[key]
        assert m["tp"] + m["fp"] + m["fn"] + m["tn"] == 60
        assert m["cutoff"] == meta["decision_threshold"]
        expected_recall = m["tp"] / (m["tp"] + m["fn"])
        expected_precision = m["tp"] / (m["tp"] + m["fp"]) if (m["tp"] + m["fp"]) else 0.0
        assert m["recall"] == pytest.approx(expected_recall, abs=1e-3)
        assert m["precision"] == pytest.approx(expected_precision, abs=1e-3)

    # Validation choice respected the recall floor.
    val = meta["validation_metrics_at_cutoff"]
    assert val["recall"] >= meta["min_recall_floor"]

    # Leakage decisions are recorded.
    rejected = meta["features"]["rejected_columns"]
    for col in ["order_id", "actual_prep_mins", "delivery_mins"]:
        assert col in rejected
    for col in ["order_id", "actual_prep_mins", "delivery_mins", "is_late"]:
        assert col not in meta["features"]["safe_features"]


# ---------------------------------------------------------------------------
# 2. Input validation happens BEFORE the model is called
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad_order", INVALID_ORDERS)
def test_invalid_order_rejected_before_model(bad_order):
    """Invalid inputs raise ValidationError and never reach predict_proba()."""
    with pytest.raises(ValidationError):
        predict.score_order(bad_order, threshold=0.35, model=_BombModel())


def test_valid_order_accepts_integer_like_and_ignores_extra_columns():
    """Extra CSV columns (order_id, or even leaky ones) are ignored and never scored."""
    raw = {
        **VALID_ORDER,
        "order_id": 999,
        "actual_prep_mins": 99,   # leaky column present in a CSV upload
        "delivery_mins": 99,      # must be ignored by OrderInput
    }
    clean = predict.score_order(VALID_ORDER, threshold=0.35)
    with_extras = predict.score_order(raw, threshold=0.35)
    assert with_extras == clean


# ---------------------------------------------------------------------------
# 3. Batch scoring + rejected-row reporting
# ---------------------------------------------------------------------------
def test_dataframe_batch_scores_valid_and_rejects_invalid_rows():
    df = pd.DataFrame([
        VALID_ORDER,                                       # valid
        {**VALID_ORDER, "distance_km": -1.0},              # invalid distance
        {**VALID_ORDER, "estimated_prep_mins": None},      # missing value
        {**VALID_ORDER, "is_rainy": 7},                    # invalid flag
        {**VALID_ORDER, "order_id": 123},                  # valid + extra column
    ])
    scored = predict.score_dataframe(df, threshold=0.35)

    assert len(scored) == 5
    assert list(scored["status"].str.startswith("OK")) == [True, False, False, False, True]
    assert {"prob_late", "warn_late", "status", "threshold"}.issubset(scored.columns)

    rejected = scored[~scored["status"].eq("OK")]
    assert len(rejected) == 3
    assert rejected["prob_late"].isna().all()
    assert (rejected["warn_late"] == False).all()  # noqa: E712 - explicit bool check
    assert rejected["status"].str.startswith("REJECTED:").all()

    # Rejection reasons name the offending field and explain the rule.
    reasons = scored.loc[~scored["status"].eq("OK"), "status"].tolist()
    assert "distance_km" in reasons[0] and "greater than 0" in reasons[0]
    assert "estimated_prep_mins" in reasons[1]
    assert "is_rainy" in reasons[2] and "less than or equal to 1" in reasons[2]

    # Valid rows were still scored, and the extra column survived in the output.
    ok = scored[scored["status"].eq("OK")]
    assert ok["prob_late"].between(0, 1).all()
    assert ok["warn_late"].equals(ok["prob_late"] >= 0.35)
    assert 123 in ok["order_id"].tolist()


def test_score_csv_reports_bad_rows_without_crashing(tmp_path):
    csv_path = tmp_path / "orders_with_bad_rows.csv"
    pd.DataFrame([
        {"order_id": 1, **VALID_ORDER},
        {"order_id": 2, **VALID_ORDER, "distance_km": -3.0},
        {"order_id": 3, **VALID_ORDER, "estimated_prep_mins": 500},
    ]).to_csv(csv_path, index=False)

    scored = predict.score_csv(csv_path, threshold=0.35)
    assert len(scored) == 3
    assert scored["status"].eq("OK").sum() == 1
    assert scored["status"].str.startswith("REJECTED:").sum() == 2
    assert scored["order_id"].tolist() == [1, 2, 3]


def test_empty_dataframe_returns_empty_result_with_expected_columns():
    empty = pd.DataFrame(columns=list(predict.OrderInput.model_fields))
    scored = predict.score_dataframe(empty, threshold=0.35)
    assert scored.empty
    assert {"prob_late", "warn_late", "threshold", "status"}.issubset(scored.columns)


# ---------------------------------------------------------------------------
# 4. Feature engineering, safety and Pipeline structure
# ---------------------------------------------------------------------------
def test_estimated_total_mins_is_checkout_safe_and_correct():
    raw = pd.DataFrame([{
        "distance_km": 6.8,
        "item_count": 3,
        "estimated_prep_mins": 11,
        "is_rainy": 1,
        "is_peak_hour": 1,
    }])
    out = pipeline.add_domain_features(raw)

    assert out.loc[0, "estimated_total_mins"] == pytest.approx(11 + 2 * 6.8)
    assert "estimated_total_mins" not in raw.columns  # input is not mutated
    assert set(pipeline.SAFE_FEATURES) == {
        "distance_km", "item_count", "estimated_prep_mins", "estimated_total_mins",
        "is_rainy", "is_peak_hour",
    }
    assert set(pipeline.SAFE_FEATURES).isdisjoint(pipeline.REJECTED_COLUMNS)
    assert "estimated_total_mins" in pipeline.NUMERIC_FEATURES


def test_pipeline_contains_imputer_encoder_scaler_inside_column_transformer():
    pipe = pipeline.build_pipeline()
    assert isinstance(pipe, Pipeline)

    prep = pipe.named_steps["prep"]
    assert isinstance(prep, ColumnTransformer)

    # Inspect the unfitted transformers declared on the ColumnTransformer.
    branches = {name: trans for name, trans, _ in prep.transformers}
    num_steps = branches["num"].named_steps
    cat_steps = branches["cat"].named_steps
    assert isinstance(num_steps["impute"], SimpleImputer)
    assert isinstance(num_steps["scale"], StandardScaler)
    assert isinstance(cat_steps["impute"], SimpleImputer)
    assert isinstance(cat_steps["onehot"], OneHotEncoder)
    assert cat_steps["onehot"].handle_unknown == "ignore"


def test_pipeline_handles_unseen_category_after_fit():
    """OneHotEncoder(handle_unknown='ignore') keeps unseen flag combinations scoreable."""
    orders = pipeline.add_domain_features(pd.read_csv(train.DATA_PATH))
    train_only = orders[orders["is_rainy"] == 0].head(40)
    pipe = pipeline.build_pipeline().fit(train_only[pipeline.SAFE_FEATURES], train_only[pipeline.TARGET_COL])

    unseen = pipeline.add_domain_features(pd.DataFrame([{**VALID_ORDER, "is_rainy": 1}]))
    proba = pipe.predict_proba(unseen[pipeline.SAFE_FEATURES])[0, 1]
    assert 0.0 <= proba <= 1.0


# ---------------------------------------------------------------------------
# 5. Cutoff selection logic
# ---------------------------------------------------------------------------
def test_select_cutoff_maximises_f1_subject_to_recall_floor():
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
    proba = np.array([0.90, 0.80, 0.70, 0.60, 0.75, 0.65, 0.30, 0.20, 0.10, 0.05])
    grid = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]

    # At 0.60: 6 predicted positive, 4 TP, 2 FP -> recall 1.0, F1 0.80, passes floor.
    assert train.select_cutoff(y, proba, grid=grid, min_recall=0.70) == 0.60
    # With an unreachable floor it falls back to the best F1 overall instead of crashing.
    fallback = train.select_cutoff(y, proba, grid=grid, min_recall=1.01)
    assert fallback in grid


def test_metrics_helper_returns_confusion_counts():
    m = train.classification_metrics([0, 0, 1, 1], [0.1, 0.6, 0.4, 0.9], threshold=0.5)
    assert (m["tn"], m["fp"], m["fn"], m["tp"]) == (1, 1, 1, 1)
    assert m["precision"] == pytest.approx(0.5)
    assert m["recall"] == pytest.approx(0.5)
    assert m["f1"] == pytest.approx(0.5)
