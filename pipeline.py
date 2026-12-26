"""
DeliveryIQ - File 1 of 4: pipeline.py
=====================================
Leak-free feature engineering and preprocessing for QuickBite's late-delivery warning.

How to read this file
---------------------
* SAFE_FEATURES  -> the ONLY columns the model is allowed to see. Every one of them is
                    known at checkout, before the kitchen starts cooking.
* REJECTED_COLUMNS -> columns that exist in the raw CSV but are deliberately dropped.
                    Two of them leak the future/target, one is a worthless identifier.
* add_domain_features -> adds ONE checkout-safe derived feature: estimated_total_mins.
* build_pipeline -> wraps imputation, one-hot encoding, scaling and the classifier in a
                    single scikit-learn Pipeline so every step is fitted on training data
                    only and saved/loaded as one object.

TODO 1 (completed): added `estimated_total_mins = estimated_prep_mins + 2 * distance_km`
and switched the two 0/1 flags to an explicit OneHotEncoder branch.
"""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------------------------------------------------------------------------
# Problem definition: what we predict and what we are allowed to use
# ---------------------------------------------------------------------------
TARGET_COL = "is_late"  # 1 = order arrived more than 30 minutes after checkout

# Continuous / count inputs that are known immediately after checkout.
BASE_NUMERIC_FEATURES = ["distance_km", "item_count", "estimated_prep_mins"]
# Engineered numeric feature created below (also known at checkout).
DERIVED_NUMERIC_FEATURES = ["estimated_total_mins"]
NUMERIC_FEATURES = BASE_NUMERIC_FEATURES + DERIVED_NUMERIC_FEATURES

# Binary 0/1 flags are nominal categories, not quantities: "rainy" is not "twice" the
# effect of "not rainy". OneHotEncoder makes that explicit and safely ignores unseen levels.
CATEGORICAL_FEATURES = ["is_rainy", "is_peak_hour"]

# Everything the model receives. Used by train.py, predict.py and app.py.
SAFE_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Columns rejected BEFORE any model sees the data. Documented here so the leakage
# decision lives next to the code that relies on it.
REJECTED_COLUMNS = {
    "order_id": "Row identifier (pseudo-PII): no generalisable signal, invites memorisation.",
    "actual_prep_mins": "Future leakage: only known after the kitchen finishes, not at checkout.",
    "delivery_mins": "Target leakage: is_late is defined as delivery_mins > 30.",
    "is_late": "The target itself.",
}

# QuickBite ETA assumption: roughly 2 minutes of travel/wait per km.
MINS_PER_KM = 2.0


def add_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with checkout-safe derived features.

    ``estimated_total_mins`` combines the two clocks a customer actually experiences at
    checkout: kitchen prep time plus travel time. Both ingredients come from the order
    form at checkout, so nothing from the future leaks in.
    """
    out = df.copy()
    out["estimated_total_mins"] = (
        out["estimated_prep_mins"] + MINS_PER_KM * out["distance_km"]
    ).round(2)
    return out


def build_pipeline(classifier=None) -> Pipeline:
    """Return an unfitted, leak-free Pipeline: preprocessing + classifier.

    Every fitted transformation (median imputer, category mode imputer, one-hot encoder,
    standard scaler) lives INSIDE this Pipeline. That means:

    * it is fitted on the training split only, never on validation/test data;
    * the exact same transformations are applied at prediction time;
    * one ``joblib.dump`` / ``joblib.load`` moves preprocessing and model together.
    """
    if classifier is None:
        classifier = LogisticRegression(max_iter=1000)

    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        (
            "onehot",
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
        ),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, NUMERIC_FEATURES),
            ("cat", categorical_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",  # anything not listed above can never reach the model
        verbose_feature_names_out=False,
    )

    return Pipeline([
        ("prep", preprocessor),
        ("model", classifier),
    ])
