"""
DeliveryIQ - File 3 of 4: predict.py
====================================
Run from the repository root (after train.py):
  python predict.py

What this file guarantees
-------------------------
1. The saved Pipeline is reloaded from disk with ``joblib.load`` (fresh process, no
   re-fitting, no preprocessing duplicated in this file).
2. Every order is validated with Pydantic BEFORE ``.predict_proba()`` is called, so a
   negative distance, a 0-item order, a 200-minute prep estimate or a blank/NaN cell
   never reaches the model.
3. Batch scoring rejects bad rows one by one with a readable reason; the rest of the
   batch is still scored.

TODO 3 (completed): rejected batch rows are explained per row, counted, and included in
the returned table (and therefore in the Streamlit batch tab and ops monitoring).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from pipeline import SAFE_FEATURES, add_domain_features

ROOT = Path(__file__).resolve().parent
ARTIFACT_PATH = ROOT / "artifacts" / "deliveryiq_v1.joblib"
METADATA_PATH = ROOT / "artifacts" / "deliveryiq_metadata.json"
NEW_ORDERS_PATH = ROOT / "data" / "new_orders.csv"

# Fallback if the metadata file is missing; train.py writes the validation-tuned cutoff.
DEFAULT_THRESHOLD = 0.35

# Output columns added by score_dataframe / score_csv
RESULT_COLUMNS = ["prob_late", "warn_late", "threshold", "status"]


class OrderInput(BaseModel):
    """Schema enforced before any order reaches the ML pipeline.

    Bounds mirror the domain of ``data/delivery_orders.csv`` (with headroom) so that
    out-of-range inputs are rejected instead of producing confident nonsense.
    Extra CSV columns (e.g. ``order_id``) are ignored by the model but preserved in the
    output table; they are never passed to ``predict_proba``.
    """

    model_config = ConfigDict(extra="ignore")

    distance_km: float = Field(
        ..., gt=0, le=50, allow_inf_nan=False,
        description="Delivery distance in km (must be > 0 and <= 50).",
    )
    item_count: int = Field(
        ..., ge=1, le=50,
        description="Number of items in the order (1-50).",
    )
    estimated_prep_mins: float = Field(
        ..., ge=1, le=120, allow_inf_nan=False,
        description="Estimated kitchen prep time at checkout, in minutes (1-120).",
    )
    is_rainy: int = Field(
        ..., ge=0, le=1,
        description="Rain flag at checkout: 0 = no, 1 = yes.",
    )
    is_peak_hour: int = Field(
        ..., ge=0, le=1,
        description="Peak-hour flag at checkout: 0 = no, 1 = yes.",
    )


# ---------------------------------------------------------------------------
# Artifact + metadata helpers
# ---------------------------------------------------------------------------
def load_metadata(path: Path = METADATA_PATH) -> dict[str, Any]:
    """Return training metadata written by train.py, or {} if it is unavailable."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return {}


def load_threshold(default: float = DEFAULT_THRESHOLD) -> float:
    """Validation-tuned cutoff saved by train.py (falls back to 0.35)."""
    try:
        return float(load_metadata().get("decision_threshold", default))
    except (TypeError, ValueError):
        return default


def _resolve_threshold(threshold: float | None) -> float:
    return load_threshold() if threshold is None else float(threshold)


def format_validation_error(err: ValidationError) -> str:
    """Turn a Pydantic ValidationError into a short, human-readable reason."""
    parts: list[str] = []
    for error in err.errors():
        loc = ".".join(str(p) for p in error.get("loc", ())) or "row"
        parts.append(f"{loc}: {error.get('msg', 'invalid value')}")
    return "; ".join(parts)


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def score_order(
    raw_order: dict,
    threshold: float | None = None,
    model=None,
) -> dict:
    """Validate ONE checkout order with Pydantic and return late probability + warning flag.

    Raises ``pydantic.ValidationError`` for invalid inputs *before* any model call.
    ``threshold=None`` uses the validation-tuned cutoff saved by train.py.
    """
    valid = OrderInput(**raw_order)  # <-- validation happens FIRST
    cutoff = _resolve_threshold(threshold)
    pipe = model if model is not None else joblib.load(ARTIFACT_PATH)

    row_df = add_domain_features(pd.DataFrame([valid.model_dump()]))
    prob_late = float(pipe.predict_proba(row_df[SAFE_FEATURES])[0, 1])

    return {
        "prob_late": round(prob_late, 4),
        "warn_late": bool(prob_late >= cutoff),
        "threshold": cutoff,
    }


def score_dataframe(
    df: pd.DataFrame,
    threshold: float | None = None,
    model=None,
) -> pd.DataFrame:
    """Batch-score a DataFrame row by row, rejecting invalid rows cleanly.

    Returns the original columns plus ``prob_late``, ``warn_late``, ``threshold`` and
    ``status`` (``"OK"`` or ``"REJECTED: <reason>"``). Invalid rows get
    ``prob_late = None`` and ``warn_late = False`` - they are never silently dropped.
    """
    cutoff = _resolve_threshold(threshold)
    pipe = model if model is not None else joblib.load(ARTIFACT_PATH)

    if df.empty:
        return pd.DataFrame(columns=list(df.columns) + RESULT_COLUMNS)

    results: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        raw = row.to_dict()
        try:
            scored = score_order(raw, threshold=cutoff, model=pipe)
            results.append({**raw, **scored, "status": "OK"})
        except ValidationError as err:
            # Rejected row: keep its raw values for ops follow-up, explain why, skip the model.
            results.append({
                **raw,
                "prob_late": None,
                "warn_late": False,
                "threshold": cutoff,
                "status": f"REJECTED: {format_validation_error(err)}",
            })
    return pd.DataFrame(results)


def score_csv(csv_path: Path | str, threshold: float | None = None) -> pd.DataFrame:
    """Read a CSV of orders and batch-score it with :func:`score_dataframe`."""
    df = pd.read_csv(csv_path)
    return score_dataframe(df, threshold=threshold)


def main() -> None:
    if not ARTIFACT_PATH.exists():
        raise FileNotFoundError(
            "Model artifact not found. Run `python train.py` first."
        )
    cutoff = load_threshold()
    scored_df = score_csv(NEW_ORDERS_PATH, threshold=cutoff)

    print(f"=== Batch Inference Results (data/new_orders.csv, cutoff={cutoff:.2f}) ===")
    print(scored_df.to_string(index=False))

    ok = scored_df["status"].eq("OK")
    warnings = int((scored_df["warn_late"] & ok).sum())
    rejected = int((~ok).sum())
    print(
        f"\nScored OK: {int(ok.sum())}/{len(scored_df)} | "
        f"Late warnings: {warnings} | Rejected: {rejected}"
    )


if __name__ == "__main__":
    main()
