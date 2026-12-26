"""
DeliveryIQ - File 4 of 4: app.py
================================
Run from the repository root (after train.py):
  streamlit run app.py

Three tabs
----------
1. Single order   -> live prediction with the saved Pipeline + Pydantic-validated inputs.
2. Batch CSV      -> upload a CSV, score valid rows, reject invalid rows with a reason,
                     and download the scored table (TRY THE BUNDLED SAMPLE FIRST).
3. Model Card     -> validation scoreboard + metrics + the full MODEL_CARD.md.

TODO 4 (completed): CSV upload tab with per-row rejection reporting + downloadable results,
and a Model Card / metrics tab. The single-order tab also shows the derived feature.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from pydantic import ValidationError

from pipeline import MINS_PER_KM, SAFE_FEATURES
from predict import (
    ARTIFACT_PATH,
    NEW_ORDERS_PATH,
    format_validation_error,
    load_metadata,
    load_threshold,
    score_dataframe,
    score_order,
)

ROOT = Path(__file__).resolve().parent
MODEL_CARD_PATH = ROOT / "MODEL_CARD.md"

st.set_page_config(page_title="DeliveryIQ", page_icon="🛵", layout="wide")
st.title("DeliveryIQ: QuickBite Late-Delivery Warning App")
st.caption(
    "Loads the saved `deliveryiq_v1.joblib` Pipeline, validates every order against the "
    "Pydantic schema **before** scoring, and explains rejected rows in batch uploads."
)

if not ARTIFACT_PATH.exists():
    st.error("Model artifact not found. Run `python train.py` first.")
    st.stop()


# ---------------------------------------------------------------------------
# Cached loaders (one model load per Streamlit session)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_model():
    """Load the saved joblib Pipeline once per session."""
    return joblib.load(ARTIFACT_PATH)


@st.cache_data(show_spinner=False)
def get_metadata() -> dict:
    """Training metadata written by train.py ({} if unavailable)."""
    return load_metadata()


model = load_model()
metadata = get_metadata()
default_cutoff = float(metadata.get("decision_threshold", load_threshold()))


# ---------------------------------------------------------------------------
# Sidebar: cutoff slider + at-a-glance model summary
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Decision setting")
    threshold = st.slider(
        "Warning probability cutoff",
        min_value=0.10,
        max_value=0.90,
        value=default_cutoff,
        step=0.05,
        format="%.2f",
        help=(
            "An order is flagged when its predicted probability of being late is at or "
            "above this cutoff. The default is the cutoff tuned on the validation split."
        ),
    )
    if abs(threshold - default_cutoff) < 1e-9:
        st.caption(
            f"Using the validation-tuned cutoff **{default_cutoff:.2f}** "
            "(max F1 with recall ≥ 0.70)."
        )
    else:
        st.caption(
            f"Model was tuned at **{default_cutoff:.2f}**; you are now exploring "
            f"**{threshold:.2f}**. Watch the false-alarm vs missed-order trade-off."
        )

    st.divider()
    st.subheader("Model at a glance")
    st.markdown(
        f"- **Model:** {metadata.get('model_name', 'not trained yet')}\n"
        f"- **Tuned cutoff:** {default_cutoff:.2f}\n"
        f"- **Inputs:** {len(SAFE_FEATURES)} checkout-safe features\n"
        "- **Target:** `is_late` (delivery took more than 30 minutes)"
    )
    if metadata:
        vm = metadata["validation_metrics_at_cutoff"]
        st.markdown(
            f"- **Validation @ {vm['cutoff']:.2f}:** "
            f"precision {vm['precision']:.2f} · recall {vm['recall']:.2f} · "
            f"F1 {vm['f1']:.2f}"
        )
    st.caption(
        "Educational demo on synthetic data. Warnings are advisory — read the Model Card "
        "before using anything like this in operations."
    )


tab_single, tab_batch, tab_card = st.tabs(["Single order", "Batch CSV", "Model Card & Metrics"])


# ---------------------------------------------------------------------------
# Tab 1: live single-row prediction
# ---------------------------------------------------------------------------
with tab_single:
    st.subheader("Score one checkout order")
    st.write(
        "Only information available **at checkout** is requested. The form bounds mirror "
        "the Pydantic schema in `predict.py`; invalid values are rejected before the model."
    )

    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        distance_km = st.number_input(
            "Distance (km)", min_value=0.5, max_value=30.0, value=6.5, step=0.5,
            help="Allowed by the schema: greater than 0 and at most 50 km.",
        )
    with col2:
        item_count = st.number_input(
            "Items", min_value=1, max_value=20, value=3, step=1,
            help="Allowed by the schema: 1 to 50 items.",
        )
    with col3:
        estimated_prep_mins = st.number_input(
            "Est. prep (min)", min_value=2.0, max_value=60.0, value=11.0, step=1.0,
            help="Allowed by the schema: 1 to 120 minutes.",
        )
    with col4:
        is_rainy = st.selectbox(
            "Rainy?", options=[0, 1], index=1,
            format_func=lambda v: "Yes (1)" if v == 1 else "No (0)",
        )
    with col5:
        is_peak_hour = st.selectbox(
            "Peak hour?", options=[0, 1], index=1,
            format_func=lambda v: "Yes (1)" if v == 1 else "No (0)",
        )

    order = {
        "distance_km": float(distance_km),
        "item_count": int(item_count),
        "estimated_prep_mins": float(estimated_prep_mins),
        "is_rainy": int(is_rainy),
        "is_peak_hour": int(is_peak_hour),
    }
    estimated_total_mins = estimated_prep_mins + MINS_PER_KM * distance_km
    st.caption(
        f"Derived at checkout: `estimated_total_mins = {estimated_prep_mins:.0f} + "
        f"{MINS_PER_KM:.0f} × {distance_km:.1f} = {estimated_total_mins:.1f}` minutes."
    )

    try:
        result = score_order(order, threshold=threshold, model=model)
    except ValidationError as err:  # defensive: widgets already enforce the bounds
        st.error(f"Input rejected before scoring — {format_validation_error(err)}")
    else:
        m1, m2, m3 = st.columns(3)
        m1.metric(
            "Predicted probability of late delivery",
            f"{result['prob_late']:.1%}",
            help="LogisticRegression probability from the saved Pipeline.",
        )
        m2.metric(
            f"Decision at cutoff {threshold:.0%}",
            "WARN: High Late Risk" if result["warn_late"] else "No Warning",
        )
        m3.metric("Estimated total time", f"{estimated_total_mins:.0f} min")

        if result["warn_late"]:
            st.warning(
                "**High late risk.** At this cutoff the order is flagged: consider a "
                "proactive customer message, a goodwill voucher, or kitchen priority."
            )
        else:
            st.success("**Below the warning cutoff.** No proactive late-delivery action is triggered.")

        if abs(threshold - default_cutoff) > 1e-9:
            at_tuned = score_order(order, threshold=default_cutoff, model=model)
            st.info(
                f"At the validation-tuned cutoff ({default_cutoff:.2f}) this order would be: "
                f"**{'WARN' if at_tuned['warn_late'] else 'no warning'}** "
                f"(probability {at_tuned['prob_late']:.1%})."
            )


# ---------------------------------------------------------------------------
# Tab 2: batch CSV upload
# ---------------------------------------------------------------------------
with tab_batch:
    st.subheader("Batch score a CSV of orders")
    st.markdown(
        "Required columns: `distance_km`, `item_count`, `estimated_prep_mins`, `is_rainy`, "
        "`is_peak_hour`. Extra columns such as `order_id` are kept in the output but never "
        "used by the model. **Invalid rows are rejected one by one with a reason** and are "
        "never passed to `.predict_proba()`."
    )

    dl_col, _ = st.columns([1, 3])
    with dl_col:
        if NEW_ORDERS_PATH.exists():
            st.download_button(
                "Download example CSV template",
                data=NEW_ORDERS_PATH.read_bytes(),
                file_name="deliveryiq_orders_template.csv",
                mime="text/csv",
                key="download_template",
            )

    uploaded = st.file_uploader("Upload orders CSV", type=["csv"], key="orders_upload")

    batch_df: pd.DataFrame | None = None
    if uploaded is not None:
        try:
            batch_df = pd.read_csv(uploaded)
            source_label = f"uploaded file `{uploaded.name}`"
        except Exception as exc:  # malformed CSV, wrong encoding, empty file...
            st.error(f"Could not read the uploaded CSV: {exc}")
    elif NEW_ORDERS_PATH.exists():
        batch_df = pd.read_csv(NEW_ORDERS_PATH)
        source_label = "bundled sample `data/new_orders.csv`"

    if uploaded is None and batch_df is not None:
        st.info(
            "No file uploaded yet — scoring the bundled sample `data/new_orders.csv` so you "
            "can see the output format. Upload a CSV above to score your own orders."
        )

    if batch_df is not None:
        if batch_df.empty:
            st.warning("The CSV has no data rows, so there is nothing to score.")
        else:
            scored = score_dataframe(batch_df, threshold=threshold, model=model)
            ok_mask = scored["status"].eq("OK")
            warned_mask = scored["warn_late"] & ok_mask
            rejected_mask = ~ok_mask

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Rows in file", len(scored))
            c2.metric("Scored OK", int(ok_mask.sum()))
            c3.metric("Flagged for warning", int(warned_mask.sum()))
            c4.metric("Rejected (not scored)", int(rejected_mask.sum()))
            st.caption(f"Scored {source_label} at cutoff {threshold:.2f}.")

            if int(rejected_mask.sum()) > 0:
                st.warning(
                    f"{int(rejected_mask.sum())} row(s) failed validation and were **not** "
                    "scored. Their `prob_late` is blank and `warn_late` is False; see the "
                    "`status` column for the reason."
                )

            st.markdown("**All rows (valid + rejected)**")
            st.dataframe(scored, hide_index=True)

            if int(warned_mask.sum()) > 0:
                st.markdown("**Rows flagged for a late-delivery warning**")
                flagged_cols = [
                    c for c in scored.columns
                    if c not in {"threshold", "status", "warn_late"}
                ]
                st.dataframe(scored.loc[warned_mask, flagged_cols], hide_index=True)

            if int(rejected_mask.sum()) > 0:
                st.markdown("**Rejected rows and reasons**")
                st.dataframe(
                    scored.loc[rejected_mask, [*batch_df.columns, "status"]],
                    hide_index=True,
                )

            st.download_button(
                "Download scored results as CSV",
                data=scored.to_csv(index=False).encode("utf-8-sig"),
                file_name="deliveryiq_scored.csv",
                mime="text/csv",
                key="download_scored",
            )


# ---------------------------------------------------------------------------
# Tab 3: validation scoreboard, locked test metrics + full Model Card
# ---------------------------------------------------------------------------
with tab_card:
    if metadata:
        cutoff = metadata["decision_threshold"]
        vm = metadata["validation_metrics_at_cutoff"]
        tm = metadata["test_metrics_at_cutoff"]

        st.subheader("How the winner was chosen")
        st.markdown(
            f"**{metadata['model_name']}** was picked by **{metadata['selection_metric']}** "
            f"on the validation split (60 rows, 7 late). The decision cutoff was then tuned "
            f"on validation: {metadata['threshold_rule']} → **{cutoff:.2f}**. "
            "The sealed test split (60 rows, 7 late) was scored **once** at that locked "
            "cutoff."
        )

        st.markdown("**Validation scoreboard at the default 0.50 cutoff**")
        st.dataframe(pd.DataFrame(metadata["scoreboard"]), hide_index=True)

        st.markdown(f"**Metrics at the locked cutoff {cutoff:.2f}**")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Validation F1", f"{vm['f1']:.3f}", help="Precision / Recall / F1 on the 60 validation rows.")
        m2.metric("Validation Recall", f"{vm['recall']:.3f}")
        m3.metric("Validation Precision", f"{vm['precision']:.3f}")
        m4.metric("Validation ROC-AUC", f"{vm['roc_auc']:.3f}")

        t1, t2, t3, t4 = st.columns(4)
        t1.metric("Sealed test F1", f"{tm['f1']:.3f}")
        t2.metric("Sealed test Recall", f"{tm['recall']:.3f}")
        t3.metric("Sealed test Precision", f"{tm['precision']:.3f}")
        t4.metric("Sealed test ROC-AUC", f"{tm['roc_auc']:.3f}")

        cm_rows = [
            {"Split": "Validation", "TN": vm["tn"], "FP": vm["fp"], "FN": vm["fn"], "TP": vm["tp"]},
            {"Split": "Sealed test", "TN": tm["tn"], "FP": tm["fp"], "FN": tm["fn"], "TP": tm["tp"]},
        ]
        st.markdown("**Confusion matrices at the locked cutoff**")
        st.dataframe(pd.DataFrame(cm_rows), hide_index=True)
        st.divider()

    if MODEL_CARD_PATH.exists():
        st.markdown(MODEL_CARD_PATH.read_text(encoding="utf-8"))
    else:
        st.warning("MODEL_CARD.md was not found next to app.py.")
