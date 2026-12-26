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

The visual layer (palettes, CSS, HTML fragments) lives in ``ui_theme.py`` and
``ui_components.py``. All ML logic stays in ``pipeline.py`` / ``predict.py`` / ``train.py``.
"""

from __future__ import annotations

import html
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
import ui_components as ui
from ui_theme import DEFAULT_THEME, THEMES, inject_slider_css, inject_theme_css

ROOT = Path(__file__).resolve().parent
MODEL_CARD_PATH = ROOT / "MODEL_CARD.md"

st.set_page_config(
    page_title="DeliveryIQ · Late-Delivery Risk Console",
    page_icon="🛵",
    layout="wide",
    initial_sidebar_state="expanded",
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
# Sidebar: brand, theme switcher, cutoff slider + at-a-glance model summary
# ---------------------------------------------------------------------------
with st.sidebar:
    st.html(ui.brand_html())

    st.html(ui.side_label_html("palette", "Dashboard theme"))
    theme_choice = st.segmented_control(
        "Dashboard theme",
        options=list(THEMES.keys()),
        default=DEFAULT_THEME,
        key="dq_theme",
        label_visibility="collapsed",
        required=True,
        width="stretch",
        help=(
            "Switch the dashboard palette. This is presentation only — the saved model, "
            "feature logic and cutoff behaviour are unchanged."
        ),
    )

    st.html(ui.side_label_html("tune", "Decision setting", spaced=True))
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

    st.html(ui.glance_html(metadata, default_cutoff))
    st.caption(
        "Educational demo on synthetic data. Warnings are advisory — read the Model Card "
        "before using anything like this in operations."
    )


# ---------------------------------------------------------------------------
# Theme injection (must happen after the sidebar theme control is read)
# ---------------------------------------------------------------------------
theme_name = theme_choice if theme_choice in THEMES else DEFAULT_THEME
inject_theme_css(theme_name)
inject_slider_css(threshold, minimum=0.10, maximum=0.90)

st.html(ui.hero_html(metadata, default_cutoff))

tab_single, tab_batch, tab_card = st.tabs(["Single order", "Batch CSV", "Model Card & Metrics"])


# ---------------------------------------------------------------------------
# Tab 1: live single-row prediction
# ---------------------------------------------------------------------------
with tab_single:
    st.html(
        ui.section_head_html(
            "bolt",
            "Score one checkout order",
            "Only information available <strong>at checkout</strong> is requested. The form "
            "bounds mirror the Pydantic schema in <code>predict.py</code>; invalid values are "
            "rejected before the model.",
        )
    )

    form_col, result_col = st.columns([1.08, 1], gap="large")

    with form_col:
        with st.container(border=True, key="dq-card-inputs"):
            st.html(
                ui.card_head_html(
                    "edit_note",
                    "Order details",
                    "Five checkout-time inputs. The sixth feature, "
                    "<code>estimated_total_mins</code>, is derived inside the saved Pipeline.",
                )
            )

            row1 = st.columns(3)
            with row1[0]:
                distance_km = st.number_input(
                    "Distance (km)",
                    min_value=0.5,
                    max_value=30.0,
                    value=6.5,
                    step=0.5,
                    help="Allowed by the schema: greater than 0 and at most 50 km.",
                )
            with row1[1]:
                item_count = st.number_input(
                    "Items",
                    min_value=1,
                    max_value=20,
                    value=3,
                    step=1,
                    help="Allowed by the schema: 1 to 50 items.",
                )
            with row1[2]:
                estimated_prep_mins = st.number_input(
                    "Est. prep (min)",
                    min_value=2.0,
                    max_value=60.0,
                    value=11.0,
                    step=1.0,
                    help="Allowed by the schema: 1 to 120 minutes.",
                )

            row2 = st.columns(2)
            with row2[0]:
                is_rainy = st.selectbox(
                    "Rainy?",
                    options=[0, 1],
                    index=1,
                    format_func=lambda v: "Yes (1)" if v == 1 else "No (0)",
                )
            with row2[1]:
                is_peak_hour = st.selectbox(
                    "Peak hour?",
                    options=[0, 1],
                    index=1,
                    format_func=lambda v: "Yes (1)" if v == 1 else "No (0)",
                )

            numbers_ready = distance_km is not None and estimated_prep_mins is not None
            estimated_total_mins = (
                float(estimated_prep_mins) + MINS_PER_KM * float(distance_km)
                if numbers_ready
                else None
            )
            st.html(ui.formula_html(distance_km, estimated_prep_mins, estimated_total_mins))

    inputs_ready = None not in (
        distance_km,
        item_count,
        estimated_prep_mins,
        is_rainy,
        is_peak_hour,
    )
    order = None
    result = None
    validation_error: str | None = None
    if inputs_ready:
        order = {
            "distance_km": float(distance_km),
            "item_count": int(item_count),
            "estimated_prep_mins": float(estimated_prep_mins),
            "is_rainy": int(is_rainy),
            "is_peak_hour": int(is_peak_hour),
        }
        try:
            result = score_order(order, threshold=threshold, model=model)
        except ValidationError as err:  # defensive: widgets already enforce the bounds
            validation_error = format_validation_error(err)

    with result_col:
        with st.container(border=True, key="dq-card-result"):
            st.html(
                ui.card_head_html(
                    "monitor_heart",
                    "Live risk read-out",
                    "Scored by the saved joblib Pipeline at the cutoff set in the sidebar.",
                )
            )

            if not inputs_ready:
                st.info("Enter all order details to see the live late-delivery risk read-out.")
            elif validation_error is not None:
                st.error(f"Input rejected before scoring — {validation_error}")
            else:
                st.html(
                    ui.result_summary_html(
                        float(result["prob_late"]),
                        bool(result["warn_late"]),
                        threshold,
                    )
                )

    if result is not None:
        with st.container(key="dq-result-metrics"):
            m1, m2, m3 = st.columns(3)
            m1.metric(
                "Predicted probability of late delivery",
                f"{result['prob_late']:.1%}",
                help="LogisticRegression probability from the saved Pipeline.",
                icon=":material/percent:",
            )
            m2.metric(
                f"Decision at cutoff {threshold:.0%}",
                "WARN: High Late Risk" if result["warn_late"] else "No Warning",
                icon=(
                    ":material/notification_important:"
                    if result["warn_late"]
                    else ":material/verified_user:"
                ),
            )
            m3.metric(
                "Estimated total time",
                f"{estimated_total_mins:.0f} min",
                icon=":material/schedule:",
            )

        if result["warn_late"]:
            st.warning(
                "**High late risk.** At this cutoff the order is flagged: consider a "
                "proactive customer message, a goodwill voucher, or kitchen priority."
            )
        else:
            st.success(
                "**Below the warning cutoff.** No proactive late-delivery action is triggered."
            )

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
    st.html(
        ui.section_head_html(
            "upload_file",
            "Batch score a CSV of orders",
            "Required columns: <code>distance_km</code>, <code>item_count</code>, "
            "<code>estimated_prep_mins</code>, <code>is_rainy</code>, <code>is_peak_hour</code>. "
            "Extra columns such as <code>order_id</code> are kept in the output but never used "
            "by the model. <strong>Invalid rows are rejected one by one with a reason</strong> "
            "and are never passed to <code>.predict_proba()</code>.",
        )
    )

    with st.container(border=True, key="dq-card-upload"):
        up_left, up_right = st.columns([1.1, 0.9], gap="large", vertical_alignment="center")
        with up_left:
            st.html(ui.template_info_html())
            if NEW_ORDERS_PATH.exists():
                st.download_button(
                    "Download example CSV template",
                    data=NEW_ORDERS_PATH.read_bytes(),
                    file_name="deliveryiq_orders_template.csv",
                    mime="text/csv",
                    key="download_template",
                    icon=":material/download:",
                )
        with up_right:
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

            with st.container(key="dq-batch-metrics"):
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Rows in file", len(scored), icon=":material/table_rows:")
                c2.metric("Scored OK", int(ok_mask.sum()), icon=":material/task_alt:")
                c3.metric(
                    "Flagged for warning",
                    int(warned_mask.sum()),
                    icon=":material/notification_important:",
                )
                c4.metric("Rejected (not scored)", int(rejected_mask.sum()), icon=":material/block:")
            st.caption(f"Scored {source_label} at cutoff {threshold:.2f}.")

            if int(rejected_mask.sum()) > 0:
                st.warning(
                    f"{int(rejected_mask.sum())} row(s) failed validation and were **not** "
                    "scored. Their `prob_late` is blank and `warn_late` is False; see the "
                    "`status` column for the reason."
                )

            st.html(
                ui.scored_table_section(
                    "view_list",
                    "All rows (valid + rejected)",
                    scored,
                    count=len(scored),
                    note=f"cutoff {threshold:.2f}",
                )
            )

            if int(warned_mask.sum()) > 0:
                flagged_cols = [
                    c for c in scored.columns
                    if c not in {"threshold", "status", "warn_late"}
                ]
                st.html(
                    ui.scored_table_section(
                        "campaign",
                        "Rows flagged for a late-delivery warning",
                        scored.loc[warned_mask, flagged_cols].reset_index(drop=True),
                        count=int(warned_mask.sum()),
                        assume_warned=True,
                    )
                )

            if int(rejected_mask.sum()) > 0:
                st.html(
                    ui.scored_table_section(
                        "block",
                        "Rejected rows and reasons",
                        scored.loc[rejected_mask, [*batch_df.columns, "status"]].reset_index(drop=True),
                        count=int(rejected_mask.sum()),
                        wrap_reasons=True,
                    )
                )

            st.download_button(
                "Download scored results as CSV",
                data=scored.to_csv(index=False).encode("utf-8-sig"),
                file_name="deliveryiq_scored.csv",
                mime="text/csv",
                key="download_scored",
                icon=":material/download:",
            )


# ---------------------------------------------------------------------------
# Tab 3: validation scoreboard, locked test metrics + full Model Card
# ---------------------------------------------------------------------------
with tab_card:
    if metadata:
        cutoff = metadata["decision_threshold"]
        vm = metadata["validation_metrics_at_cutoff"]
        tm = metadata["test_metrics_at_cutoff"]

        st.html(
            ui.section_head_html(
                "workspace_premium",
                "How the winner was chosen",
                f"<strong>{html.escape(str(metadata['model_name']))}</strong> was picked by "
                f"<strong>{html.escape(str(metadata['selection_metric']))}</strong> on the "
                "validation split (60 rows, 7 late). The decision cutoff was then tuned on "
                f"validation: {html.escape(str(metadata['threshold_rule']))} → "
                f"<strong>{cutoff:.2f}</strong>. The sealed test split (60 rows, 7 late) was "
                "scored <strong>once</strong> at that locked cutoff.",
            )
        )

        st.html(
            ui.subhead_html(
                "leaderboard",
                "Validation scoreboard at the default 0.50 cutoff",
                note=f"{len(metadata['scoreboard'])} candidate models",
            )
        )
        st.html(ui.scoreboard_html(metadata["scoreboard"], metadata["model_name"]))

        st.html(ui.subhead_html("target", f"Metrics at the locked cutoff {cutoff:.2f}", note="60 + 60 orders"))

        st.html(
            f'<div class="dq-row-label">{ui.ico("science")}Validation split '
            "<em>· 60 rows · 7 late</em></div>"
        )
        with st.container(key="dq-val-metrics"):
            m1, m2, m3, m4 = st.columns(4)
            m1.metric(
                "Validation F1",
                f"{vm['f1']:.3f}",
                help="Precision / Recall / F1 on the 60 validation rows.",
                icon=":material/balance:",
            )
            m2.metric("Validation Recall", f"{vm['recall']:.3f}", icon=":material/manage_search:")
            m3.metric("Validation Precision", f"{vm['precision']:.3f}", icon=":material/track_changes:")
            m4.metric("Validation ROC-AUC", f"{vm['roc_auc']:.3f}", icon=":material/show_chart:")

        st.html(
            f'<div class="dq-row-label">{ui.ico("lock")}Sealed test split '
            f"<em>· scored once at cutoff {cutoff:.2f}</em></div>"
        )
        with st.container(key="dq-test-metrics"):
            t1, t2, t3, t4 = st.columns(4)
            t1.metric("Sealed test F1", f"{tm['f1']:.3f}", icon=":material/balance:")
            t2.metric("Sealed test Recall", f"{tm['recall']:.3f}", icon=":material/manage_search:")
            t3.metric("Sealed test Precision", f"{tm['precision']:.3f}", icon=":material/track_changes:")
            t4.metric("Sealed test ROC-AUC", f"{tm['roc_auc']:.3f}", icon=":material/show_chart:")

        st.html(
            ui.subhead_html(
                "grid_on",
                "Confusion matrices at the locked cutoff",
                note="TN / FP / FN / TP",
            )
        )
        st.html(ui.confusion_html(vm, tm, cutoff))
        st.divider()

    if MODEL_CARD_PATH.exists():
        st.html(
            ui.section_head_html(
                "menu_book",
                "Full Model Card",
                "Rendered straight from <code>MODEL_CARD.md</code> — intended use, metrics, "
                "limitations and ethical notes.",
            )
        )
        with st.container(key="dq-doc"):
            st.markdown(MODEL_CARD_PATH.read_text(encoding="utf-8"))
    else:
        st.warning("MODEL_CARD.md was not found next to app.py.")


st.html(ui.footer_html())
