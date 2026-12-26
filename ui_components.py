"""Reusable HTML fragments for the DeliveryIQ dashboard UI (no ML logic here)."""

from __future__ import annotations

import html
import math
import numbers
from typing import Any

import pandas as pd

from pipeline import MINS_PER_KM

# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def ico(name: str) -> str:
    """Material Symbols Rounded icon (ligature) for custom HTML."""
    return f'<span class="dq-ico" aria-hidden="true">{name}</span>'


def _esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _fmt(value: Any, digits: int = 3) -> str:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return "—"
    if math.isnan(num) or math.isinf(num):
        return "—"
    return f"{num:.{digits}f}"


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
def brand_html() -> str:
    return (
        '<div class="dq-brand">'
        f'<div class="dq-brand-mark">{ico("delivery_dining")}</div>'
        '<div><div class="dq-brand-name">Delivery<span class="dq-grad-text">IQ</span></div>'
        '<div class="dq-brand-tag">Dispatch risk console</div></div>'
        "</div>"
    )


def side_label_html(icon: str, text: str, *, spaced: bool = False) -> str:
    cls = "dq-side-label dq-side-label--spaced" if spaced else "dq-side-label"
    return f'<div class="{cls}">{ico(icon)}<span>{_esc(text)}</span></div>'


def glance_html(metadata: dict, default_cutoff: float) -> str:
    model_name = _esc(metadata.get("model_name", "Not trained yet"))
    rows = [
        ("Model", f'<span class="dq-mono">{model_name}</span>'),
        ("Tuned cutoff", f'<span class="dq-mono">{default_cutoff:.2f}</span>'),
        ("Inputs", "6 checkout-safe features"),
        ("Target", '<span class="dq-mono">is_late</span> · delivery &gt; 30 min'),
    ]
    rows_html = "".join(
        f'<div class="dq-glance-row"><span>{label}</span><b>{value}</b></div>'
        for label, value in rows
    )
    foot = ""
    vm = metadata.get("validation_metrics_at_cutoff") if metadata else None
    if vm:
        foot = (
            f'<div class="dq-glance-foot">{ico("check_circle")}'
            f'<div><span>Validation @ {default_cutoff:.2f}</span>'
            f"<b>Precision {_fmt(vm.get('precision'), 2)} · Recall {_fmt(vm.get('recall'), 2)}</b>"
            f"<b>F1 {_fmt(vm.get('f1'), 2)} · ROC-AUC {_fmt(vm.get('roc_auc'), 2)}</b></div></div>"
        )
    return (
        '<div class="dq-glance">'
        f'<div class="dq-glance-head">{ico("hub")} Model at a glance</div>'
        f"{rows_html}{foot}</div>"
    )


# ---------------------------------------------------------------------------
# Hero header
# ---------------------------------------------------------------------------
def hero_html(metadata: dict, default_cutoff: float) -> str:
    model_name = _esc(metadata.get("model_name", "Not trained yet"))
    vm = metadata.get("validation_metrics_at_cutoff", {}) if metadata else {}
    chips = [
        (ico("check_circle"), "Leakage-safe pipeline"),
        (ico("check_circle"), "Pydantic guardrails"),
        (ico("check_circle"), "6 checkout features"),
    ]
    chips_html = "".join(f'<span class="dq-chip">{icon}{label}</span>' for icon, label in chips)
    return (
        '<section class="dq-hero">'
        '<div class="dq-hero-copy">'
        '<span class="dq-eyebrow"><span class="dq-eyebrow-dot"></span>MLOps AI Bootcamp · Week 3 · Track A</span>'
        '<h1 class="dq-hero-title">Delivery<span class="dq-grad-text">IQ</span></h1>'
        '<p class="dq-hero-kicker">Late-delivery early-warning dashboard</p>'
        '<p class="dq-hero-text">Score a QuickBite order at checkout, catch high late-risk deliveries '
        "before they fail, and see exactly why every input is validated — or rejected.</p>"
        f'<div class="dq-chip-row">{chips_html}</div>'
        "</div>"
        '<aside class="dq-hero-panel">'
        f'<div class="dq-panel-top"><span class="dq-live"><span class="dq-live-dot"></span>Model live</span>'
        '<span class="dq-panel-ver">v1</span></div>'
        f'<div class="dq-panel-model">{model_name}</div>'
        '<div class="dq-panel-sub">saved Pipeline · joblib format</div>'
        '<div class="dq-panel-stats">'
        f'<div><span>Validation F1</span><strong>{_fmt(vm.get("f1"), 2)}</strong></div>'
        f'<div><span>ROC AUC</span><strong>{_fmt(vm.get("roc_auc"), 2)}</strong></div>'
        f'<div><span>Cutoff</span><strong>{default_cutoff:.2f}</strong></div>'
        "</div></aside></section>"
    )


# ---------------------------------------------------------------------------
# Section / card headings
# ---------------------------------------------------------------------------
def card_head_html(icon: str, title: str, text: str) -> str:
    return (
        '<div class="dq-card-head">'
        f'<div class="dq-icon-tile">{ico(icon)}</div>'
        f'<div><h3>{_esc(title)}</h3><p>{text}</p></div></div>'
    )


def section_head_html(icon: str, title: str, body_html: str) -> str:
    return (
        '<div class="dq-section-head">'
        f'<div class="dq-icon-tile">{ico(icon)}</div>'
        f'<div><h2>{_esc(title)}</h2><p>{body_html}</p></div></div>'
    )


def subhead_html(icon: str, title: str, note: str = "") -> str:
    note_html = f'<span class="dq-subhead-note">{_esc(note)}</span>' if note else ""
    return (
        '<div class="dq-subhead">'
        f'{ico(icon)}<h3>{_esc(title)}</h3>{note_html}</div>'
    )


# ---------------------------------------------------------------------------
# Single-order tab fragments
# ---------------------------------------------------------------------------
def formula_html(distance: Any, prep: Any, total: float | None) -> str:
    if total is None or distance is None or prep is None:
        body = '<span class="dq-formula-empty">Enter a distance and prep estimate to derive the total.</span>'
    else:
        body = (
            '<span class="dq-formula-eq"><code>estimated_total_mins</code> = '
            f"{float(prep):g} + {MINS_PER_KM:.0f} × {float(distance):g} = <b>{total:.1f} min</b></span>"
        )
    return (
        '<div class="dq-formula">'
        f'{ico("functions")}<div class="dq-formula-body">'
        '<span class="dq-formula-label">Derived at checkout</span>'
        f"{body}</div></div>"
    )


def result_summary_html(prob: float, warn: bool, threshold: float) -> str:
    pct = max(0.0, min(100.0, prob * 100.0))
    margin = (prob - threshold) * 100.0
    if warn:
        cls = "warn"
        pill = f'{ico("notification_important")} High risk'
        heading = "Flagged for a late-delivery warning"
        copy = (
            f"Predicted probability <b>{prob:.1%}</b> is at or above your cutoff of "
            f"<b>{threshold:.0%}</b>."
        )
        margin_txt = "at cutoff" if abs(margin) < 0.05 else f"+{margin:.0f} pts vs cutoff"
    else:
        cls = "clear"
        pill = f'{ico("verified")} All clear'
        heading = "No warning triggered"
        copy = (
            f"Predicted probability <b>{prob:.1%}</b> is below your cutoff of "
            f"<b>{threshold:.0%}</b>."
        )
        margin_txt = f"{abs(margin):.0f} pts under cutoff"
    return (
        f'<div class="dq-result-top {cls}">'
        f'<div class="dq-gauge" style="--dq-pct:{pct:.1f}%"><div class="dq-gauge-ring"></div>'
        f'<div class="dq-gauge-center"><span class="dq-gauge-num">{prob:.1%}</span>'
        '<span class="dq-gauge-label">late risk</span></div></div>'
        '<div class="dq-result-copy">'
        f'<span class="dq-status-pill {cls}">{pill}</span>'
        f"<h3>{heading}</h3><p>{copy}</p>"
        '<div class="dq-result-chips">'
        f'<span class="dq-mini-chip">Cutoff <b>{threshold:.0%}</b></span>'
        f'<span class="dq-mini-chip">Margin <b>{margin_txt}</b></span>'
        "</div></div></div>"
    )


# ---------------------------------------------------------------------------
# Batch tab fragments
# ---------------------------------------------------------------------------
def template_info_html() -> str:
    return (
        '<div class="dq-tpl-info">'
        f'<div class="dq-icon-tile">{ico("description")}</div>'
        '<div><b>Need a template?</b><span>Five input columns, ready to edit.</span></div></div>'
    )


_TABLE_LABELS = {
    "order_id": "Order ID",
    "distance_km": "Distance (km)",
    "item_count": "Items",
    "estimated_prep_mins": "Est. prep (min)",
    "estimated_total_mins": "Est. total (min)",
    "is_rainy": "Rainy",
    "is_peak_hour": "Peak hour",
    "prob_late": "Late risk",
    "warn_late": "Warning",
    "threshold": "Cutoff",
    "status": "Status",
}


def _missing(value: Any) -> bool:
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _compact_number(value: Any) -> str:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return _esc(value)
    if math.isnan(num) or math.isinf(num):
        return "—"
    if num.is_integer():
        return str(int(num))
    return f"{num:.2f}".rstrip("0").rstrip(".")


def _flag_cell(value: Any) -> str:
    if _missing(value):
        return '<span class="dq-muted">—</span>'
    try:
        num = float(value)
    except (TypeError, ValueError):
        return f'<span class="dq-invalid-val">{_esc(value)}</span>'
    if num == 0:
        return '<span class="dq-flag">No</span>'
    if num == 1:
        return '<span class="dq-flag yes">Yes</span>'
    return f'<span class="dq-invalid-val" title="Expected 0 or 1">{_esc(value)}</span>'


def _status_cell(value: Any, *, wrap_reason: bool) -> str:
    text = "" if _missing(value) else str(value)
    if text == "OK":
        return '<span class="dq-badge ok"><span class="dot"></span>Validated</span>'
    reason = text.split(":", 1)[1].strip() if text.startswith("REJECTED") and ":" in text else (text or "Rejected by input validation")
    wrap_cls = " wrap" if wrap_reason else ""
    return (
        '<span class="dq-badge bad"><span class="dot"></span>Rejected</span>'
        f'<span class="dq-reason{wrap_cls}" title="{_esc(reason)}">{_esc(reason)}</span>'
    )


def render_scored_table(
    df: pd.DataFrame,
    *,
    wrap_reasons: bool = False,
    assume_warned: bool = False,
) -> str:
    """Theme-aware HTML table for scored batch rows (escaped, status badges)."""
    if df.empty:
        return '<div class="dq-empty">No rows to display.</div>'
    columns = list(df.columns)
    has_status = "status" in columns
    has_warn = "warn_late" in columns
    head = "".join(f"<th>{_esc(_TABLE_LABELS.get(col, col))}</th>" for col in columns)
    body_rows: list[str] = []
    for _, row in df.iterrows():
        status_text = "" if _missing(row.get("status")) else str(row.get("status"))
        ok = (status_text == "OK") if has_status else not _missing(row.get("prob_late"))
        if has_warn:
            warn_val = row.get("warn_late", False)
            warn = False if _missing(warn_val) else bool(warn_val)
        else:
            warn = bool(assume_warned) and ok
        cells: list[str] = []
        for col in columns:
            value = row[col]
            if col == "status":
                cell = _status_cell(value, wrap_reason=wrap_reasons)
            elif col == "prob_late":
                if not ok or _missing(value):
                    cell = '<span class="dq-muted">—</span>'
                else:
                    cls = "dq-prob-warn" if warn else "dq-prob"
                    cell = f'<span class="{cls}">{float(value):.1%}</span>'
            elif col == "warn_late":
                if not ok or _missing(value):
                    cell = '<span class="dq-muted">—</span>'
                elif warn:
                    cell = '<span class="dq-badge warn"><span class="dot"></span>Warn</span>'
                else:
                    cell = '<span class="dq-badge muted"><span class="dot"></span>Clear</span>'
            elif col == "threshold":
                if _missing(value):
                    cell = '<span class="dq-muted">—</span>'
                else:
                    cell = f'<span class="dq-mono">{float(value):.2f}</span>'
            elif col in {"is_rainy", "is_peak_hour"}:
                cell = _flag_cell(value)
            elif _missing(value):
                cell = '<span class="dq-muted">—</span>'
            elif isinstance(value, bool):
                cell = "Yes" if value else "No"
            elif isinstance(value, numbers.Real):
                cell = f'<span class="dq-mono">{_compact_number(value)}</span>'
            else:
                cell = _esc(value)
            cells.append(f"<td>{cell}</td>")
        body_rows.append(f"<tr>{''.join(cells)}</tr>")
    return (
        f'<div class="dq-table-shell"><table class="dq-table"><thead><tr>{head}</tr></thead>'
        f"<tbody>{''.join(body_rows)}</tbody></table></div>"
    )


def table_title_html(icon: str, title: str, count: int | None = None, note: str = "") -> str:
    badge = f'<span class="dq-count">{count}</span>' if count is not None else ""
    note_html = f'<span class="dq-table-note">{_esc(note)}</span>' if note else ""
    return f'<div class="dq-table-title">{ico(icon)}<h3>{_esc(title)}</h3>{badge}{note_html}</div>'


def scored_table_section(
    icon: str,
    title: str,
    df: pd.DataFrame,
    *,
    count: int | None = None,
    note: str = "",
    wrap_reasons: bool = False,
    assume_warned: bool = False,
) -> str:
    return table_title_html(icon, title, count, note) + render_scored_table(
        df, wrap_reasons=wrap_reasons, assume_warned=assume_warned
    )


# ---------------------------------------------------------------------------
# Model card & metrics tab fragments
# ---------------------------------------------------------------------------
def scoreboard_html(scoreboard: list[dict], winner_name: str) -> str:
    if not scoreboard:
        return '<div class="dq-empty">No validation scoreboard found in the metadata.</div>'
    winner_idx = next(
        (i for i, row in enumerate(scoreboard) if str(row.get("Model")) == str(winner_name)),
        None,
    )
    if winner_idx is None:
        winner_idx = max(
            range(len(scoreboard)),
            key=lambda i: float(scoreboard[i].get("Val PR-AUC") or 0.0),
        )
    cards: list[str] = []
    for idx, row in enumerate(scoreboard):
        is_winner = idx == winner_idx
        pr_auc = row.get("Val PR-AUC")
        try:
            bar_width = max(0.0, min(100.0, float(pr_auc) * 100.0))
        except (TypeError, ValueError):
            bar_width = 0.0
        badge = (
            f'<span class="dq-model-badge">{ico("workspace_premium")}Winner</span>'
            if is_winner
            else ""
        )
        cards.append(
            f'<div class="dq-model-card{" winner" if is_winner else ""}">'
            f'<div class="dq-model-top"><span class="dq-model-name">{_esc(row.get("Model", "Model"))}</span>{badge}</div>'
            '<div class="dq-model-primary"><span>Validation PR-AUC</span>'
            f"<b>{_fmt(pr_auc)}</b></div>"
            f'<div class="dq-bar"><span style="width:{bar_width:.1f}%"></span></div>'
            '<div class="dq-model-grid-small">'
            f'<div><span>Precision</span><b>{_fmt(row.get("Val Precision"))}</b></div>'
            f'<div><span>Recall</span><b>{_fmt(row.get("Val Recall"))}</b></div>'
            f'<div><span>F1</span><b>{_fmt(row.get("Val F1"))}</b></div>'
            f'<div><span>ROC-AUC</span><b>{_fmt(row.get("Val ROC-AUC"))}</b></div>'
            "</div></div>"
        )
    return f'<div class="dq-model-grid">{"".join(cards)}</div>'


def _cm_card(title: str, subtitle: str, m: dict) -> str:
    cells = [
        ("good", "TN", m.get("tn"), "on-time · no flag"),
        ("warn", "FP", m.get("fp"), "on-time · flagged"),
        ("danger", "FN", m.get("fn"), "late · missed"),
        ("good", "TP", m.get("tp"), "late · caught"),
    ]
    cells_html = "".join(
        f'<div class="dq-cm-cell {cls}"><span class="dq-cm-k">{k}</span>'
        f"<b>{_esc(v) if v is not None else '—'}</b><small>{desc}</small></div>"
        for cls, k, v, desc in cells
    )
    return (
        '<div class="dq-cm-card">'
        f'<div class="dq-cm-head"><span class="dq-cm-title">{_esc(title)}</span>'
        f'<span class="dq-cm-sub">{_esc(subtitle)}</span></div>'
        f'<div class="dq-cm-grid-2">{cells_html}</div></div>'
    )


def confusion_html(vm: dict, tm: dict, cutoff: float) -> str:
    return (
        '<div class="dq-cm-grid">'
        + _cm_card("Validation split", f"60 orders · 7 late · cutoff {cutoff:.2f}", vm)
        + _cm_card("Sealed test split", f"60 orders · 7 late · cutoff {cutoff:.2f}", tm)
        + "</div>"
    )


def footer_html() -> str:
    return (
        '<footer class="dq-footer">'
        "<span>DeliveryIQ · Week 3 Track A · NED AI Bootcamp</span>"
        "<span>Synthetic QuickBite data · <b>educational demo, not for production decisions</b></span>"
        "</footer>"
    )
