"""DeliveryIQ UI theme + global stylesheet (presentation layer only).

The ML logic lives in ``pipeline.py`` / ``predict.py`` / ``train.py``. This module owns
the visual system used by ``app.py``: three runtime-switchable palettes (Daylight is the
default light theme, Midnight and Aurora are dark themes), the stylesheet that themes
Streamlit's widgets, and two small helpers for injecting <style> blocks.
"""

from __future__ import annotations

import streamlit as st

DEFAULT_THEME = "Daylight"

# ---------------------------------------------------------------------------
# Palettes (every key becomes a --dq-* CSS custom property on :root)
# ---------------------------------------------------------------------------
THEMES: dict[str, dict[str, str]] = {
    "Midnight": {
        "scheme": "dark",
        "bg": "#0a1120",
        "bg-image": "linear-gradient(180deg, #0c1424 0%, #0a1120 55%, #090f1c 100%)",
        "sidebar-bg": "#0e1728",
        "header-bg": "rgba(10, 17, 32, 0.72)",
        "surface": "#111c30",
        "card": "#101b2e",
        "card-sheen": "none",
        "card-border": "#1e2d46",
        "card-border-strong": "rgba(45, 212, 191, 0.48)",
        "border": "rgba(148, 163, 184, 0.16)",
        "border-soft": "rgba(148, 163, 184, 0.10)",
        "text": "#e6eefb",
        "muted": "#94a6bf",
        "faint": "#6b7d97",
        "accent": "#14b8a6",
        "accent-strong": "#5eead4",
        "accent-2": "#38bdf8",
        "accent-grad": "linear-gradient(135deg, #14b8a6 0%, #0d9488 60%, #0f766e 100%)",
        "text-grad": "linear-gradient(135deg, #5eead4 0%, #2dd4bf 55%, #38bdf8 100%)",
        "accent-glow": "rgba(20, 184, 166, 0.28)",
        "accent-soft": "rgba(45, 212, 191, 0.12)",
        "input-bg": "#0d1829",
        "input-border": "#263750",
        "panel-bg": "#0d1829",
        "hero-bg": "#101b2e",
        "chip-bg": "#0e1a2c",
        "upload-bg": "#0d1829",
        "slider-track": "#223149",
        "table-head": "#0e1a2c",
        "row-hover": "rgba(45, 212, 191, 0.05)",
        "code-bg": "rgba(45, 212, 191, 0.13)",
        "code-text": "#99f6e4",
        "blockquote-bg": "rgba(45, 212, 191, 0.06)",
        "warn": "#fbbf24",
        "warn-bg": "rgba(245, 158, 11, 0.13)",
        "warn-border": "rgba(251, 191, 36, 0.34)",
        "ok": "#34d399",
        "ok-bg": "rgba(16, 185, 129, 0.13)",
        "ok-border": "rgba(52, 211, 153, 0.32)",
        "danger": "#fb7185",
        "danger-bg": "rgba(244, 63, 94, 0.13)",
        "danger-border": "rgba(251, 113, 133, 0.34)",
        "info": "#7dd3fc",
        "info-bg": "rgba(56, 189, 248, 0.13)",
        "info-border": "rgba(125, 211, 252, 0.32)",
        "gauge-track": "#223149",
        "gauge-warn": "#fb923c",
        "gauge-clear": "#2dd4bf",
        "scroll": "rgba(148, 163, 184, 0.30)",
        "shadow-sm": "0 1px 2px rgba(2, 6, 23, 0.34)",
        "shadow-md": "0 10px 28px rgba(2, 6, 23, 0.42)",
        "shadow-lg": "0 20px 48px rgba(2, 6, 23, 0.55)",
        "tabbar-bg": "#0c1626",
        "tab-active-bg": "#1a2a44",
        "tab-active-color": "#f1f5f9",
        "tab-inactive": "#94a6bf",
        "tab-shadow": "0 1px 2px rgba(2, 6, 23, 0.45)",
        "seg-bg": "#0c1626",
        "seg-active-bg": "#1e3050",
        "seg-active-color": "#f1f5f9",
        "seg-shadow": "0 1px 2px rgba(2, 6, 23, 0.5)",
    },
    "Daylight": {
        "scheme": "light",
        "bg": "#eef2f6",
        "bg-image": "linear-gradient(180deg, #f1f5f9 0%, #eef2f6 60%, #edf1f6 100%)",
        "sidebar-bg": "#ffffff",
        "header-bg": "rgba(241, 245, 249, 0.82)",
        "surface": "#ffffff",
        "card": "#ffffff",
        "card-sheen": "none",
        "card-border": "#e4e9f0",
        "card-border-strong": "rgba(13, 148, 136, 0.45)",
        "border": "#e2e8f0",
        "border-soft": "#eef2f6",
        "text": "#0f172a",
        "muted": "#5b6b82",
        "faint": "#8492a6",
        "accent": "#0d9488",
        "accent-strong": "#0f766e",
        "accent-2": "#14b8a6",
        "accent-grad": "linear-gradient(135deg, #0f9d8a 0%, #0d9488 55%, #0f766e 100%)",
        "text-grad": "linear-gradient(135deg, #0f766e 0%, #0d9488 50%, #14b8a6 100%)",
        "accent-glow": "rgba(13, 148, 136, 0.22)",
        "accent-soft": "rgba(13, 148, 136, 0.09)",
        "input-bg": "#ffffff",
        "input-border": "#d8e0ea",
        "panel-bg": "#f8fafc",
        "hero-bg": "#ffffff",
        "chip-bg": "#f7faf9",
        "upload-bg": "#fbfcfd",
        "slider-track": "#e2e8f0",
        "table-head": "#f8fafc",
        "row-hover": "#f5faf9",
        "code-bg": "#eef2f6",
        "code-text": "#0f766e",
        "blockquote-bg": "#f4fbf9",
        "warn": "#b45309",
        "warn-bg": "#fff7e6",
        "warn-border": "#f6d9a8",
        "ok": "#15803d",
        "ok-bg": "#f0fdf4",
        "ok-border": "#bbf7d0",
        "danger": "#be123c",
        "danger-bg": "#fff1f2",
        "danger-border": "#fecdd3",
        "info": "#1d4ed8",
        "info-bg": "#eff6ff",
        "info-border": "#bfdbfe",
        "gauge-track": "#e8edf2",
        "gauge-warn": "#ea7c3c",
        "gauge-clear": "#0d9488",
        "scroll": "rgba(15, 23, 42, 0.20)",
        "shadow-sm": "0 1px 2px rgba(15, 23, 42, 0.04), 0 1px 3px rgba(15, 23, 42, 0.03)",
        "shadow-md": "0 6px 20px rgba(15, 23, 42, 0.06)",
        "shadow-lg": "0 16px 40px rgba(15, 23, 42, 0.12)",
        "tabbar-bg": "#e9eef3",
        "tab-active-bg": "#ffffff",
        "tab-active-color": "#0f172a",
        "tab-inactive": "#475569",
        "tab-shadow": "0 1px 3px rgba(15, 23, 42, 0.12)",
        "seg-bg": "#f1f4f8",
        "seg-active-bg": "#ffffff",
        "seg-active-color": "#0f172a",
        "seg-shadow": "0 1px 3px rgba(15, 23, 42, 0.14)",
    },
    "Aurora": {
        "scheme": "dark",
        "bg": "#051512",
        "bg-image": "linear-gradient(180deg, #071b17 0%, #051512 60%, #04110e 100%)",
        "sidebar-bg": "#081d19",
        "header-bg": "rgba(5, 21, 18, 0.72)",
        "surface": "#0c2621",
        "card": "#0b2320",
        "card-sheen": "none",
        "card-border": "#1b3c35",
        "card-border-strong": "rgba(74, 222, 128, 0.45)",
        "border": "rgba(94, 234, 212, 0.15)",
        "border-soft": "rgba(94, 234, 212, 0.09)",
        "text": "#e6fff8",
        "muted": "#8fb5ab",
        "faint": "#648c82",
        "accent": "#22c55e",
        "accent-strong": "#86efac",
        "accent-2": "#2dd4bf",
        "accent-grad": "linear-gradient(135deg, #16a34a 0%, #0d9488 60%, #0f766e 100%)",
        "text-grad": "linear-gradient(135deg, #86efac 0%, #34d399 50%, #2dd4bf 100%)",
        "accent-glow": "rgba(34, 197, 94, 0.26)",
        "accent-soft": "rgba(74, 222, 128, 0.11)",
        "input-bg": "#0a201c",
        "input-border": "#21463e",
        "panel-bg": "#0a201c",
        "hero-bg": "#0b2320",
        "chip-bg": "#0a211d",
        "upload-bg": "#0a201c",
        "slider-track": "#1d3f38",
        "table-head": "#0a211d",
        "row-hover": "rgba(74, 222, 128, 0.05)",
        "code-bg": "rgba(74, 222, 128, 0.12)",
        "code-text": "#bbf7d0",
        "blockquote-bg": "rgba(74, 222, 128, 0.06)",
        "warn": "#fbbf24",
        "warn-bg": "rgba(245, 158, 11, 0.13)",
        "warn-border": "rgba(251, 191, 36, 0.34)",
        "ok": "#4ade80",
        "ok-bg": "rgba(34, 197, 94, 0.12)",
        "ok-border": "rgba(74, 222, 128, 0.30)",
        "danger": "#fb7185",
        "danger-bg": "rgba(244, 63, 94, 0.13)",
        "danger-border": "rgba(251, 113, 133, 0.34)",
        "info": "#7dd3fc",
        "info-bg": "rgba(56, 189, 248, 0.13)",
        "info-border": "rgba(125, 211, 252, 0.32)",
        "gauge-track": "#1d3f38",
        "gauge-warn": "#fb923c",
        "gauge-clear": "#4ade80",
        "scroll": "rgba(94, 234, 212, 0.26)",
        "shadow-sm": "0 1px 2px rgba(0, 12, 10, 0.34)",
        "shadow-md": "0 10px 28px rgba(0, 12, 10, 0.44)",
        "shadow-lg": "0 20px 48px rgba(0, 12, 10, 0.56)",
        "tabbar-bg": "#071b17",
        "tab-active-bg": "#12362f",
        "tab-active-color": "#f0fdf4",
        "tab-inactive": "#8fb5ab",
        "tab-shadow": "0 1px 2px rgba(0, 12, 10, 0.45)",
        "seg-bg": "#071b17",
        "seg-active-bg": "#163a33",
        "seg-active-color": "#f0fdf4",
        "seg-shadow": "0 1px 2px rgba(0, 12, 10, 0.5)",
    },
}

THEME_ACCENTS = {"Midnight": "#5eead4", "Daylight": "#0d9488", "Aurora": "#4ade80"}

# ---------------------------------------------------------------------------
# Base stylesheet (all colours come from --dq-* variables defined per theme)
# ---------------------------------------------------------------------------
BASE_CSS = r"""
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600&display=swap');

/* ---------- Shell ---------- */
html, body { background: var(--dq-bg) !important; color: var(--dq-text) !important; }
.stApp {
  background-color: var(--dq-bg) !important;
  background-image: var(--dq-bg-image) !important;
  background-attachment: fixed !important;
  color: var(--dq-text) !important;
  color-scheme: var(--dq-scheme);
  font-family: 'Plus Jakarta Sans', 'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif !important;
}
.stApp p, .stApp li, .stApp label, .stApp input, .stApp button, .stApp table, .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6 {
  font-family: 'Plus Jakarta Sans', 'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif;
}
[data-testid="stAppViewContainer"] { background: transparent !important; }
[data-testid="stMain"] { background: transparent !important; color: var(--dq-text) !important; }
[data-testid="stMainBlockContainer"] {
  max-width: 1020px !important;
  margin: 0 auto !important;
  padding: 2.2rem 2rem 3rem !important;
}
[data-testid="stHeader"] { background: transparent !important; }
[data-testid="stToolbar"] { background: transparent !important; right: 0.75rem !important; }
[data-testid="stAppDeployButton"] { display: none !important; }
[data-testid="stMainMenuButton"] { color: var(--dq-muted) !important; border-radius: 8px !important; }
[data-testid="stMainMenuButton"]:hover { background: var(--dq-accent-soft) !important; color: var(--dq-text) !important; }
[data-testid="stElementContainer"]:has(style) { display: none !important; }
::-webkit-scrollbar { width: 10px; height: 10px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: var(--dq-scroll); border-radius: 99px; border: 2px solid transparent; background-clip: content-box; }
::selection { background: var(--dq-accent-soft); }

[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"],
[data-testid="stTabPanel"] > [data-testid="stVerticalBlock"],
[data-testid="stColumn"] > [data-testid="stVerticalBlock"] { gap: 0.85rem !important; }

/* ---------- Typography ---------- */
h1, h2, h3, h4, h5, h6 { color: var(--dq-text) !important; letter-spacing: -0.02em; }
.stMarkdown, .stMarkdown p, .stMarkdown li, .stMarkdown td, .stMarkdown th, .stMarkdown strong { color: var(--dq-text) !important; }
.stMarkdown a { color: var(--dq-accent-strong) !important; text-decoration-color: var(--dq-accent) !important; }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { color: var(--dq-muted) !important; font-size: 0.77rem !important; line-height: 1.58 !important; }
.stMarkdown code, .dq-code {
  font-family: 'JetBrains Mono', 'Cascadia Code', Consolas, monospace !important;
  font-size: 0.82em !important; background: var(--dq-code-bg) !important; color: var(--dq-code-text) !important;
  padding: 2px 6px !important; border-radius: 5px !important;
}
.dq-mono { font-family: 'JetBrains Mono', 'Cascadia Code', Consolas, monospace; }

/* Material Symbols helper for custom HTML */
.dq-ico {
  font-family: 'Material Symbols Rounded'; font-weight: 400; font-style: normal;
  font-size: 18px; line-height: 1; letter-spacing: normal; text-transform: none;
  display: inline-flex; align-items: center; justify-content: center; white-space: nowrap;
  direction: ltr; font-feature-settings: 'liga'; -webkit-font-feature-settings: 'liga';
  -webkit-font-smoothing: antialiased; font-variation-settings: 'FILL' 0, 'wght' 500, 'GRAD' 0, 'opsz' 24;
  flex: 0 0 auto;
}
.dq-grad-text { background: var(--dq-text-grad, var(--dq-accent-grad)); -webkit-background-clip: text; background-clip: text; color: transparent !important; -webkit-text-fill-color: transparent; }
.dq-muted { color: var(--dq-muted) !important; }

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"] { background: var(--dq-sidebar-bg) !important; border-right: 1px solid var(--dq-border) !important; }
[data-testid="stSidebarContent"] { background: transparent !important; }
[data-testid="stSidebarHeader"] { height: 40px !important; padding: 8px 8px 0 14px !important; margin: 0 !important; }
[data-testid="stSidebarUserContent"] { padding: 0.15rem 1.15rem 2rem !important; }
[data-testid="stSidebarUserContent"] > [data-testid="stVerticalBlock"] { gap: 0.62rem !important; }
[data-testid="stSidebarCollapseButton"] button { color: var(--dq-muted) !important; border-radius: 8px !important; }
[data-testid="stSidebarCollapseButton"] button:hover { background: var(--dq-accent-soft) !important; color: var(--dq-text) !important; }

.dq-brand { display: flex; align-items: center; gap: 11px; padding: 2px 0 6px; }
.dq-brand-mark {
  width: 38px; height: 38px; border-radius: 11px; background: var(--dq-accent-grad);
  display: grid; place-items: center; color: #fff; flex: 0 0 auto; box-shadow: 0 4px 12px var(--dq-accent-glow);
}
.dq-brand-mark .dq-ico { font-size: 22px; color: #fff; font-variation-settings: 'FILL' 1, 'wght' 500, 'GRAD' 0, 'opsz' 24; }
.dq-brand-name { font-size: 1.16rem; font-weight: 800; letter-spacing: -0.025em; color: var(--dq-text); line-height: 1.2; }
.dq-brand-tag { font-size: 0.56rem; color: var(--dq-muted); letter-spacing: 0.14em; text-transform: uppercase; font-weight: 700; margin-top: 2px; }
.dq-side-label {
  display: flex; align-items: center; gap: 6px; margin: 8px 2px 0;
  font-size: 0.61rem; font-weight: 700; letter-spacing: 0.11em; text-transform: uppercase; color: var(--dq-muted);
}
.dq-side-label .dq-ico { font-size: 15px; color: var(--dq-accent-strong); }
.dq-side-label--spaced { margin-top: 12px; }
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p { color: var(--dq-text) !important; }

.dq-glance {
  background: var(--dq-surface); border: 1px solid var(--dq-card-border);
  border-radius: 12px; padding: 12px 13px; margin-top: 4px; box-shadow: var(--dq-shadow-sm);
}
.dq-glance-head { display: flex; align-items: center; gap: 6px; font-size: 0.59rem; font-weight: 800; letter-spacing: 0.1em; text-transform: uppercase; color: var(--dq-muted); margin-bottom: 8px; }
.dq-glance-head .dq-ico { font-size: 15px; color: var(--dq-accent-strong); }
.dq-glance-row { display: flex; justify-content: space-between; align-items: baseline; gap: 10px; padding: 5px 0; border-bottom: 1px solid var(--dq-border-soft); }
.dq-glance-row:last-of-type { border-bottom: none; }
.dq-glance-row > span { font-size: 0.67rem; color: var(--dq-muted); flex: 0 0 auto; }
.dq-glance-row > b { font-size: 0.68rem; color: var(--dq-text); font-weight: 700; text-align: right; line-height: 1.4; }
.dq-glance-foot { display: flex; align-items: flex-start; gap: 7px; margin-top: 8px; padding: 9px 10px; border-radius: 9px; background: var(--dq-ok-bg); border: 1px solid var(--dq-ok-border); }
.dq-glance-foot .dq-ico { font-size: 15px; color: var(--dq-ok); margin-top: 1px; font-variation-settings: 'FILL' 1, 'wght' 500, 'GRAD' 0, 'opsz' 20; }
.dq-glance-foot span { display: block; font-size: 0.56rem; font-weight: 800; letter-spacing: 0.08em; text-transform: uppercase; color: var(--dq-ok); }
.dq-glance-foot b { display: block; font-size: 0.65rem; color: var(--dq-text); font-weight: 600; margin-top: 1px; line-height: 1.45; }

/* Theme segmented control */
[data-testid="stSidebar"] [data-testid="stButtonGroup"] > div[role="radiogroup"] {
  display: flex !important; width: 100% !important; gap: 4px !important; padding: 4px !important;
  background: var(--dq-seg-bg) !important; border: 1px solid var(--dq-border) !important;
  border-radius: 10px !important; height: auto !important; margin: 0 !important;
}
[data-testid="stSidebar"] [data-testid="stButtonGroup"] button[data-variant="segmented_control"] {
  flex: 1 1 0 !important; min-width: 0 !important; margin: 0 !important; padding: 0 4px !important;
  height: 30px !important; border-radius: 7px !important; border: 1px solid transparent !important;
  background: transparent !important; color: var(--dq-muted) !important; box-shadow: none !important;
  justify-content: center !important; transition: all 0.16s ease !important; gap: 0 !important;
  overflow: hidden !important;
}
[data-testid="stSidebar"] [data-testid="stButtonGroup"] button[data-variant="segmented_control"]:hover { color: var(--dq-text) !important; background: var(--dq-accent-soft) !important; }
[data-testid="stSidebar"] [data-testid="stButtonGroup"] button[data-variant="segmented_control"][data-selected="true"] {
  background: var(--dq-seg-active-bg) !important; color: var(--dq-seg-active-color) !important;
  border-color: var(--dq-border) !important; box-shadow: var(--dq-seg-shadow) !important;
}
[data-testid="stSidebar"] [data-testid="stButtonGroup"] button[data-variant="segmented_control"] p {
  font-size: 0.7rem !important; font-weight: 700 !important; margin: 0 !important; color: inherit !important;
  white-space: nowrap; letter-spacing: -0.01em; line-height: 1.2 !important;
}

/* ---------- Slider ---------- */
[data-testid="stSlider"] [role="group"] { padding-top: 1.5rem !important; padding-bottom: 0.1rem !important; }
[data-testid="stSlider"] [data-testid="stSliderTickBar"] { display: none !important; }
[data-testid="stSlider"] div[role="group"] > div[data-orientation="horizontal"] > div:nth-child(2) {
  width: 16px !important; height: 16px !important; border: 2px solid var(--dq-accent) !important;
  background-color: var(--dq-surface) !important; border-radius: 100% !important;
  box-shadow: 0 1px 4px rgba(15, 23, 42, 0.18) !important;
}
[data-testid="stSlider"] [data-testid="stSliderThumbValue"] {
  top: -30px !important; background: var(--dq-surface) !important; border: 1px solid var(--dq-input-border) !important;
  border-radius: 6px !important; padding: 1px 7px !important; box-shadow: var(--dq-shadow-sm) !important;
  height: auto !important; min-width: 0 !important; line-height: 1.35 !important;
}
[data-testid="stSlider"] [data-testid="stSliderThumbValue"] [data-testid="stMarkdownContainer"],
[data-testid="stSlider"] [data-testid="stSliderThumbValue"] p {
  font-family: 'Plus Jakarta Sans', 'Segoe UI', sans-serif !important; font-size: 0.67rem !important;
  font-weight: 700 !important; color: var(--dq-text) !important; margin: 0 !important; line-height: 1.35 !important;
}

/* ---------- Widget labels + inputs ---------- */
[data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] p {
  color: var(--dq-text) !important; font-size: 0.78rem !important; font-weight: 600 !important; letter-spacing: 0;
}
[data-testid="stWidgetLabel"] { margin-bottom: 4px !important; }
[data-testid="stWidgetLabel"] [data-testid="stTooltipIcon"] { color: var(--dq-faint) !important; }
[data-testid="stNumberInputContainer"] {
  height: 40px !important; background: var(--dq-input-bg) !important; border: 1px solid var(--dq-input-border) !important;
  border-radius: 8px !important; transition: border-color 0.16s, box-shadow 0.16s !important;
  display: flex !important; align-items: center !important; overflow: hidden;
}
[data-testid="stNumberInputContainer"] > div:has([data-testid="stNumberInputStepDown"]) {
  display: flex !important; align-items: center !important; gap: 1px !important;
  padding-right: 5px !important; flex: 0 0 auto !important;
}
[data-testid="stNumberInputStepDown"], [data-testid="stNumberInputStepUp"] {
  width: 24px !important; height: 28px !important; min-width: 24px !important; padding: 0 !important;
  border: none !important; background: transparent !important; color: var(--dq-muted) !important;
  border-radius: 6px !important; display: inline-flex !important; align-items: center !important;
  justify-content: center !important; box-shadow: none !important;
}
[data-testid="stNumberInputStepDown"] svg, [data-testid="stNumberInputStepUp"] svg { width: 10px !important; height: 10px !important; color: currentColor !important; }
[data-testid="stNumberInputStepDown"]:hover, [data-testid="stNumberInputStepUp"]:hover { background: var(--dq-accent-soft) !important; color: var(--dq-accent-strong) !important; }
[data-testid="stNumberInputContainer"]:focus-within { border-color: var(--dq-accent) !important; box-shadow: 0 0 0 3px var(--dq-accent-soft) !important; }
[data-testid="stNumberInputField"] {
  height: 100% !important; flex: 1 1 auto !important; width: 100% !important; min-width: 0 !important;
  padding: 0 4px 0 11px !important; background: transparent !important; border: none !important;
  color: var(--dq-text) !important; font-size: 0.88rem !important; font-weight: 600 !important;
  caret-color: var(--dq-accent) !important; appearance: textfield; -moz-appearance: textfield;
  box-shadow: none !important; outline: none !important;
}
[data-testid="stNumberInputField"]::-webkit-outer-spin-button,
[data-testid="stNumberInputField"]::-webkit-inner-spin-button { -webkit-appearance: none; margin: 0; }
[data-testid="stNumberInputField"]::placeholder { color: var(--dq-faint) !important; }

[data-testid="stSelectbox"] .react-aria-ComboBox > div[role="group"] {
  height: 40px !important; background: var(--dq-input-bg) !important; border: 1px solid var(--dq-input-border) !important;
  border-radius: 8px !important; transition: border-color 0.16s, box-shadow 0.16s !important;
}
[data-testid="stSelectbox"] .react-aria-ComboBox > div[role="group"]:focus-within,
[data-testid="stSelectbox"] .react-aria-ComboBox[data-open] > div[role="group"] {
  border-color: var(--dq-accent) !important; box-shadow: 0 0 0 3px var(--dq-accent-soft) !important;
}
[data-testid="stSelectbox"] input[role="combobox"] {
  height: 100% !important; padding: 0 4px 0 11px !important; background: transparent !important; border: none !important;
  color: var(--dq-text) !important; font-size: 0.86rem !important; font-weight: 600 !important; caret-color: var(--dq-accent) !important;
}
[data-testid="stSelectbox"] button[aria-label="Open"] {
  height: 100% !important; padding: 0 11px 0 2px !important; background: transparent !important; border: none !important; color: var(--dq-muted) !important;
}
[data-testid="stSelectbox"] button[aria-label="Open"] svg { width: 17px !important; height: 17px !important; }
[data-testid="stSelectboxVirtualDropdown"] {
  background: var(--dq-surface) !important; border: 1px solid var(--dq-card-border) !important;
  border-radius: 10px !important; box-shadow: var(--dq-shadow-lg) !important; padding: 4px !important;
}
[data-testid="stSelectboxVirtualDropdown"] [role="option"] {
  color: var(--dq-text) !important; font-size: 0.85rem !important; font-weight: 600 !important;
  padding: 0 8px !important; border-radius: 7px !important;
}
[data-testid="stSelectboxVirtualDropdown"] [role="option"] [data-item-hl] { padding: 7px 6px !important; border-radius: 6px !important; }
[data-testid="stSelectboxVirtualDropdown"] [role="option"][data-focused="true"] [data-item-hl],
[data-testid="stSelectboxVirtualDropdown"] [role="option"]:hover [data-item-hl] { background: var(--dq-accent-soft) !important; color: var(--dq-text) !important; }
[data-testid="stSelectboxVirtualDropdown"] [role="option"][aria-selected="true"] { color: var(--dq-accent-strong) !important; }

/* ---------- File uploader ---------- */
[data-testid="stFileUploaderDropzone"] {
  background: var(--dq-upload-bg) !important; border: 1.5px dashed var(--dq-input-border) !important;
  border-radius: 11px !important; padding: 13px 14px !important; gap: 10px !important; align-items: center !important;
  transition: border-color 0.18s, background 0.18s !important; min-height: 68px;
}
[data-testid="stFileUploaderDropzone"]:hover { border-color: var(--dq-accent) !important; background: var(--dq-accent-soft) !important; }
[data-testid="stFileUploaderDropzoneInstructions"] { color: var(--dq-muted) !important; }
[data-testid="stFileUploaderDropzoneInstructions"] span, [data-testid="stFileUploaderDropzoneInstructions"] small, [data-testid="stFileUploaderDropzoneInstructions"] div { color: var(--dq-muted) !important; font-size: 0.74rem !important; }
[data-testid="stFileUploaderDropzone"] button {
  background: var(--dq-accent-grad) !important; color: #ffffff !important; border: none !important;
  border-radius: 8px !important; height: 36px !important; padding: 0 13px !important;
  font-weight: 700 !important; box-shadow: 0 2px 6px var(--dq-accent-glow) !important; margin: 0 !important;
}
[data-testid="stFileUploaderDropzone"] button p, [data-testid="stFileUploaderDropzone"] button span { color: #ffffff !important; font-weight: 700 !important; font-size: 0.78rem !important; }
[data-testid="stFileUploaderFile"] { color: var(--dq-text) !important; }
[data-testid="stFileUploaderFile"] * { color: var(--dq-text) !important; }
[data-testid="stFileUploaderDeleteBtn"] button { color: var(--dq-danger) !important; }

/* ---------- Buttons / download ---------- */
[data-testid="stBaseButton-secondary"] {
  background: var(--dq-input-bg) !important; color: var(--dq-text) !important; border: 1px solid var(--dq-input-border) !important;
  border-radius: 8px !important; font-weight: 600 !important; transition: all 0.16s ease !important;
}
[data-testid="stBaseButton-secondary"]:hover { border-color: var(--dq-accent) !important; color: var(--dq-accent-strong) !important; }
[data-testid="stDownloadButton"] button {
  background: var(--dq-accent-grad) !important; color: #ffffff !important; border: none !important;
  border-radius: 8px !important; padding: 0 15px !important; min-height: 38px !important;
  font-size: 0.78rem !important; font-weight: 700 !important; box-shadow: 0 2px 8px var(--dq-accent-glow) !important;
  transition: transform 0.16s ease, box-shadow 0.16s ease, filter 0.16s ease !important;
}
[data-testid="stDownloadButton"] button:hover { filter: brightness(1.07); transform: translateY(-1px); box-shadow: 0 6px 16px var(--dq-accent-glow) !important; }
[data-testid="stDownloadButton"] button p { color: #ffffff !important; font-weight: 700 !important; font-size: 0.78rem !important; margin: 0 !important; }
[data-testid="stDownloadButton"] button svg, [data-testid="stDownloadButton"] button [data-testid="stIconMaterial"] { color: #ffffff !important; }

/* ---------- Tabs ---------- */
[data-testid="stTabs"] { margin-top: 0.3rem; }
[data-testid="stTabs"] [role="tablist"] {
  display: flex !important; flex-wrap: nowrap !important; width: 100% !important; max-width: 100%;
  gap: 4px !important; padding: 5px !important; margin: 0 !important;
  background: var(--dq-tabbar-bg) !important; border: 1px solid var(--dq-card-border) !important;
  border-radius: 12px !important; box-shadow: none !important; overflow-x: auto; overflow-y: hidden;
}
[data-testid="stTabs"] [role="tablist"]::after { display: none !important; }
[data-testid="stTab"] {
  flex: 0 0 auto !important; border-radius: 8px !important; padding: 7px 13px !important; margin: 0 !important;
  min-height: 36px; color: var(--dq-tab-inactive) !important; background: transparent !important;
  transition: all 0.16s ease !important; gap: 6px !important; white-space: nowrap !important;
}
[data-testid="stTab"] p { font-size: 0.82rem !important; font-weight: 600 !important; color: inherit !important; margin: 0 !important; white-space: nowrap !important; }
[data-testid="stTab"] .react-aria-SelectionIndicator { display: none !important; }
[data-testid="stTab"]::before {
  font-family: 'Material Symbols Rounded'; font-weight: 400; font-style: normal;
  font-size: 17px; line-height: 1; letter-spacing: normal; text-transform: none;
  display: inline-flex; align-items: center; justify-content: center;
  font-feature-settings: 'liga'; -webkit-font-feature-settings: 'liga';
  -webkit-font-smoothing: antialiased; color: inherit; flex: 0 0 auto;
  font-variation-settings: 'FILL' 0, 'wght' 500, 'GRAD' 0, 'opsz' 24;
}
[data-testid="stTab"]:nth-child(1)::before { content: "bolt"; }
[data-testid="stTab"]:nth-child(2)::before { content: "upload_file"; }
[data-testid="stTab"]:nth-child(3)::before { content: "insights"; }
[data-testid="stTab"]:hover { background: var(--dq-accent-soft) !important; color: var(--dq-text) !important; }
[data-testid="stTab"][aria-selected="true"] {
  background: var(--dq-tab-active-bg) !important; color: var(--dq-tab-active-color) !important;
  box-shadow: var(--dq-shadow-sm), var(--dq-tab-shadow) !important;
}
[data-testid="stTab"][aria-selected="true"] p { font-weight: 700 !important; }
[data-testid="stTab"][aria-selected="true"]::before { color: var(--dq-accent-strong); font-variation-settings: 'FILL' 1, 'wght' 500, 'GRAD' 0, 'opsz' 24; }
[data-testid="stTabPanel"] { padding-top: 0.6rem !important; }

/* ---------- Hero ---------- */
.dq-hero {
  display: flex; gap: 26px; align-items: center; justify-content: space-between; flex-wrap: wrap;
  padding: 27px 30px 25px; background: var(--dq-hero-bg); border: 1px solid var(--dq-card-border);
  border-radius: 16px; box-shadow: var(--dq-shadow-sm);
}
.dq-hero-copy { flex: 1 1 380px; min-width: 0; }
.dq-eyebrow {
  display: inline-flex; align-items: center; gap: 7px; padding: 5px 10px; border-radius: 99px;
  font-size: 0.6rem; font-weight: 700; letter-spacing: 0.1em; text-transform: uppercase;
  color: var(--dq-ok); background: var(--dq-ok-bg); border: 1px solid var(--dq-ok-border);
}
.dq-eyebrow-dot { width: 6px; height: 6px; border-radius: 50%; background: var(--dq-ok); flex: 0 0 auto; }
.dq-hero-title {
  margin: 14px 0 0 !important; font-size: clamp(2.25rem, 4vw, 3rem) !important; font-weight: 800 !important;
  letter-spacing: -0.04em !important; line-height: 1.02 !important; color: var(--dq-text) !important;
}
.dq-hero-kicker { margin: 8px 0 0 !important; font-size: 1.02rem; font-weight: 700; color: var(--dq-text); letter-spacing: -0.012em; }
.dq-hero-text { margin: 9px 0 0 !important; font-size: 0.86rem; line-height: 1.68; color: var(--dq-muted); max-width: 560px; }
.dq-chip-row { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 15px; }
.dq-chip {
  display: inline-flex; align-items: center; gap: 6px; padding: 6px 11px; border-radius: 99px;
  background: var(--dq-chip-bg); border: 1px solid var(--dq-border); color: var(--dq-text);
  font-size: 0.7rem; font-weight: 600; white-space: nowrap;
}
.dq-chip .dq-ico { font-size: 15px; color: var(--dq-ok); font-variation-settings: 'FILL' 1, 'wght' 500, 'GRAD' 0, 'opsz' 20; }
.dq-hero-panel {
  flex: 0 1 262px; min-width: 230px; padding: 16px 18px 15px;
  background: var(--dq-panel-bg); border: 1px solid var(--dq-card-border); border-radius: 12px;
}
.dq-panel-top { display: flex; align-items: center; justify-content: space-between; margin-bottom: 10px; }
.dq-live { display: inline-flex; align-items: center; gap: 6px; font-size: 0.6rem; font-weight: 800; letter-spacing: 0.1em; text-transform: uppercase; color: var(--dq-ok); }
.dq-live-dot { width: 7px; height: 7px; border-radius: 50%; background: var(--dq-ok); }
.dq-panel-ver { font-size: 0.62rem; font-weight: 700; color: var(--dq-muted); background: var(--dq-surface); border: 1px solid var(--dq-border); padding: 2px 7px; border-radius: 99px; }
.dq-panel-model { font-size: 1.04rem; font-weight: 800; color: var(--dq-text); letter-spacing: -0.015em; overflow-wrap: anywhere; }
.dq-panel-sub { font-size: 0.68rem; color: var(--dq-muted); margin-top: 3px; }
.dq-panel-stats { display: grid; grid-template-columns: repeat(3, 1fr); gap: 0; margin-top: 13px; padding-top: 12px; border-top: 1px solid var(--dq-border); }
.dq-panel-stats div { display: flex; flex-direction: column; gap: 2px; padding-left: 10px; border-left: 1px solid var(--dq-border-soft); }
.dq-panel-stats div:first-child { padding-left: 0; border-left: none; }
.dq-panel-stats span { font-size: 0.54rem; font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase; color: var(--dq-muted); white-space: nowrap; }
.dq-panel-stats strong { font-size: 0.95rem; font-weight: 800; color: var(--dq-text); font-variant-numeric: tabular-nums; }

/* ---------- Cards (keyed st.container(border=True)) ---------- */
[class*="st-key-dq-card"] {
  background: var(--dq-card) !important; background-image: var(--dq-card-sheen) !important;
  border: 1px solid var(--dq-card-border) !important; border-radius: 16px !important;
  padding: 19px 20px 17px !important; box-shadow: var(--dq-shadow-sm) !important; gap: 12px !important;
}
.st-key-dq-card-inputs, .st-key-dq-card-result { align-self: flex-start !important; }
.st-key-dq-result-metrics { margin-top: 2px; }
.st-key-dq-result-metrics [data-testid="stHorizontalBlock"] { align-items: stretch !important; }
.st-key-dq-result-metrics [data-testid="stColumn"] { display: flex !important; }
.st-key-dq-result-metrics [data-testid="stColumn"] > div { width: 100% !important; }
.st-key-dq-result-metrics [data-testid="stMetric"] { flex: 1 1 auto; min-height: 148px; }
.st-key-dq-result-metrics [data-testid="stMetricValue"] p { font-size: 1.32rem !important; line-height: 1.25 !important; }
.st-key-dq-tpl-action { gap: 8px !important; }
.st-key-dq-tpl-action [data-testid="stDownloadButton"] button { width: 100%; justify-content: center; }

.dq-card-head { display: flex; align-items: flex-start; gap: 11px; }
.dq-icon-tile {
  width: 36px; height: 36px; border-radius: 9px; display: grid; place-items: center; flex: 0 0 auto;
  background: var(--dq-accent-soft); color: var(--dq-accent-strong);
}
.dq-icon-tile .dq-ico { font-size: 20px; }
.dq-card-head .dq-icon-tile { width: 34px; height: 34px; border-radius: 8px; }
.dq-card-head .dq-icon-tile .dq-ico { font-size: 19px; }
.dq-card-head h3 { margin: 0 !important; font-size: 1rem !important; font-weight: 800 !important; letter-spacing: -0.015em; color: var(--dq-text); line-height: 1.35; }
.dq-card-head p { margin: 4px 0 0 !important; font-size: 0.78rem; line-height: 1.58; color: var(--dq-muted); }
.dq-card-head code, .dq-formula code, .dq-section-head code, .dq-subhead code {
  font-family: 'JetBrains Mono', Consolas, monospace; font-size: 0.76em; background: var(--dq-code-bg) !important;
  color: var(--dq-code-text) !important; padding: 2px 6px; border-radius: 5px;
}

/* Derived feature callout */
.dq-formula {
  display: flex; align-items: center; gap: 10px; padding: 10px 12px; border-radius: 10px;
  background: var(--dq-panel-bg); border: 1px solid var(--dq-border); flex-wrap: wrap;
}
.dq-formula > .dq-ico { font-size: 18px; color: var(--dq-accent-strong); }
.dq-formula-body { display: flex; flex-direction: column; gap: 2px; min-width: 0; }
.dq-formula-label { font-size: 0.57rem; font-weight: 800; letter-spacing: 0.1em; text-transform: uppercase; color: var(--dq-muted); }
.dq-formula-eq { font-family: 'JetBrains Mono', Consolas, monospace; font-size: 0.72rem; color: var(--dq-text); line-height: 1.6; overflow-wrap: anywhere; }
.dq-formula-eq code { font-family: 'JetBrains Mono', Consolas, monospace; background: var(--dq-code-bg); color: var(--dq-code-text); padding: 2px 6px; border-radius: 5px; font-size: 0.95em; }
.dq-formula-eq b { color: var(--dq-accent-strong); font-weight: 700; }
.dq-formula-empty { font-size: 0.76rem; color: var(--dq-muted); }

/* ---------- Live result summary ---------- */
.dq-result-top { display: flex; align-items: center; gap: 18px; flex-wrap: wrap; padding: 4px 2px 2px; }
.dq-result-top.warn { --dq-gauge-color: var(--dq-gauge-warn); }
.dq-result-top.clear { --dq-gauge-color: var(--dq-gauge-clear); }
.dq-gauge { position: relative; width: 122px; height: 122px; flex: 0 0 auto; }
.dq-gauge-ring {
  position: absolute; inset: 0; border-radius: 50%;
  background: conic-gradient(var(--dq-gauge-color) var(--dq-pct), var(--dq-gauge-track) 0);
  -webkit-mask: radial-gradient(farthest-side, transparent calc(100% - 12px), #000 calc(100% - 11px));
  mask: radial-gradient(farthest-side, transparent calc(100% - 12px), #000 calc(100% - 11px));
}
.dq-gauge-center {
  position: absolute; inset: 17px; border-radius: 50%; display: flex; flex-direction: column;
  align-items: center; justify-content: center; background: var(--dq-surface);
}
.dq-gauge-num { font-size: 1.38rem; font-weight: 800; letter-spacing: -0.04em; color: var(--dq-text); line-height: 1.1; font-variant-numeric: tabular-nums; }
.dq-gauge-label { font-size: 0.54rem; font-weight: 800; letter-spacing: 0.12em; text-transform: uppercase; color: var(--dq-muted); margin-top: 3px; }
.dq-result-copy { flex: 1 1 190px; min-width: 0; }
.dq-status-pill {
  display: inline-flex; align-items: center; gap: 5px; padding: 4px 10px; border-radius: 99px;
  font-size: 0.6rem; font-weight: 800; letter-spacing: 0.08em; text-transform: uppercase; line-height: 1.35;
}
.dq-status-pill .dq-ico { font-size: 14px; font-variation-settings: 'FILL' 1, 'wght' 500, 'GRAD' 0, 'opsz' 20; }
.dq-status-pill.warn { color: var(--dq-warn); background: var(--dq-warn-bg); border: 1px solid var(--dq-warn-border); }
.dq-status-pill.clear { color: var(--dq-ok); background: var(--dq-ok-bg); border: 1px solid var(--dq-ok-border); }
.dq-result-copy h3 { margin: 9px 0 0 !important; font-size: 1.12rem !important; font-weight: 800 !important; color: var(--dq-text) !important; letter-spacing: -0.02em; line-height: 1.3; }
.dq-result-copy p { margin: 5px 0 0 !important; font-size: 0.79rem; color: var(--dq-muted); line-height: 1.6; }
.dq-result-copy p b { color: var(--dq-text); font-weight: 700; }
.dq-result-chips { display: flex; flex-wrap: wrap; gap: 7px; margin-top: 11px; }
.dq-mini-chip {
  display: inline-flex; align-items: center; gap: 5px; padding: 4px 9px; border-radius: 7px;
  font-size: 0.66rem; font-weight: 600; color: var(--dq-muted);
  background: var(--dq-surface); border: 1px solid var(--dq-border); white-space: nowrap;
}
.dq-mini-chip b { color: var(--dq-text); font-weight: 700; font-variant-numeric: tabular-nums; }

/* ---------- Metrics ---------- */
[data-testid="stHorizontalBlock"] { align-items: stretch; }
[data-testid="stMetric"] {
  height: 100%; background: var(--dq-card) !important;
  border: 1px solid var(--dq-card-border) !important; border-radius: 12px !important;
  padding: 14px 15px 13px !important; box-shadow: var(--dq-shadow-sm) !important;
  transition: border-color 0.18s ease, box-shadow 0.18s ease;
}
[data-testid="stMetric"]:hover { border-color: var(--dq-card-border-strong) !important; box-shadow: var(--dq-shadow-md) !important; }
[data-testid="stMetricLabel"] { color: var(--dq-muted) !important; min-height: 34px; align-items: flex-start !important; }
[data-testid="stMetricLabel"] p { color: var(--dq-muted) !important; font-size: 0.71rem !important; font-weight: 600 !important; line-height: 1.45 !important; margin: 0 !important; white-space: normal !important; letter-spacing: 0.01em; }
[data-testid="stMetricLabel"] [data-testid="stMarkdownContainer"] { overflow: visible !important; text-overflow: clip !important; white-space: normal !important; }
[data-testid="stMetricIcon"] {
  width: 26px !important; height: 26px !important; font-size: 16px !important; display: inline-flex !important;
  align-items: center !important; justify-content: center !important; border-radius: 7px !important;
  background: var(--dq-accent-soft) !important; color: var(--dq-accent-strong) !important;
  margin-right: 8px; vertical-align: middle; flex: 0 0 auto;
  font-variation-settings: 'FILL' 0, 'wght' 500, 'GRAD' 0, 'opsz' 20;
}
[data-testid="stMetricValue"] { margin-top: 6px !important; padding-bottom: 0 !important; color: var(--dq-text) !important; }
[data-testid="stMetricValue"] [data-testid="stMarkdownContainer"] { overflow: visible !important; text-overflow: clip !important; white-space: normal !important; }
[data-testid="stMetricValue"] p {
  color: var(--dq-text) !important; font-family: 'Plus Jakarta Sans', 'Segoe UI', sans-serif !important;
  font-size: 1.6rem !important; font-weight: 800 !important; line-height: 1.18 !important;
  letter-spacing: -0.025em !important; margin: 0 !important; white-space: normal !important;
  overflow-wrap: anywhere; font-variant-numeric: tabular-nums;
}

/* ---------- Alerts ---------- */
[data-testid="stAlertContainer"] {
  border-radius: 11px !important; padding: 12px 14px !important; border: 1px solid var(--dq-border) !important;
  box-shadow: none !important; align-items: flex-start !important; gap: 9px !important;
}
[data-testid="stAlertContainer"] [data-testid^="stAlertContent"] { color: inherit !important; }
[data-testid="stAlertContainer"] .stMarkdown p,
[data-testid="stAlertContainer"] .stMarkdown strong,
[data-testid="stAlertContainer"] .stMarkdown li { font-size: 0.8rem !important; line-height: 1.58 !important; margin: 0 !important; }
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) {
  background: var(--dq-warn-bg) !important; border-color: var(--dq-warn-border) !important;
}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) [data-testid^="stAlertContent"],
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) .stMarkdown p,
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) .stMarkdown strong { color: var(--dq-warn) !important; }
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) {
  background: var(--dq-ok-bg) !important; border-color: var(--dq-ok-border) !important;
}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) [data-testid^="stAlertContent"],
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) .stMarkdown p,
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) .stMarkdown strong { color: var(--dq-ok) !important; }
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) {
  background: var(--dq-info-bg) !important; border-color: var(--dq-info-border) !important;
}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) [data-testid^="stAlertContent"],
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) .stMarkdown p,
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) .stMarkdown strong { color: var(--dq-info) !important; }
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) {
  background: var(--dq-danger-bg) !important; border-color: var(--dq-danger-border) !important;
}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) [data-testid^="stAlertContent"],
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) .stMarkdown p,
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) .stMarkdown strong { color: var(--dq-danger) !important; }

/* ---------- Section headings ---------- */
.dq-section-head { display: flex; align-items: flex-start; gap: 12px; margin: 2px 0 0; }
.dq-section-head h2 { margin: 0 !important; font-size: 1.16rem !important; font-weight: 800 !important; letter-spacing: -0.02em; color: var(--dq-text) !important; line-height: 1.35; }
.dq-section-head p { margin: 5px 0 0 !important; font-size: 0.82rem; line-height: 1.62; color: var(--dq-muted); max-width: 900px; }
.dq-section-head p strong { color: var(--dq-text); }
.dq-subhead { display: flex; align-items: center; gap: 8px; margin: 12px 0 0; flex-wrap: wrap; }
.dq-subhead > .dq-ico { font-size: 19px; color: var(--dq-accent-strong); }
.dq-subhead h3 { margin: 0 !important; font-size: 0.94rem !important; font-weight: 800 !important; color: var(--dq-text) !important; letter-spacing: -0.01em; line-height: 1.35; }
.dq-subhead-note { font-size: 0.66rem; font-weight: 600; color: var(--dq-muted); background: var(--dq-panel-bg); border: 1px solid var(--dq-border); padding: 3px 8px; border-radius: 99px; }

/* ---------- HTML tables ---------- */
.dq-table-title { display: flex; align-items: center; gap: 8px; margin: 10px 0 8px; flex-wrap: wrap; }
.dq-table-title .dq-ico { font-size: 19px; color: var(--dq-accent-strong); }
.dq-table-title h3 { margin: 0 !important; font-size: 0.88rem !important; font-weight: 800 !important; color: var(--dq-text) !important; letter-spacing: -0.01em; }
.dq-count { font-family: 'JetBrains Mono', Consolas, monospace; font-size: 0.64rem; font-weight: 600; color: var(--dq-accent-strong); background: var(--dq-accent-soft); border: 1px solid var(--dq-border); border-radius: 99px; padding: 2px 7px; }
.dq-table-note { font-size: 0.68rem; color: var(--dq-muted); font-weight: 500; }
.dq-table-shell {
  width: 100%; overflow-x: auto; background: var(--dq-surface); border: 1px solid var(--dq-card-border) !important;
  border-radius: 12px !important; box-shadow: var(--dq-shadow-sm) !important; margin: 0 0 4px;
}
.dq-table { width: 100%; border-collapse: separate !important; border-spacing: 0 !important; margin: 0 !important; font-size: 0.79rem !important; color: var(--dq-text) !important; }
.dq-table thead th {
  position: sticky; top: 0; z-index: 1; background: var(--dq-table-head) !important; color: var(--dq-muted) !important;
  font-size: 0.62rem !important; font-weight: 700 !important; letter-spacing: 0.06em; text-transform: uppercase;
  padding: 10px 13px !important; text-align: left !important; border: none !important;
  border-bottom: 1px solid var(--dq-card-border) !important; white-space: nowrap;
}
.dq-table tbody td {
  padding: 9px 13px !important; border: none !important; border-bottom: 1px solid var(--dq-border-soft) !important;
  color: var(--dq-text) !important; vertical-align: middle !important; white-space: nowrap; background: transparent !important;
  font-size: 0.79rem !important; line-height: 1.45 !important;
}
.dq-table tbody tr:last-child td { border-bottom: none !important; }
.dq-table tbody tr:hover td { background: var(--dq-row-hover) !important; }
.dq-badge {
  display: inline-flex; align-items: center; gap: 6px; padding: 3px 8px; border-radius: 99px;
  font-size: 0.66rem !important; font-weight: 700 !important; letter-spacing: 0.01em; white-space: nowrap;
  border: 1px solid transparent; line-height: 1.45;
}
.dq-badge .dot { width: 6px; height: 6px; border-radius: 50%; background: currentColor; }
.dq-badge.ok { color: var(--dq-ok) !important; background: var(--dq-ok-bg) !important; border-color: var(--dq-ok-border) !important; }
.dq-badge.warn { color: var(--dq-warn) !important; background: var(--dq-warn-bg) !important; border-color: var(--dq-warn-border) !important; }
.dq-badge.bad { color: var(--dq-danger) !important; background: var(--dq-danger-bg) !important; border-color: var(--dq-danger-border) !important; }
.dq-badge.muted { color: var(--dq-muted) !important; background: var(--dq-panel-bg) !important; border-color: var(--dq-border) !important; }
.dq-reason { color: var(--dq-danger) !important; font-size: 0.72rem !important; font-weight: 500 !important; margin-left: 7px; display: inline-block; max-width: 340px; vertical-align: middle; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.dq-reason.wrap { white-space: normal; overflow: visible; text-overflow: clip; max-width: 560px; overflow-wrap: anywhere; }
.dq-prob-warn { color: var(--dq-warn) !important; font-weight: 800 !important; font-variant-numeric: tabular-nums; }
.dq-prob { color: var(--dq-text) !important; font-weight: 700 !important; font-variant-numeric: tabular-nums; }
.dq-flag { display: inline-flex; align-items: center; font-size: 0.74rem; color: var(--dq-muted); font-weight: 600; }
.dq-flag::before { content: ""; width: 6px; height: 6px; border-radius: 50%; background: var(--dq-faint); display: inline-block; margin-right: 6px; }
.dq-flag.yes { color: var(--dq-text); }
.dq-flag.yes::before { background: var(--dq-info); box-shadow: 0 0 0 3px var(--dq-info-bg); }
.dq-invalid-val { color: var(--dq-danger) !important; font-weight: 700 !important; background: var(--dq-danger-bg); border: 1px solid var(--dq-danger-border); padding: 2px 7px; border-radius: 6px; font-size: 0.72rem; }

/* ---------- Model scoreboard cards ---------- */
.dq-model-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(215px, 1fr)); gap: 12px; margin-top: 4px; }
.dq-model-card {
  position: relative; padding: 14px 14px 12px; border-radius: 12px; background: var(--dq-card);
  border: 1px solid var(--dq-card-border); box-shadow: var(--dq-shadow-sm);
}
.dq-model-card.winner { border-color: var(--dq-card-border-strong) !important; box-shadow: 0 0 0 1px var(--dq-card-border-strong), var(--dq-shadow-sm) !important; }
.dq-model-top { display: flex; align-items: center; justify-content: space-between; gap: 8px; margin-bottom: 9px; }
.dq-model-name { font-size: 0.82rem; font-weight: 800; color: var(--dq-text); letter-spacing: -0.01em; overflow-wrap: anywhere; }
.dq-model-badge {
  display: inline-flex; align-items: center; gap: 4px; padding: 3px 8px; border-radius: 99px; flex: 0 0 auto;
  font-size: 0.58rem; font-weight: 800; letter-spacing: 0.08em; text-transform: uppercase;
  color: #fff; background: var(--dq-accent-grad); box-shadow: 0 2px 6px var(--dq-accent-glow);
}
.dq-model-badge .dq-ico { font-size: 13px; }
.dq-model-primary { display: flex; align-items: baseline; justify-content: space-between; gap: 8px; margin-bottom: 6px; }
.dq-model-primary span { font-size: 0.66rem; font-weight: 600; color: var(--dq-muted); }
.dq-model-primary b { font-size: 1.28rem; font-weight: 800; color: var(--dq-text); letter-spacing: -0.03em; font-variant-numeric: tabular-nums; }
.dq-model-card.winner .dq-model-primary b { color: var(--dq-accent-strong); }
.dq-bar { height: 6px; border-radius: 99px; background: var(--dq-gauge-track); overflow: hidden; margin-bottom: 11px; }
.dq-bar > span { display: block; height: 100%; border-radius: 99px; background: var(--dq-accent-grad); }
.dq-model-grid-small { display: grid; grid-template-columns: repeat(4, 1fr); gap: 6px; padding-top: 10px; border-top: 1px solid var(--dq-border-soft); }
.dq-model-grid-small div { display: flex; flex-direction: column; gap: 2px; min-width: 0; }
.dq-model-grid-small span { font-size: 0.54rem; font-weight: 700; letter-spacing: 0.05em; text-transform: uppercase; color: var(--dq-faint); white-space: nowrap; }
.dq-model-grid-small b { font-size: 0.74rem; font-weight: 700; color: var(--dq-text); font-variant-numeric: tabular-nums; }

/* ---------- Confusion matrices ---------- */
.dq-cm-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(290px, 1fr)); gap: 12px; margin-top: 4px; }
.dq-cm-card { padding: 14px 14px 13px; border-radius: 12px; background: var(--dq-card); border: 1px solid var(--dq-card-border); box-shadow: var(--dq-shadow-sm); }
.dq-cm-head { display: flex; align-items: baseline; justify-content: space-between; gap: 8px; margin-bottom: 10px; flex-wrap: wrap; }
.dq-cm-title { font-size: 0.84rem; font-weight: 800; color: var(--dq-text); }
.dq-cm-sub { font-size: 0.64rem; font-weight: 600; color: var(--dq-muted); }
.dq-cm-grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
.dq-cm-cell { display: flex; flex-direction: column; gap: 1px; padding: 10px 11px; border-radius: 9px; border: 1px solid var(--dq-border); background: var(--dq-panel-bg); }
.dq-cm-cell .dq-cm-k { font-size: 0.58rem; font-weight: 800; letter-spacing: 0.1em; text-transform: uppercase; }
.dq-cm-cell b { font-size: 1.35rem; font-weight: 800; letter-spacing: -0.03em; color: var(--dq-text); line-height: 1.2; font-variant-numeric: tabular-nums; }
.dq-cm-cell small { font-size: 0.62rem; color: var(--dq-muted); font-weight: 500; }
.dq-cm-cell.good { background: var(--dq-ok-bg); border-color: var(--dq-ok-border); }
.dq-cm-cell.good .dq-cm-k { color: var(--dq-ok); }
.dq-cm-cell.warn { background: var(--dq-warn-bg); border-color: var(--dq-warn-border); }
.dq-cm-cell.warn .dq-cm-k { color: var(--dq-warn); }
.dq-cm-cell.danger { background: var(--dq-danger-bg); border-color: var(--dq-danger-border); }
.dq-cm-cell.danger .dq-cm-k { color: var(--dq-danger); }

/* Template info + uploader card */
.dq-tpl-info { display: flex; align-items: center; gap: 11px; padding: 2px 0; }
.dq-tpl-info > div:last-child { min-width: 0; }
.dq-tpl-info b { display: block; font-size: 0.9rem; font-weight: 800; color: var(--dq-text); letter-spacing: -0.01em; }
.dq-tpl-info span { display: block; font-size: 0.74rem; color: var(--dq-muted); margin-top: 2px; line-height: 1.5; }
.st-key-dq-card-upload [data-testid="stFileUploader"] { margin: 0 !important; }
.st-key-dq-card-upload [data-testid="stFileUploader"] > label { display: none !important; }
.st-key-dq-card-upload [data-testid="stVerticalBlock"] { gap: 0.7rem !important; }
.st-key-dq-card-upload [data-testid="stDownloadButton"],
.st-key-dq-card-upload [data-testid="stDownloadButton"] button { width: 100% !important; }
.st-key-dq-batch-metrics [data-testid="stMetric"] { min-height: 128px; }
.st-key-dq-batch-metrics [data-testid="stMetricLabel"] { min-height: 34px; align-items: flex-start !important; }
.st-key-dq-batch-metrics [data-testid="stMetricValue"] p { font-size: 1.5rem !important; }
.dq-row-label {
  display: flex; align-items: center; gap: 7px; margin: 11px 0 -2px;
  font-size: 0.62rem; font-weight: 800; letter-spacing: 0.1em; text-transform: uppercase; color: var(--dq-muted);
}
.dq-row-label .dq-ico { font-size: 15px; color: var(--dq-accent-strong); }
.dq-row-label em { font-style: normal; color: var(--dq-muted); letter-spacing: 0.02em; text-transform: none; font-weight: 600; font-size: 0.68rem; }

/* ---------- Model card document ---------- */
.st-key-dq-doc {
  background: var(--dq-card) !important; border: 1px solid var(--dq-card-border) !important;
  border-radius: 16px !important; padding: 22px 26px 20px !important; box-shadow: var(--dq-shadow-sm) !important;
  gap: 9px !important;
}
.st-key-dq-doc .stMarkdown h1 { font-size: 1.55rem !important; font-weight: 800 !important; letter-spacing: -0.03em !important; margin: 0 0 6px !important; padding-bottom: 12px !important; border-bottom: 1px solid var(--dq-border) !important; line-height: 1.25 !important; }
.st-key-dq-doc .stMarkdown h2 { font-size: 1.16rem !important; font-weight: 800 !important; letter-spacing: -0.02em !important; margin: 24px 0 8px !important; line-height: 1.3 !important; }
.st-key-dq-doc .stMarkdown h3 { font-size: 0.96rem !important; font-weight: 800 !important; margin: 18px 0 6px !important; color: var(--dq-accent-strong) !important; }
.st-key-dq-doc .stMarkdown p, .st-key-dq-doc .stMarkdown li { font-size: 0.84rem !important; line-height: 1.68 !important; }
.st-key-dq-doc .stMarkdown hr { border-color: var(--dq-border) !important; margin: 18px 0 !important; }
.st-key-dq-doc .stMarkdown table { width: 100% !important; border-collapse: separate !important; border-spacing: 0 !important; margin: 10px 0 16px !important; font-size: 0.8rem !important; border: 1px solid var(--dq-card-border); border-radius: 10px; overflow: hidden; display: table; }
.st-key-dq-doc .stMarkdown thead th { background: var(--dq-table-head) !important; color: var(--dq-muted) !important; font-size: 0.66rem !important; font-weight: 700 !important; letter-spacing: 0.05em; text-transform: uppercase; padding: 9px 11px !important; text-align: left !important; border: none !important; border-bottom: 1px solid var(--dq-card-border) !important; }
.st-key-dq-doc .stMarkdown tbody td { padding: 8px 11px !important; border: none !important; border-bottom: 1px solid var(--dq-border-soft) !important; vertical-align: top !important; color: var(--dq-text) !important; font-size: 0.79rem !important; line-height: 1.55 !important; overflow-wrap: anywhere; }
.st-key-dq-doc .stMarkdown tbody tr:last-child td { border-bottom: none !important; }
.st-key-dq-doc .stMarkdown tbody tr:nth-child(even) td { background: var(--dq-row-hover); }
.st-key-dq-doc .stMarkdown blockquote { margin: 12px 0 !important; padding: 11px 15px !important; border-left: 3px solid var(--dq-accent) !important; background: var(--dq-blockquote-bg) !important; border-radius: 0 10px 10px 0 !important; }
.st-key-dq-doc .stMarkdown blockquote p { color: var(--dq-muted) !important; margin: 0 !important; }
.st-key-dq-doc .stMarkdown pre { background: var(--dq-panel-bg) !important; border: 1px solid var(--dq-border) !important; border-radius: 10px !important; padding: 13px 15px !important; overflow-x: auto; }
.st-key-dq-doc .stMarkdown pre code { background: transparent !important; padding: 0 !important; color: var(--dq-text) !important; font-size: 0.76rem !important; }
.st-key-dq-doc .stMarkdown ul, .st-key-dq-doc .stMarkdown ol { padding-left: 1.25rem !important; }
.st-key-dq-doc .stMarkdown li { margin-bottom: 5px !important; }

/* ---------- Footer ---------- */
.dq-footer {
  display: flex; align-items: center; justify-content: space-between; gap: 10px; flex-wrap: wrap;
  margin-top: 14px; padding-top: 14px; border-top: 1px solid var(--dq-border);
  font-size: 0.7rem; color: var(--dq-faint); line-height: 1.5;
}
.dq-footer b { color: var(--dq-muted); font-weight: 600; }

/* ---------- Responsive ---------- */
@media (max-width: 1100px) {
  [data-testid="stMainBlockContainer"] { padding: 1.9rem 1.4rem 3rem !important; }
  .dq-hero { padding: 22px 22px 20px; }
  .st-key-dq-doc { padding: 18px 16px 16px !important; }
}
@media (max-width: 880px) {
  .dq-hero-panel { flex: 1 1 100%; max-width: none; }
}
@media (max-width: 900px) {
  [data-testid="stHorizontalBlock"]:has(.st-key-dq-card-inputs),
  [data-testid="stHorizontalBlock"]:has(.dq-tpl-info) {
    flex-wrap: wrap !important; row-gap: 0.9rem !important;
  }
  [data-testid="stHorizontalBlock"]:has(.st-key-dq-card-inputs) > [data-testid="stColumn"],
  [data-testid="stHorizontalBlock"]:has(.dq-tpl-info) > [data-testid="stColumn"] {
    flex: 1 1 100% !important; width: 100% !important; max-width: 100% !important; min-width: 0 !important;
  }
  .st-key-dq-result-metrics [data-testid="stHorizontalBlock"],
  .st-key-dq-batch-metrics [data-testid="stHorizontalBlock"],
  .st-key-dq-val-metrics [data-testid="stHorizontalBlock"],
  .st-key-dq-test-metrics [data-testid="stHorizontalBlock"] {
    flex-wrap: wrap !important; row-gap: 0.7rem !important;
  }
  .st-key-dq-result-metrics [data-testid="stColumn"] {
    flex: 1 1 100% !important; width: 100% !important; max-width: 100% !important; min-width: 0 !important;
  }
  .st-key-dq-result-metrics [data-testid="stMetric"] { min-height: 0; padding: 12px 15px !important; }
  .st-key-dq-result-metrics [data-testid="stMetricLabel"] { min-height: 0; margin-bottom: 2px; }
  .st-key-dq-result-metrics [data-testid="stMetricValue"] { margin-top: 2px !important; }
  .st-key-dq-result-metrics [data-testid="stMetricValue"] p { font-size: 1.38rem !important; }
  .st-key-dq-batch-metrics [data-testid="stColumn"],
  .st-key-dq-val-metrics [data-testid="stColumn"],
  .st-key-dq-test-metrics [data-testid="stColumn"] {
    flex: 1 1 calc(50% - 0.5rem) !important; width: calc(50% - 0.5rem) !important;
    max-width: calc(50% - 0.5rem) !important; min-width: 0 !important;
  }
  .dq-model-grid { grid-template-columns: 1fr; }
}
@media (max-width: 720px) {
  .dq-result-top { gap: 14px; }
  .dq-gauge { width: 104px; height: 104px; }
  .dq-gauge-center { inset: 14px; }
  .dq-gauge-num { font-size: 1.18rem; }
  .dq-chip-row { gap: 6px; }
  .dq-chip { font-size: 0.64rem; padding: 5px 9px; }
  .dq-hero-title { font-size: 2.05rem !important; }
}
"""


def _theme_vars(theme: dict[str, str]) -> str:
    return "\n".join(f"  --dq-{key}: {value};" for key, value in theme.items())


def inject_theme_css(theme_name: str) -> None:
    """Inject the selected palette's CSS variables plus the shared stylesheet."""
    theme = THEMES.get(theme_name, THEMES[DEFAULT_THEME])
    css = f"<style>\n:root {{\n{_theme_vars(theme)}\n}}\n{BASE_CSS}\n</style>"
    st.html(css)


def inject_slider_css(threshold: float, minimum: float = 0.10, maximum: float = 0.90) -> None:
    """Style the slider rail for the current cutoff (inline fill gradient)."""
    span = max(maximum - minimum, 1e-9)
    pct = max(0.0, min(100.0, (float(threshold) - minimum) / span * 100.0))
    css = (
        "<style>"
        '[data-testid="stSlider"] div[role="group"] > div[data-orientation="horizontal"] > div:first-child {'
        "  height: 5px !important; border-radius: 99px !important;"
        "  background: linear-gradient(to right, var(--dq-accent) 0%, var(--dq-accent-2) "
        f"{pct:.2f}%, var(--dq-slider-track) {pct:.2f}%, var(--dq-slider-track) 100%) !important;"
        "  box-shadow: none !important;"
        "}"
        "</style>"
    )
    st.html(css)
