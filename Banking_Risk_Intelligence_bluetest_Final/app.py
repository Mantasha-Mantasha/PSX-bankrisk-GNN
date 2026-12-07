from __future__ import annotations
import hashlib
import html
import io
import os
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from data_processing import load_default_data, load_uploaded_files, build_features, validate_dataset, FEATURES
from gnn_model import train_gcn, forecast_latest
from simulation import run_monte_carlo

st.set_page_config(page_title="Banking Risk Intelligence System", page_icon="📈", layout="wide",
                   initial_sidebar_state="expanded")

# =====================================================================================
# Theme system
# =====================================================================================
if "app_theme" not in st.session_state:
    st.session_state.app_theme = "Light"
theme = st.session_state.app_theme if st.session_state.app_theme in ("Light", "Dark") else "Light"

PALETTES = {
    "Light": {
        "scheme": "light", "bg": "#FAFCFB", "panel": "#FFFFFF", "panel2": "#F1F8F4", "sidebar": "#EEF7F2",
        "text": "#1F2D27", "muted": "#5F7268", "border": "#D5E5DC", "border_strong": "#7FA891",
        "accent": "#2E8B6A", "icon": "#3F5A4D", "link": "#246F54", "hover": "#E3F1E9",
        "btn_bg": "#246F54", "btn_text": "#FFFFFF", "btn_hover": "#1D5C45",
        "code_bg": "#E8F3EC", "code_text": "#1B4D3A",
        "info_bg": "#E8F3F8", "info_border": "#8DBBD0",
        "success_bg": "#E4F5EB", "success_border": "#8CCBA8",
        "warning_bg": "#FFF4DC", "warning_border": "#E3C16F",
        "error_bg": "#FBE9E9", "error_border": "#E2A1A1",
        "grid": "#E1ECE5", "plot": "#FFFFFF",
    },
    "Dark": {
        "scheme": "dark", "bg": "#0E1A2B", "panel": "#152638", "panel2": "#1B3047", "sidebar": "#112033",
        "text": "#F2F6FA", "muted": "#B8C7D6", "border": "#2A4260", "border_strong": "#5B7A99",
        "accent": "#6FD3B0", "icon": "#DCE7F1", "link": "#8FE3C7", "hover": "#1F3652",
        "btn_bg": "#6FD3B0", "btn_text": "#0B1522", "btn_hover": "#8FE3C7",
        "code_bg": "#1F3652", "code_text": "#CFF3E4",
        "info_bg": "#16314A", "info_border": "#4F86B0",
        "success_bg": "#12352B", "success_border": "#3E9A78",
        "warning_bg": "#3A3014", "warning_border": "#B09537",
        "error_bg": "#3D2127", "error_border": "#B05A66",
        "grid": "#2A4260", "plot": "#152638",
    },
}
P = PALETTES[theme]

CSS = """
<style>
:root { color-scheme: __SCHEME__; }

/* ---- Page, header, sidebar ---- */
html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
  background: __BG__ !important; color: __TEXT__;
}
[data-testid="stHeader"] {
  background: __BG__ !important;
  z-index: 999 !important;
}
[data-testid="stHeader"] :is(button, a, span, svg) { color: __ICON__ !important; fill: currentColor; }
[data-testid="stSidebar"], [data-testid="stSidebar"] > div, [data-testid="stSidebarContent"] {
  background: __SIDEBAR__ !important;
}
[data-testid="stSidebar"] { border-right: 1px solid __BORDER__; }
.block-container { padding-top: 1.5rem; padding-bottom: 2.5rem; max-width: 1500px; }

/* ---- Fix icon alignment & prevent Material Icon ligature text overflow on mobile ---- */
[data-testid="stIconMaterial"], .material-symbols-rounded {
  display: inline-flex !important;
  align-items: center !important;
  justify-content: center !important;
  line-height: 1 !important;
  vertical-align: middle !important;
  overflow: hidden !important;
  max-width: 1.5em !important;
  white-space: nowrap !important;
}
[data-testid="stToolbar"], [data-testid="stHeader"] > div {
  display: flex !important;
  flex-direction: row !important;
  align-items: center !important;
  flex-wrap: nowrap !important;
}

/* ---- Text: headings, markdown, labels, captions ---- */
[data-testid="stHeading"] *, h1, h2, h3, h4, h5, h6 { color: __TEXT__; }
[data-testid="stMarkdownContainer"] :is(p, li, span, strong, em, h1, h2, h3, h4, h5, h6) { color: __TEXT__; }
[data-testid="stMarkdownContainer"] a { color: __LINK__ !important; }
[data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] :is(p, span, label) { color: __TEXT__ !important; }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] :is(p, span, div, li, strong, em) {
  color: __MUTED__ !important;
}
[data-testid="stRadio"] label :is(p, span, div) { color: __TEXT__ !important; }
[data-testid="stSpinner"] :is(p, span, div) { color: __TEXT__ !important; }
hr { border-color: __BORDER__ !important; }

/* Inline code and code blocks */
[data-testid="stMarkdownContainer"] code, code {
  background: __CODE_BG__ !important; color: __CODE_TEXT__ !important;
  border: 1px solid __BORDER__; border-radius: 6px; padding: 0.08rem 0.35rem;
}
pre, pre code { background: __CODE_BG__ !important; color: __CODE_TEXT__ !important; }
pre code { border: 0; padding: 0; }

/* ---- Metric cards ---- */
[data-testid="stMetric"] {
  background: __PANEL__ !important; border: 1px solid __BORDER__ !important;
  border-radius: 14px; padding: 14px 16px;
}
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] :is(p, span, div) {
  color: __MUTED__ !important; white-space: normal;
}
[data-testid="stMetricValue"], [data-testid="stMetricValue"] :is(p, span, div) {
  color: __TEXT__ !important; overflow-wrap: anywhere;
}

/* ---- Text inputs, number inputs, selectboxes ---- */
div[data-baseweb="select"] > div, div[data-baseweb="input"], div[data-baseweb="base-input"],
div[data-baseweb="textarea"] {
  background: __PANEL__ !important; border-color: __BORDER_STRONG__ !important; color: __TEXT__ !important;
}
div[data-baseweb="select"] * { color: __TEXT__ !important; }
div[data-baseweb="select"] svg, div[data-baseweb="select"] [data-testid="stIconMaterial"] {
  fill: __ICON__ !important; color: __ICON__ !important;
}
input, textarea { background: transparent !important; color: __TEXT__ !important; -webkit-text-fill-color: __TEXT__ !important; }
input::placeholder, textarea::placeholder { color: __MUTED__ !important; -webkit-text-fill-color: __MUTED__ !important; opacity: 1; }
[data-testid="stNumberInputContainer"] button, button[data-testid="stNumberInputStepUp"],
button[data-testid="stNumberInputStepDown"] {
  background: __PANEL2__ !important; color: __ICON__ !important; border-color: __BORDER_STRONG__ !important;
}
[data-testid="stNumberInputContainer"] button svg { fill: __ICON__ !important; color: __ICON__ !important; }

/* ---- Opened dropdown menus ---- */
div[data-baseweb="popover"], div[data-baseweb="popover"] > div {
  background: __PANEL__ !important; color: __TEXT__ !important;
}
div[data-baseweb="popover"] > div { border: 1px solid __BORDER_STRONG__; border-radius: 10px; }
div[data-baseweb="popover"] :is(ul, li, [role="listbox"], [role="option"], [role="menu"], [role="menuitem"], [data-baseweb="menu"]) {
  background: __PANEL__ !important; color: __TEXT__ !important;
}
div[data-baseweb="popover"] :is(li, [role="option"], [role="menuitem"]) * { color: __TEXT__ !important; }
div[data-baseweb="popover"] :is(li, [role="option"], [role="menuitem"]):hover,
div[data-baseweb="popover"] :is(li, [role="option"])[aria-selected="true"],
div[data-baseweb="popover"] :is(li, [role="option"])[aria-selected="true"]:hover {
  background: __HOVER__ !important;
}
div[data-baseweb="popover"] svg, div[data-baseweb="popover"] [data-testid="stIconMaterial"] {
  fill: __ICON__ !important; color: __ICON__ !important;
}
[data-testid="stTooltipContent"] { background: __PANEL__ !important; color: __TEXT__ !important; border: 1px solid __BORDER__; }
[data-testid="stTooltipContent"] * { color: __TEXT__ !important; }

/* ---- Buttons ---- */
button[data-testid="stBaseButton-secondary"], button[data-testid="stBaseButton-secondaryFormSubmit"],
.stDownloadButton > button, [data-testid="stDownloadButton"] button {
  background: __PANEL__ !important; color: __TEXT__ !important;
  border: 1px solid __BORDER_STRONG__ !important; border-radius: 10px;
}
button[data-testid="stBaseButton-secondary"] :is(p, span, div, svg),
button[data-testid="stBaseButton-secondaryFormSubmit"] :is(p, span, div, svg),
.stDownloadButton > button :is(p, span, div, svg), [data-testid="stDownloadButton"] button :is(p, span, div, svg) {
  color: __TEXT__ !important; fill: currentColor;
}
button[data-testid="stBaseButton-secondary"]:hover, button[data-testid="stBaseButton-secondaryFormSubmit"]:hover,
.stDownloadButton > button:hover, [data-testid="stDownloadButton"] button:hover {
  background: __HOVER__ !important; border-color: __ACCENT__ !important;
}
button[data-testid="stBaseButton-primary"], button[data-testid="stBaseButton-primaryFormSubmit"] {
  background: __BTN_BG__ !important; color: __BTN_TEXT__ !important;
  border: 1px solid __BTN_BG__ !important; border-radius: 10px;
}
button[data-testid="stBaseButton-primary"] :is(p, span, div, svg),
button[data-testid="stBaseButton-primaryFormSubmit"] :is(p, span, div, svg) {
  color: __BTN_TEXT__ !important; fill: currentColor;
}
button[data-testid="stBaseButton-primary"]:hover, button[data-testid="stBaseButton-primaryFormSubmit"]:hover {
  background: __BTN_HOVER__ !important; border-color: __BTN_HOVER__ !important;
}
button:focus-visible { outline: 2px solid __ACCENT__ !important; outline-offset: 2px; }

/* ---- Form & Expander (FIX: force background + text on summary AND inner containers in all focus/open states) ---- */
[data-testid="stForm"] { background: __PANEL2__; border: 1px solid __BORDER__; border-radius: 12px; }
[data-testid="stExpander"],
[data-testid="stExpander"] details,
[data-testid="stExpander"] details[open] {
  background: __PANEL__ !important;
  border: 1px solid __BORDER__ !important;
  border-radius: 12px !important;
}
[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary > div,
[data-testid="stExpander"] summary:focus,
[data-testid="stExpander"] summary:focus > div,
[data-testid="stExpander"] summary:focus-visible,
[data-testid="stExpander"] summary:focus-within,
