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
# -------------------------------------------------------------------------------------
# Root cause of the earlier Light/Dark bugs: Streamlit's own components (canvas tables,
# BaseWeb dropdown menus, inline code, alerts) take their colours from the static theme in
# .streamlit/config.toml, while the in-app toggle only repainted *some* containers. Broad
# rules such as `.stApp p {color}` and `[data-testid="stSidebar"] * {color}` then also
# overrode button labels, icons and menu items.
# Fix: (1) every colour comes from ONE palette; (2) components we can own (alerts, tables)
# are rendered by us, so they cannot disagree with the theme; (3) Streamlit components we
# cannot replace (inputs, dropdown menus, buttons, uploader, expander) are styled with
# narrow, component-specific selectors, including the dropdown *portal* that is rendered
# outside the app container; (4) background AND text are always set together.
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
[data-testid="stHeader"] { background: __BG__ !important; }
[data-testid="stHeader"] :is(button, a, span, svg) { color: __ICON__ !important; fill: currentColor; }
[data-testid="stSidebar"], [data-testid="stSidebar"] > div, [data-testid="stSidebarContent"] {
  background: __SIDEBAR__ !important;
}
[data-testid="stSidebar"] { border-right: 1px solid __BORDER__; }
.block-container { padding-top: 1.5rem; padding-bottom: 2.5rem; max-width: 1500px; }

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

/* Inline code and code blocks (methodology text): background and text set together */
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

/* ---- Text inputs, number inputs, selectboxes (closed state) ---- */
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

/* ---- Opened dropdown menus: rendered in a portal OUTSIDE .stApp, so they need their own rules ---- */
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

/* ---- Buttons (incl. CSV downloads). Label text sits in an inner markdown <p>, so it is targeted explicitly ---- */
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

/* ---- Form, expander ---- */
[data-testid="stForm"] { background: __PANEL2__; border: 1px solid __BORDER__; border-radius: 12px; }
[data-testid="stExpander"] details, [data-testid="stExpander"] details[open] {
  background: __PANEL__ !important; border: 1px solid __BORDER__ !important; border-radius: 12px;
}
/* Header (<summary>): background AND text are set in EVERY state. Clicking leaves the summary focused,
   and Streamlit's own focus/open styling otherwise paints it with the light theme colour once the mouse leaves. */
[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary:focus,
[data-testid="stExpander"] summary:focus-visible,
[data-testid="stExpander"] summary:focus-within,
[data-testid="stExpander"] summary:active,
[data-testid="stExpander"] details[open] > summary,
[data-testid="stExpander"] details[open] > summary:focus,
[data-testid="stExpander"] details[open] > summary:active {
  background: __PANEL__ !important; color: __TEXT__ !important;
  -webkit-tap-highlight-color: transparent; border-radius: 12px;
}
[data-testid="stExpander"] summary:hover, [data-testid="stExpander"] details[open] > summary:hover {
  background: __HOVER__ !important; color: __TEXT__ !important;
}
[data-testid="stExpander"] summary:focus-visible { outline: 2px solid __ACCENT__ !important; outline-offset: -2px; }
[data-testid="stExpander"] summary :is(p, span, div, label) { color: __TEXT__ !important; }
[data-testid="stExpander"] summary :is(svg, [data-testid="stIconMaterial"], [data-testid="stExpanderIcon"]) {
  fill: __ICON__ !important; color: __ICON__ !important;
}
[data-testid="stExpanderDetails"] { background: transparent !important; color: __TEXT__ !important; }

/* ---- Sliders ---- */
[data-testid="stSliderThumbValue"], [data-testid="stTickBarMin"], [data-testid="stTickBarMax"],
[data-testid="stSlider"] [data-testid="stWidgetLabel"] * { color: __TEXT__ !important; }

/* ---- CSV uploader: drop zone, instructions, Browse button, file chips, icons ---- */
[data-testid="stFileUploaderDropzone"] {
  background: __PANEL__ !important; border: 1px dashed __ACCENT__ !important; border-radius: 12px !important;
}
[data-testid="stFileUploaderDropzone"] :is(span, small, p, div, section) { color: __TEXT__ !important; opacity: 1 !important; }
[data-testid="stFileUploaderDropzoneInstructions"] small, [data-testid="stFileUploaderDropzoneInstructions"] span {
  color: __MUTED__ !important;
}
[data-testid="stFileUploaderDropzone"] svg, [data-testid="stFileUploader"] svg { fill: __ICON__ !important; color: __ICON__ !important; }
[data-testid="stFileUploaderFile"] { background: __PANEL__ !important; border: 1px solid __BORDER__ !important; border-radius: 10px; }
[data-testid="stFileUploaderFile"] :is(span, small, p, div) { color: __TEXT__ !important; }

/* ---- Charts ---- */
div[data-testid="stPlotlyChart"] {
  background: __PLOT__ !important; border: 1px solid __BORDER__; border-radius: 14px; padding: 5px;
  max-width: 100%; overflow-x: auto;
}

/* ---- Components rendered by the app itself (callouts, tables) ---- */
.bri-callout {
  border: 1px solid; border-left-width: 4px; border-radius: 10px; padding: 0.75rem 1rem;
  margin: 0.5rem 0 1rem; line-height: 1.5; font-size: 0.95rem; overflow-wrap: anywhere; color: __TEXT__;
}
.bri-info    { background: __INFO_BG__;    border-color: __INFO_BORDER__; }
.bri-success { background: __SUCCESS_BG__; border-color: __SUCCESS_BORDER__; }
.bri-warning { background: __WARNING_BG__; border-color: __WARNING_BORDER__; }
.bri-error   { background: __ERROR_BG__;   border-color: __ERROR_BORDER__; }
.bri-table-wrap {
  overflow: auto; max-width: 100%; border: 1px solid __BORDER__; border-radius: 12px;
  background: __PANEL__; margin-bottom: 1rem;
}
.bri-table { border-collapse: collapse; width: 100%; font-size: 0.9rem; color: __TEXT__; }
.bri-table th {
  position: sticky; top: 0; background: __PANEL2__; color: __TEXT__; text-align: left; font-weight: 600;
  padding: 0.5rem 0.75rem; border-bottom: 1px solid __BORDER_STRONG__; white-space: nowrap;
}
.bri-table td {
  background: __PANEL__; color: __TEXT__; text-align: left; padding: 0.4rem 0.75rem;
  border-bottom: 1px solid __BORDER__; white-space: nowrap;
}
.bri-table tbody tr:nth-child(even) td { background: __PANEL2__; }

/* ---- Responsive layout (the sidebar's own open/collapse behaviour is left to Streamlit) ---- */
@media (max-width: 900px) {
  .block-container { padding-left: 1rem !important; padding-right: 1rem !important; }
}
@media (max-width: 768px) {
  .block-container { padding-top: 1rem !important; }
  [data-testid="stHorizontalBlock"] { flex-wrap: wrap !important; gap: 0.75rem !important; }
  [data-testid="stColumn"], [data-testid="column"] {
    flex: 1 1 100% !important; width: 100% !important; min-width: 100% !important;
  }
  [data-testid="stColumn"]:has([data-testid="stMetric"]) {
    flex: 1 1 calc(50% - 0.75rem) !important; width: calc(50% - 0.75rem) !important;
    min-width: calc(50% - 0.75rem) !important;
  }
  [data-testid="stMetricValue"] { font-size: 1.35rem !important; }
  h1 { font-size: 1.6rem !important; } h2 { font-size: 1.3rem !important; } h3 { font-size: 1.15rem !important; }
}
@media (max-width: 420px) {
  [data-testid="stColumn"]:has([data-testid="stMetric"]) {
    flex: 1 1 100% !important; width: 100% !important; min-width: 100% !important;
  }
}
</style>
"""
for _key, _val in P.items():
    CSS = CSS.replace(f"__{_key.upper()}__", _val)
st.markdown(CSS, unsafe_allow_html=True)


def callout(kind: str, message: str, target=None):
    """Theme-aware message box (info / success / warning / error). Text is HTML-escaped."""
    (target if target is not None else st).markdown(
        f'<div class="bri-callout bri-{kind}" role="note">{html.escape(str(message))}</div>',
        unsafe_allow_html=True)


def chart_layout(fig, height=420):
    """Apply theme colours and a non-overlapping title/legend layout. Traces and data are not modified.

    Earlier, a horizontal legend sat just above the plot at the same height as the title, so ten bank
    names wrapped onto a second row and collided with the title. Now: more than five legend entries are
    listed vertically at the right; fewer entries sit in a horizontal row below the title, with a top
    margin sized for the number of rows the entries will need.
    """
    names = [t.name for t in fig.data if getattr(t, "name", None)]
    has_legend = len(fig.data) > 1 or any(t.showlegend for t in fig.data)
    if has_legend and len(names) > 5:
        legend = dict(orientation="v", yanchor="top", y=1.0, xanchor="left", x=1.01,
                      font=dict(size=13, color=P["text"]), itemsizing="constant", itemwidth=40)
        top = 60
    elif has_legend:
        rows = max(1, -(-sum(len(n) * 8 + 60 for n in names) // 560))  # estimated wrapped rows
        legend = dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
                      font=dict(size=13, color=P["text"]), itemsizing="constant", itemwidth=40)
        top = 60 + 26 * rows
    else:
        legend, top = dict(), 60
    fig.update_layout(
        template="plotly_white" if theme == "Light" else "plotly_dark",
        paper_bgcolor=P["plot"], plot_bgcolor=P["plot"], font=dict(color=P["text"], size=13),
        height=height, margin=dict(l=18, r=18, t=top, b=18),
        title=dict(x=0, xanchor="left", y=0.98, yanchor="top", font=dict(size=17, color=P["text"])),
        legend=legend,
    )
    fig.update_xaxes(gridcolor=P["grid"], zerolinecolor=P["grid"], tickfont=dict(color=P["text"]),
                     title_font=dict(color=P["text"]))
    fig.update_yaxes(gridcolor=P["grid"], zerolinecolor=P["grid"], tickfont=dict(color=P["text"]),
                     title_font=dict(color=P["text"]))
    return fig


@st.cache_data(show_spinner=False)
def default_data():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data",
                        "PSX_Banking_Sector_10_Banks_OHLCV_2025-10_to_2026-10.csv")
    return load_default_data(path)


@st.cache_data(show_spinner=False)
def make_features(data):
    return build_features(data, horizon=21)


def money(v):
    return f"PKR {v:,.0f}"


def _fmt_number(v):
    """Display-only number format; source data and CSV downloads are never altered."""
    if pd.isna(v):
        return ""
    if float(v).is_integer():
        return f"{v:,.0f}"
    return (f"{v:,.6f}" if abs(v) < 1 else f"{v:,.4f}").rstrip("0").rstrip(".")


def show_table(frame, max_height=420):
    """Render a DataFrame as a theme-aware HTML table.

    st.dataframe draws on a canvas with colours taken from the static Streamlit theme, so CSS cannot
    keep it consistent with the in-app Light/Dark toggle (white header/cells in Dark mode). An HTML
    table is styled by the same palette as everything else, scrolls horizontally on small screens,
    and has a sticky header.
    """
    if not isinstance(frame, pd.DataFrame):
        frame = pd.DataFrame(frame)
    shown = frame.copy()
    for col in shown.columns:
        if pd.api.types.is_datetime64_any_dtype(shown[col]):
            shown[col] = shown[col].dt.strftime("%Y-%m-%d")
    formatters = {c: _fmt_number for c in shown.columns
                  if pd.api.types.is_numeric_dtype(shown[c]) and not pd.api.types.is_bool_dtype(shown[c])}
    table_html = shown.to_html(index=False, border=0, classes="bri-table", escape=True,
                               na_rep="", formatters=formatters).replace("\n", "")
    st.markdown(f'<div class="bri-table-wrap" style="max-height:{int(max_height)}px">{table_html}</div>',
                unsafe_allow_html=True)


# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("## Banking Risk Intelligence")
    st.caption("Banking Sector · GCN · Monte Carlo")
    st.selectbox("Display mode", ["Light", "Dark"], key="app_theme")
    st.divider()
    page = st.radio("Navigation", [
        "Overview", "Data & Stock Analysis", "Sector Risk", "GNN Forecast",
        "Monte Carlo Simulation", "Methodology & Downloads"
    ])
    st.divider()
    st.caption("Data source: user-provided PSX historical CSV files")
    st.caption("Forecast horizon: 21 trading sessions")

# ---------- Data source ----------
st.title("Banking Risk Intelligence System")
st.caption("Graph Neural Network volatility forecasting and Monte Carlo portfolio risk analysis")

with st.sidebar:
    st.subheader("Data input")
    st.caption("Choose the bundled sample or upload your own PSX banking CSV files.")
    upload_mode = st.radio("Choose dataset", ["Bundled 10-bank dataset", "Upload CSV file(s)"], index=0)
    uploaded = st.file_uploader("Upload combined CSV or individual bank CSVs",
                                type=["csv"], accept_multiple_files=True,
                                disabled=(upload_mode == "Bundled 10-bank dataset"),
                                help="Required fields: Date, Symbol, Open, High, Low, Close_Adjusted, Volume.")
upload_report = None
try:
    if upload_mode == "Upload CSV file(s)" and uploaded:
        raw, upload_report = load_uploaded_files(uploaded, return_report=True)
        callout("success", f"Loaded {raw['Symbol'].nunique()} companies ({len(raw):,} rows) from uploaded CSVs.",
                st.sidebar)
    else:
        raw = default_data()
        if upload_mode == "Upload CSV file(s)":
            callout("info", "No files uploaded yet. Showing the bundled dataset until you upload CSV files.",
                    st.sidebar)
except Exception as exc:
    callout("error", f"Could not load the selected data: {exc}")
    st.stop()

if upload_report:
    removed = sum(f["removed_missing_or_unparseable"] + f["removed_non_positive_price"]
                  + f["removed_duplicate_symbol_date"] for f in upload_report["files"])
    removed += upload_report["cross_file_duplicates_removed"]
    if removed:
        with st.expander(f"Upload check: {removed} row(s) were removed during validation"):
            for f in upload_report["files"]:
                st.markdown(
                    f"**{f['file']}** — read {f['rows_read']}, kept {f['rows_kept']}; removed "
                    f"{f['removed_missing_or_unparseable']} with missing/unparseable values, "
                    f"{f['removed_non_positive_price']} with non-positive prices, "
                    f"{f['removed_duplicate_symbol_date']} duplicate Symbol+Date rows.")
            if upload_report["cross_file_duplicates_removed"]:
                st.markdown(f"{upload_report['cross_file_duplicates_removed']} duplicate Symbol+Date rows "
                            "across files (the later file's row was kept).")
    else:
        callout("success", "Upload check: every row in the uploaded files was valid and kept.")

validation = validate_dataset(raw)
if validation["companies"] > 10:
    callout("warning", "The instructor's limit is 10 companies per sector. Please upload no more than 10.")
    st.stop()
if validation["companies"] < 2:
    callout("warning", "At least two companies are needed to build a meaningful inter-company graph.")

# Fingerprint of the active dataset: used to discard model/simulation results that belong to a different dataset.
data_key = hashlib.sha1(pd.util.hash_pandas_object(raw, index=False).values.tobytes()).hexdigest()

all_features, labelled = make_features(raw)
symbols = sorted(raw["Symbol"].unique().tolist())
returns_wide = raw.pivot(index="Date", columns="Symbol", values="Close_Adjusted").sort_index().pct_change()
returns_wide = returns_wide.dropna(how="all").reindex(columns=symbols)
log_returns_wide = np.log(raw.pivot(index="Date", columns="Symbol", values="Close_Adjusted").sort_index()).diff()
log_returns_wide = log_returns_wide.dropna(how="all").reindex(columns=symbols)
latest_date = raw["Date"].max()


# ---------- Shared model run ----------
@st.cache_resource(show_spinner=False)
def cached_gcn(data_json: str):
    frame = pd.read_json(io.StringIO(data_json), orient="records")
    frame["Date"] = pd.to_datetime(frame["Date"])
    feat_all, lab = build_features(frame, horizon=21)
    return train_gcn(lab, feat_all)


for _k in ("gcn_result", "gcn_error", "gcn_key", "mc_result"):
    if _k not in st.session_state:
        st.session_state[_k] = None


def ensure_model():
    # Retrain when there is no model yet OR the dataset changed since the stored model was trained.
    if st.session_state.gcn_result is None or st.session_state.gcn_key != data_key:
        with st.spinner("Training PyTorch GCN on the ten-bank graph. First run may take a little time..."):
            try:
                # Keep deterministic serialization for Streamlit resource cache.
                payload = raw.to_json(orient="records", date_format="iso")
                st.session_state.gcn_result = cached_gcn(payload)
                st.session_state.gcn_key = data_key
                st.session_state.gcn_error = None
            except Exception as exc:
                st.session_state.gcn_error = str(exc)
                raise
    return st.session_state.gcn_result


# ---------- Pages ----------
if page == "Overview":
    st.markdown("### Market and dataset overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Banking companies", f"{validation['companies']}")
    c2.metric("Daily observations", f"{validation['rows']:,}")
    c3.metric("First date", validation["start"].strftime("%d %b %Y"))
    c4.metric("Latest date", validation["end"].strftime("%d %b %Y"))
    callout("info", "This application uses historical PSX data supplied with the project. Forecasts are model "
                    "estimates, not guaranteed outcomes or investment recommendations.")
    close_pivot = raw.pivot(index="Date", columns="Symbol", values="Close_Adjusted").sort_index()
    left, right = st.columns([1.5, 1])
    with left:
        fig = go.Figure()
        for sym in symbols:
            series = close_pivot[sym]
            normalized = series / series.dropna().iloc[0] * 100
            fig.add_trace(go.Scatter(x=normalized.index, y=normalized, name=sym, mode="lines"))
        fig.update_layout(title="Bank price performance (first available close = 100)",
                          xaxis_title="Date", yaxis_title="Normalized price")
        st.plotly_chart(chart_layout(fig), use_container_width=True)
    with right:
        latest_prices = raw.sort_values("Date").groupby("Symbol").tail(1)[["Symbol", "Close_Adjusted", "Volume"]]
        latest_prices = latest_prices.sort_values("Symbol")
        st.markdown("#### Latest available observations")
        show_table(latest_prices.rename(columns={"Close_Adjusted": "Adjusted close"}).round(2), max_height=380)
    st.markdown("#### Dataset validation")
    v1, v2, v3 = st.columns(3)
    v1.metric("Missing values", validation["missing"])
    v2.metric("Duplicate bank-date rows", validation["duplicates"])
    v3.metric("Observations per bank", f"{validation['min_observations']}–{validation['max_observations']}")
    st.caption("The bundled one-year sample contains 271 daily observations per bank. If you upload different files, the dates and counts update automatically.")

elif page == "Data & Stock Analysis":
    st.markdown("### Explore individual banking stocks")
    selected = st.selectbox("Select bank", symbols)
    bank = raw[raw["Symbol"] == selected].sort_values("Date")
    a, b, c = st.columns(3)
    last = bank.iloc[-1]
    a.metric("Latest adjusted close", f"PKR {last['Close_Adjusted']:,.2f}")
    b.metric("Latest volume", f"{last['Volume']:,.0f}")
    b2 = bank["Close_Adjusted"].pct_change().std() * np.sqrt(252) * 100
    c.metric("Annualized historical volatility", f"{b2:.2f}%")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=bank["Date"], y=bank["Close_Adjusted"], name="Adjusted close", fill="tozeroy"))
    fig.update_layout(title=f"{selected} adjusted closing-price history", xaxis_title="Date", yaxis_title="PKR")
    st.plotly_chart(chart_layout(fig), use_container_width=True)
    fig2 = go.Figure()
    fig2.add_trace(go.Bar(x=bank["Date"], y=bank["Volume"], name="Volume"))
    fig2.update_layout(title=f"{selected} daily trading volume", xaxis_title="Date", yaxis_title="Shares / reported volume")
    st.plotly_chart(chart_layout(fig2), use_container_width=True)
    st.markdown("#### OHLCV records")
    show_table(bank, max_height=460)
    st.download_button("Download selected bank CSV", bank.to_csv(index=False).encode("utf-8"),
                       file_name=f"{selected}_PSX_OHLCV.csv", mime="text/csv")

elif page == "Sector Risk":
    st.markdown("### Cross-bank risk and relationships")
    risk = all_features.dropna(subset=["Volatility_21D"]).groupby("Symbol").tail(1)
    risk = risk[["Symbol", "Volatility_21D", "Volatility_5D"]].sort_values("Volatility_21D", ascending=False)
    fig = px.bar(risk, x="Symbol", y="Volatility_21D", color="Volatility_21D",
                 title="Latest 21-session annualized historical volatility by bank",
                 labels={"Volatility_21D": "Annualized volatility", "Symbol": "Bank"})
    st.plotly_chart(chart_layout(fig), use_container_width=True)
    corr = log_returns_wide.corr().fillna(0)
    heat = go.Figure(data=go.Heatmap(z=corr.values, x=corr.columns, y=corr.index,
                                     zmin=-1, zmax=1, colorscale="RdBu", reversescale=True,
                                     text=np.round(corr.values, 2), texttemplate="%{text}"))
    heat.update_layout(title="Daily log-return correlation matrix", height=560)
    st.plotly_chart(chart_layout(heat, 560), use_container_width=True)
    show_table(risk.rename(columns={"Volatility_21D": "21D annualized volatility",
                                    "Volatility_5D": "5D annualized volatility"}).round(4))

elif page == "GNN Forecast":
    st.markdown("### PyTorch Graph Convolutional Network (GCN)")
    st.write("Each bank is a node. Correlation-based relationships form graph edges. The GCN combines each bank's own features with information from connected banks to estimate next-21-session annualized volatility.")
    with st.expander("What goes into the GCN?"):
        st.markdown("""
        - **Nodes:** the selected PSX banking companies.
        - **Edges:** absolute correlations between daily log returns, estimated using training data for the backtest.
        - **Node features:** daily log return, 5-session annualized volatility, 21-session annualized volatility and log-volume change.
        - **Target:** realized annualized volatility over the next 21 trading-session returns.
        - **Architecture:** two graph-convolution layers with ReLU and dropout, implemented in PyTorch.
        - **Validation:** chronological test period with a 21-observation purge around split boundaries to reduce forward-target overlap.
        """)
    if st.button("Train / run GCN and generate forecast", type="primary", use_container_width=True):
        st.session_state.gcn_result = None
        st.session_state.gcn_error = None
    try:
        result = ensure_model()
        forecast = forecast_latest(result, all_features)
        m = result["metrics"]
        a, b, c, d = st.columns(4)
        a.metric("Test MAE", f"{m['MAE']:.4f}")
        b.metric("Test RMSE", f"{m['RMSE']:.4f}")
        c.metric("Baseline MAE", f"{m['Baseline_MAE']:.4f}")
        d.metric("Best validation epoch", f"{m['Best_Epoch']}")
        st.caption("MAE and RMSE are in annualized volatility units (decimal scale). Compare GCN errors with the historical-volatility baseline; lower is better.")
        if m["MAE"] >= m["Baseline_MAE"]:
            callout("warning", "On this chronological test sample, the GCN did not outperform the historical-volatility baseline. Treat the forecast cautiously and report this result transparently.")
        else:
            callout("success", "On this chronological test sample, the GCN outperformed the historical-volatility baseline on MAE. This is a backtest result, not a guarantee of future performance.")
        fig = px.bar(forecast.sort_values("Forecast_Annualized_Volatility", ascending=False),
                     x="Symbol", y="Forecast_Annualized_Volatility", color="Forecast_Annualized_Volatility",
                     title="GCN forecast: next 21 trading sessions",
                     labels={"Forecast_Annualized_Volatility": "Annualized volatility"})
        st.plotly_chart(chart_layout(fig), use_container_width=True)
        shown = forecast.copy()
        shown["Forecast_Annualized_Volatility_%"] = shown["Forecast_Annualized_Volatility"] * 100
        shown["Latest_Historical_Volatility_21D_%"] = shown["Latest_Historical_Volatility_21D"] * 100
        show_table(shown[["Symbol", "Forecast_Annualized_Volatility_%", "Latest_Historical_Volatility_21D_%", "Forecast_As_Of"]].round(2))
        st.download_button("Download GCN volatility forecasts", forecast.to_csv(index=False).encode("utf-8"),
                           file_name="PSX_GCN_21D_Volatility_Forecasts.csv", mime="text/csv")
        with st.expander("Backtest: actual vs GCN vs historical baseline"):
            ev = result["evaluation"].reset_index(drop=True).reset_index(names="Test sample")
            ev_long = ev.melt(id_vars="Test sample", var_name="Model", value_name="Annualized volatility")
            fig2 = px.line(ev_long, x="Test sample", y="Annualized volatility", color="Model",
                           title="Out-of-sample volatility comparison")
            st.plotly_chart(chart_layout(fig2), use_container_width=True)
        st.caption(f"Training graph: {len(result['symbols'])} nodes. Train samples: {m['Train_Samples']}; test samples: {m['Test_Samples']}.")
    except Exception as exc:
        callout("error", f"GCN could not run: {exc}")
        callout("info", "Check that every bank has enough consecutive daily observations and valid OHLCV columns.")

elif page == "Monte Carlo Simulation":
    st.markdown("### Monte Carlo banking portfolio risk")
    st.write("This simulation uses GCN volatility forecasts and historical return correlations to generate correlated 21-session portfolio scenarios.")
    try:
        result = ensure_model()
        forecast = forecast_latest(result, all_features)
        with st.form("simulation_form"):
            value = st.number_input("Portfolio value (PKR)", min_value=1000.0, value=1_000_000.0, step=50_000.0)
            confidence = st.select_slider("VaR confidence level", options=[0.90, 0.95, 0.975, 0.99], value=0.95)
            sims = st.select_slider("Number of simulations", options=[5000, 10000, 20000, 30000], value=20000)
            st.markdown("#### Portfolio weights (%)")
            default_weights = {s: 100 / len(symbols) for s in symbols}
            cols = st.columns(2)
            weights = {}
            for i, sym in enumerate(symbols):
                with cols[i % 2]:
                    weights[sym] = st.number_input(sym, min_value=0.0, max_value=100.0,
                                                   value=float(default_weights[sym]), step=1.0, key=f"weight_{sym}")
            run = st.form_submit_button("Run Monte Carlo simulation", type="primary", use_container_width=True)
        if run:
            if sum(weights.values()) <= 0:
                callout("error", "Set at least one positive portfolio weight.")
            else:
                # Historical correlations are calculated from the latest available one-year return panel.
                corr_returns = log_returns_wide.dropna(how="all")
                summary, cumulative, simulations_df = run_monte_carlo(
                    corr_returns, forecast, weights, value, 21, sims, confidence
                )
                # Keep results in session state: clicking a download button reruns the script, and results
                # that only exist inside `if run:` would otherwise disappear.
                st.session_state.mc_result = {
                    "data_key": data_key, "summary": summary, "cumulative": cumulative,
                    "simulations_df": simulations_df, "value": value, "confidence": confidence,
                }
        res = st.session_state.mc_result
        if res and res["data_key"] == data_key:
            summary, cumulative, simulations_df = res["summary"], res["cumulative"], res["simulations_df"]
            value, confidence = res["value"], res["confidence"]
            x1, x2, x3, x4 = st.columns(4)
            x1.metric(f"{confidence:.0%} VaR", money(summary["VaR"]))
            x2.metric(f"{confidence:.0%} CVaR", money(summary["CVaR"]))
            x3.metric("Probability of loss", f"{summary['Probability_of_Loss']:.1%}")
            x4.metric("Median 21D return", f"{summary['Median_Return']:.2%}")
            fig = px.histogram(x=cumulative * 100, nbins=65, title="Simulated 21-session portfolio returns",
                               labels={"x": "21-session portfolio return (%)", "y": "Scenario count"})
            fig.add_vline(x=-summary["VaR"] / value * 100, line_dash="dash",
                          annotation_text=f"VaR loss threshold: {-summary['VaR'] / value:.2%}")
            st.plotly_chart(chart_layout(fig), use_container_width=True)
            summary_df = pd.DataFrame([summary])
            show_table(summary_df, max_height=200)
            st.download_button("Download Monte Carlo scenario results",
                               simulations_df.to_csv(index=False).encode("utf-8"),
                               file_name="PSX_Monte_Carlo_Scenarios.csv", mime="text/csv")
            st.download_button("Download risk summary",
                               summary_df.to_csv(index=False).encode("utf-8"),
                               file_name="PSX_Portfolio_Risk_Summary.csv", mime="text/csv")
    except Exception as exc:
        callout("error", f"Simulation could not run: {exc}")

elif page == "Methodology & Downloads":
    st.markdown("### Project methodology")
    st.markdown("""
    **Research objective:** Estimate next-month volatility for PSX banking stocks using a graph neural network, then assess a banking portfolio's downside risk through Monte Carlo simulation.

    **Data:** Daily OHLCV observations for up to ten companies from one sector. The bundled sample contains ABL, AKBL, BAFL, BAHL, BOP, HBL, MCB, MEBL, NBP and UBL from 1 October 2025 to 30 October 2026.

    **Important data treatment:** The source's closing-price field is named `Close_Adjusted`. It is preserved as such. Returns and volatility are calculated from this adjusted-close series. Open, High and Low are retained as source fields; range-based indicators are not calculated because their adjustment basis may differ.

    **GNN:** Banks are nodes; correlation-weighted relationships are edges. A two-layer PyTorch GCN learns a mapping from node features and graph structure to forward realized volatility.

    **Risk simulation:** Correlated multivariate daily returns are simulated for 21 sessions using GCN volatility forecasts and the historical correlation matrix. VaR is the selected quantile of simulated losses; CVaR is the average loss beyond that VaR threshold.
    """)
    st.markdown("### Current dataset")
    show_table(raw.head(20), max_height=420)
    st.download_button("Download combined OHLCV dataset", raw.to_csv(index=False).encode("utf-8"),
                       file_name="PSX_10_Bank_OHLCV.csv", mime="text/csv")
    st.download_button("Download data validation summary",
                       pd.DataFrame([validation]).drop(columns=["symbols"]).to_csv(index=False).encode("utf-8"),
                       file_name="PSX_Data_Validation.csv", mime="text/csv")
    st.markdown("### Limitations")
    st.caption("This is an academic risk-analysis prototype. It uses a limited historical sample, a simplified correlation graph and a zero-drift Monte Carlo assumption. Forecasts are uncertain and should not be treated as investment advice.")
