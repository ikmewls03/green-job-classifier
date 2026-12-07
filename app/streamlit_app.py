"""
Green Job Classifier — Dark Dashboard Edition
UPM FYP | Ikmal bin Abdul Rahim (214151)
Supervisor: Prof. Dr. Mohd. Fadlee B. A. Rasid
"""

import os, sys, tempfile, pickle, json, zipfile, logging
from dataclasses import dataclass
from typing import Iterable, Sequence
import numpy as np, pandas as pd
import streamlit as st
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import pdfplumber, re, nltk

# Silence non-fatal malformed-font warnings from some eMASCO portal PDFs.
logging.getLogger("pdfminer").setLevel(logging.ERROR)

st.set_page_config(
    page_title="Green Job Classifier | UPM FYP",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════════════
#  DARK DASHBOARD CSS
# ══════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');
@import url('https://fonts.googleapis.com/icon?family=Material+Icons');

* { font-family:'Inter',sans-serif !important; box-sizing:border-box; }

/* ── Hide Streamlit chrome + sidebar collapse button ── */
#MainMenu,footer,header{ visibility:hidden; }
[data-testid="collapsedControl"],
[data-testid="stSidebarCollapseButton"],
button[data-testid="baseButton-headerNoPadding"],
section[data-testid="stSidebar"] > div > button,
button[kind="header"] { display:none !important; }
.block-container{ padding-top:0 !important; padding-left:0 !important;
                  padding-right:0 !important; max-width:100% !important; }

/* ══ GLOBAL DARK BACKGROUND ══ */
html, body, .stApp,
[data-testid="stAppViewContainer"],
[data-testid="stAppViewContainer"] > div {
    background-color: #0D1E13 !important;
    color: #D4EDD9 !important;
}
[data-testid="stVerticalBlock"] { background: transparent !important; }

/* ══ SIDEBAR ══ */
[data-testid="stSidebar"],
[data-testid="stSidebar"] > div {
    background-color: #091510 !important;
    border-right: 1px solid #1A2E1E !important;
}
[data-testid="stSidebar"] * { color: #C8E6CE !important; }

/* sidebar brand */
.sb-brand {
    display: flex; align-items: center; gap: 12px;
    padding: 1.6rem 1.2rem 1.2rem;
    border-bottom: 1px solid #1A2E1E;
    margin-bottom: 0.8rem;
}
.sb-logo {
    width: 42px; height: 42px; border-radius: 10px;
    background: linear-gradient(135deg,#16A34A,#22C55E);
    display:flex; align-items:center; justify-content:center;
    font-size:1.3rem; flex-shrink:0;
    box-shadow: 0 4px 12px rgba(22,163,74,0.4);
}
.sb-name { font-size:1.0rem; font-weight:800; color:#F0FDF4 !important; }
.sb-sub  { font-size:0.68rem; color:#4A7A55 !important; margin-top:1px; }

/* ══ SIDEBAR SECTION CARDS ══════════════════════════════════
   Each section uses: .sb-card-hdr  (top of box)
                      Streamlit widget(s) render here
                      .sb-card-ftr  (bottom of box)
   ══════════════════════════════════════════════════════════ */
.sb-card-hdr {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 10px 14px 9px;
    margin: 10px 6px 0;
    background: rgba(22,163,74,0.09);
    border: 1px solid #1E3D28;
    border-bottom: 2px solid #22C55E;
    border-radius: 12px 12px 0 0;
}
.sb-card-icon { font-size: 1.1rem; line-height: 1; }
.sb-card-title {
    font-size: 0.92rem !important;
    font-weight: 700 !important;
    color: #F0FDF4 !important;
    text-transform: none !important;
    letter-spacing: 0 !important;
}
.sb-card-ftr {
    height: 8px;
    margin: 0 6px 4px;
    background: #0A1810;
    border: 1px solid #1E3D28;
    border-top: none;
    border-radius: 0 0 12px 12px;
}
/* Side border on Streamlit elements that sit inside a section card.
   Works by applying left/right border to the .element-container wrappers
   that follow a .sb-card-hdr and precede a .sb-card-ftr — achieved by
   giving the sidebar block a distinct background and framing the widgets
   with a left/right border drawn on the inner content area. */
[data-testid="stSidebar"] [data-testid="stFileUploader"] {
    border-left: 1px solid #1E3D28 !important;
    border-right: 1px solid #1E3D28 !important;
    margin: 0 6px !important;
    padding: 6px 8px !important;
    background: #0A1810 !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] {
    border-left: 1px solid #1E3D28 !important;
    border-right: 1px solid #1E3D28 !important;
    margin: 0 6px !important;
    padding: 4px 10px !important;
    background: #0A1810 !important;
}
[data-testid="stSidebar"] [data-testid="stCheckbox"] {
    border-left: 1px solid #1E3D28 !important;
    border-right: 1px solid #1E3D28 !important;
    margin: 0 6px !important;
    padding: 3px 10px !important;
    background: #0A1810 !important;
}
[data-testid="stSidebar"] [data-testid="stSlider"] {
    border-left: 1px solid #1E3D28 !important;
    border-right: 1px solid #1E3D28 !important;
    margin: 0 6px !important;
    padding: 4px 10px 6px !important;
    background: #0A1810 !important;
}
/* Keep info-card inside upload section visually flush */
[data-testid="stSidebar"] .info-card {
    margin: 0 6px !important;
    border-radius: 0 !important;
    border-left: 1px solid #1E3D28 !important;
    border-right: 1px solid #1E3D28 !important;
}
.sb-stat-row {
    display:flex; justify-content:space-between;
    padding: 0.6rem 1.2rem;
    border-top: 1px solid #1A2E1E;
    margin-top: 0.8rem;
}
.sb-stat-item { text-align:center; }
.sb-stat-val  { font-size:1.0rem; font-weight:800; color:#22C55E !important;
                display:block; line-height:1.1; }
.sb-stat-lbl  { font-size:0.6rem; color:#4A7A55 !important;
                text-transform:uppercase; letter-spacing:0.06em; }

/* ══ TOP BAR ══ */
.topbar {
    background: #091510;
    border-bottom: 1px solid #1A2E1E;
    padding: 1rem 2rem;
    display:flex; align-items:center; justify-content:space-between;
    margin-bottom: 1.6rem;
}
.topbar-title { font-size:2.0rem; font-weight:900; color:#F0FDF4 !important;
                letter-spacing:-0.02em; line-height:1.1; }
.topbar-title .hl { color:#22C55E !important; }
.topbar-pills { display:flex; gap:8px; flex-wrap:wrap; }
.topbar-pill {
    background: rgba(34,197,94,0.12); border:1px solid rgba(34,197,94,0.25);
    color:#86EFAC !important; font-size:0.68rem; font-weight:600;
    padding:3px 10px; border-radius:20px;
}

/* ══ DASHBOARD METRIC CARDS (TOP ROW) ══ */
.dash-cards { display:grid; grid-template-columns:repeat(4,minmax(0,1fr));
              gap:12px; margin-bottom:1.6rem; }
.dash-card {
    background: #112118;
    border: 1px solid #1A2E1E;
    border-radius: 12px;
    padding: 1.1rem 1.3rem;
    position:relative; overflow:hidden;
    transition: transform 0.2s, box-shadow 0.2s;
    cursor: default;
}
.dash-card:hover { transform:translateY(-2px); box-shadow:0 8px 24px rgba(0,0,0,0.4); }
.dash-card::before {
    content:''; position:absolute; top:0; left:0; right:0; height:3px;
    border-radius:12px 12px 0 0;
}
.dc-env::before  { background:linear-gradient(90deg,#22C55E,#4ADE80); }
.dc-gov::before  { background:linear-gradient(90deg,#F59E0B,#FCD34D); }
.dc-none::before { background:linear-gradient(90deg,#6B7280,#9CA3AF); }
.dc-total::before{ background:linear-gradient(90deg,#22D3EE,#67E8F9); }

.dash-card-icon { font-size:1.4rem; margin-bottom:0.5rem; display:block; }
.dash-card-val  { font-size:2.2rem; font-weight:900; display:block;
                  line-height:1; letter-spacing:-0.02em; }
.dc-env  .dash-card-val  { color:#22C55E !important; }
.dc-gov  .dash-card-val  { color:#F59E0B !important; }
.dc-none .dash-card-val  { color:#6B7280 !important; }
.dc-total .dash-card-val { color:#22D3EE !important; }
.dash-card-lbl { font-size:0.72rem; font-weight:600; text-transform:uppercase;
                 letter-spacing:0.08em; margin-top:4px; display:block;
                 color:#4A7A55 !important; }
.dash-card-sub { font-size:0.7rem; color:#3A5A40 !important;
                 margin-top:6px; display:block; }

/* ══ VERDICT BANNERS ══ */
.verdict-green {
    background: linear-gradient(135deg,#052E16,#14532D,#166534);
    border: 1px solid #22C55E;
    border-radius:14px; padding:1.6rem 2rem; text-align:center;
    margin:1.2rem 0; box-shadow:0 0 30px rgba(34,197,94,0.15);
}
.verdict-none {
    background: linear-gradient(135deg,#1C0A0A,#450A0A,#7F1D1D);
    border: 1px solid #EF4444;
    border-radius:14px; padding:1.6rem 2rem; text-align:center;
    margin:1.2rem 0; box-shadow:0 0 20px rgba(239,68,68,0.1);
}
.verdict-label { font-size:2rem; font-weight:900; color:#F0FDF4 !important;
                 letter-spacing:0.05em; display:block; }
.verdict-sub   { font-size:0.87rem; color:rgba(240,253,244,0.65) !important;
                 margin-top:0.4rem; display:block; }
.verdict-icon  { font-size:2.4rem; display:block; margin-bottom:0.4rem; }

/* ══ DARK SECTION HEADERS ══ */
.sec-header {
    font-size:0.73rem; font-weight:700; color:#3A6B45 !important;
    text-transform:uppercase; letter-spacing:0.1em;
    margin:1.4rem 0 0.7rem;
    display:flex; align-items:center; gap:8px;
}
.sec-header::after {
    content:''; flex:1; height:1px;
    background:linear-gradient(90deg,#1A2E1E,transparent);
}

/* ══ DARK SENTENCE TABLE ══ */
.sent-table { width:100%; border-collapse:collapse; margin-top:0.5rem; }
.sent-table th {
    text-align:left; font-size:0.66rem; font-weight:700;
    color:#3A6B45 !important; text-transform:uppercase; letter-spacing:0.08em;
    padding:8px 12px; border-bottom:1px solid #1A2E1E;
    background:#091510;
}
.sent-table td {
    padding:9px 12px; border-bottom:1px solid #132018;
    font-size:0.83rem; color:#C8E6CE !important; vertical-align:top;
    word-break: break-word; max-width: 600px;
}
.sent-table tr:hover td { background:#0F2318; }

/* ══ LABEL BADGES (dark) ══ */
.badge { display:inline-block; padding:2px 10px; border-radius:20px;
         font-size:0.68rem; font-weight:700; letter-spacing:0.05em; }
.badge-ENV  { background:rgba(34,197,94,0.15);  color:#4ADE80 !important;
              border:1px solid rgba(34,197,94,0.3); }
.badge-GOV  { background:rgba(245,158,11,0.15); color:#FCD34D !important;
              border:1px solid rgba(245,158,11,0.3); }
.badge-NONE { background:rgba(107,114,128,0.15);color:#9CA3AF !important;
              border:1px solid rgba(107,114,128,0.3); }

/* ══ CONF BAR ══ */
.conf-bar-bg   { height:4px; background:#1A2E1E; border-radius:2px; margin-top:4px; }
.conf-bar-fill { height:4px; border-radius:2px; }

/* ══ INFO / WARN CARDS (dark) ══ */
.info-card {
    background:#0A2018; border:1px solid #1A3A24;
    border-left:3px solid #22C55E;
    border-radius:0 10px 10px 0; padding:0.8rem 1rem;
    margin:0.5rem 0; font-size:0.86rem; color:#86EFAC !important;
}
.warn-card {
    background:#1C0A0A; border:1px solid #3B0A0A;
    border-left:3px solid #EF4444;
    border-radius:0 10px 10px 0; padding:0.8rem 1rem;
    margin:0.5rem 0; font-size:0.86rem; color:#FCA5A5 !important;
}

/* ══ DOCUMENT HEADERS ══ */
.doc-header {
    background: linear-gradient(135deg,#091510,#0F2318,#112A1E);
    border: 1px solid #1A2E1E; border-radius:12px;
    padding:1.2rem 1.6rem; margin-bottom:1.2rem;
}
.doc-title { font-size:1.35rem; font-weight:800; color:#F0FDF4 !important; }
.doc-sub   { font-size:0.78rem; color:#4A7A55 !important; margin-top:4px; }

/* ══ CU CARDS ══ */
.cu-card {
    border:1px solid #1A2E1E; border-radius:12px;
    margin-bottom:0.8rem; overflow:hidden;
    background:#0D1A11;
}
.cu-header {
    display:flex; align-items:center; gap:12px;
    padding:0.75rem 1rem; background:#091510;
    border-bottom:1px solid #1A2E1E;
}
.cu-code  { font-size:0.68rem; font-family:monospace; color:#22C55E !important;
            background:rgba(34,197,94,0.1); padding:2px 8px;
            border-radius:5px; white-space:nowrap; font-weight:600; }
.cu-title { font-size:0.92rem; font-weight:700; color:#C8E6CE !important; flex:1; }
.cu-verdict-green { background:rgba(34,197,94,0.15); color:#4ADE80 !important;
                    font-size:0.73rem; font-weight:700; padding:3px 10px;
                    border-radius:20px; border:1px solid rgba(34,197,94,0.3); }
.cu-verdict-none  { background:rgba(239,68,68,0.12); color:#FCA5A5 !important;
                    font-size:0.73rem; font-weight:700; padding:3px 10px;
                    border-radius:20px; border:1px solid rgba(239,68,68,0.25); }
.cu-body { padding:0.8rem 1rem; }

/* ══ NOSS SUMMARY CARDS ══ */
.noss-sum-card {
    background:#112118; border:1px solid #1A2E1E;
    border-radius:10px; padding:0.65rem 1rem;
    text-align:center; min-width:72px;
}
.noss-sum-val { font-size:1.5rem; font-weight:800; display:block; line-height:1.1; }
.noss-sum-lbl { font-size:0.62rem; font-weight:700; text-transform:uppercase;
                letter-spacing:0.07em; color:#3A5A40 !important; display:block; margin-top:2px; }

/* ══ HOW-IT-WORKS ══ */
.step-row { display:flex; gap:10px; align-items:flex-start; margin:0.45rem 0; }
.step-num {
    background:linear-gradient(135deg,#14532D,#166534);
    color:#F0FDF4 !important; width:24px; height:24px; border-radius:50%;
    display:flex; align-items:center; justify-content:center;
    font-size:0.68rem; font-weight:800; flex-shrink:0;
    box-shadow:0 2px 6px rgba(22,101,52,0.4);
}
.step-text { font-size:0.83rem; color:#86EFAC !important; line-height:1.5; }

/* ══ PLACEHOLDER ══ */
.placeholder {
    background:#091510; border:2px dashed #1A2E1E;
    border-radius:16px; padding:4rem 2rem;
    text-align:center; margin-top:0.5rem;
}
.placeholder-icon { font-size:3rem; margin-bottom:1rem; display:block; }
.placeholder-title { font-size:1rem; font-weight:600; color:#C8E6CE !important;
                     margin-bottom:0.5rem; }
.placeholder-sub   { font-size:0.85rem; color:#3A5A40 !important; }

/* ══ FOOTER ══ */
.footer {
    text-align:center; color:#2A4A2F !important;
    font-size:0.7rem; padding:1.5rem 0 1rem;
    border-top:1px solid #1A2E1E; margin-top:2.5rem;
}

/* ══════════════════════════════════════════════════
   STREAMLIT WIDGET OVERRIDES — dark theme
   ══════════════════════════════════════════════════ */

/* Universal dark text reset for widgets */
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] div { color:#C8E6CE !important; }

/* Widget section labels */
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] {
    color:#3A6B45 !important; font-weight:700 !important;
    font-size:0.68rem !important; text-transform:uppercase !important;
    letter-spacing:0.1em !important;
}

/* Radio options */
[data-testid="stSidebar"] [data-testid="stRadio"] label {
    background:#112118 !important; border:1px solid #1A2E1E !important;
    border-radius:8px !important; padding:5px 12px !important;
    color:#C8E6CE !important; transition:all 0.15s !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    border-color:#22C55E !important; background:#0F2318 !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
    border-color:#22C55E !important; background:rgba(34,197,94,0.12) !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label p,
[data-testid="stSidebar"] [data-testid="stRadio"] label span {
    color:#C8E6CE !important; font-size:0.84rem !important;
    text-transform:none !important; letter-spacing:normal !important;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) p {
    color:#4ADE80 !important; font-weight:600 !important;
}

/* Checkboxes */
[data-testid="stSidebar"] [data-testid="stCheckbox"] p,
[data-testid="stSidebar"] [data-testid="stCheckbox"] span {
    color:#C8E6CE !important; font-size:0.84rem !important;
    text-transform:none !important; letter-spacing:normal !important;
}
[data-testid="stSidebar"] input[type="checkbox"] { accent-color:#22C55E !important; }

/* Slider */
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
    color:#3A6B45 !important; font-weight:700 !important;
    font-size:0.68rem !important; text-transform:uppercase !important;
    letter-spacing:0.1em !important;
}
/* Slider thumb value label */
[data-testid="stSidebar"] [data-testid="stThumbValue"] {
    color:#22C55E !important; font-weight:700 !important; }
/* Slider tick labels */
[data-testid="stSidebar"] [data-testid="stTickBarMin"],
[data-testid="stSidebar"] [data-testid="stTickBarMax"] {
    color:#4A7A55 !important; }
/* Slider track — full background */
[data-testid="stSidebar"] [data-baseweb="slider"] > div > div:first-child {
    background:#1A2E1E !important; }
/* Slider track — filled portion (multiple selectors for Streamlit versions) */
[data-testid="stSidebar"] [data-baseweb="slider"] [role="progressbar"],
[data-testid="stSidebar"] [data-baseweb="slider"] div[data-testid="stSliderTrack"] > div:nth-child(2),
[data-testid="stSidebar"] [data-baseweb="slider"] div[style*="background"] {
    background-color:#22C55E !important; background:#22C55E !important; }
/* Slider thumb knob */
[data-testid="stSidebar"] [data-baseweb="slider"] [role="slider"] {
    background-color:#22C55E !important; border-color:#22C55E !important;
    box-shadow:0 0 0 3px rgba(34,197,94,0.25) !important; }
/* Override Streamlit's primary color var for slider fill */
[data-testid="stSidebar"] { --primary-color: #22C55E !important; }

/* ANALYSE BUTTON */
[data-testid="stSidebar"] div[data-testid="stButton"] button {
    background:linear-gradient(135deg,#14532D,#22C55E) !important;
    color:#FFFFFF !important; border:none !important;
    border-radius:10px !important; font-weight:800 !important;
    font-size:0.93rem !important; width:100% !important;
    padding:0.65rem 1rem !important;
    box-shadow:0 4px 16px rgba(34,197,94,0.35) !important;
    transition:all 0.2s !important;
}
[data-testid="stSidebar"] div[data-testid="stButton"] button:hover {
    background:linear-gradient(135deg,#166534,#4ADE80) !important;
    box-shadow:0 6px 24px rgba(34,197,94,0.5) !important;
    transform:translateY(-1px) !important;
}
[data-testid="stSidebar"] div[data-testid="stButton"] button p {
    color:#FFFFFF !important; font-weight:800 !important; }

/* File uploader base styling */
[data-testid="stSidebar"] div[data-testid="stFileUploader"] section {
    background:#0A1810 !important; border:2px dashed #1A3D24 !important;
    border-radius:8px !important; }
[data-testid="stSidebar"] div[data-testid="stFileUploader"] section * {
    color:#4A7A55 !important; }
[data-testid="stSidebar"] div[data-testid="stFileUploader"] section:hover {
    border-color:#22C55E !important; }
div[data-testid="stDownloadButton"] button {
    background:rgba(34,197,94,0.1) !important; color:#4ADE80 !important;
    border:1px solid rgba(34,197,94,0.3) !important;
    border-radius:8px !important; font-weight:600 !important; }
div[data-testid="stDownloadButton"] button:hover {
    background:rgba(34,197,94,0.2) !important; }
div[data-testid="stDownloadButton"] button p { color:#4ADE80 !important; }

/* Fix upload button "uploadupload" text duplication.
   The file uploader button shows its SVG icon label + button text both as text.
   Force single visible text by collapsing the icon span to zero width. */
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button svg,
[data-testid="stFileUploaderDropzone"] button svg { display:none !important; }
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button span,
[data-testid="stFileUploaderDropzone"] button span {
    font-size:0.8rem !important; color:#4A7A55 !important; }

/* Expander — fix "arrow" text leaking from toggle icon.
   The toggle icon SVG has an accessible title that renders as visible text
   in some environments. Solution: zero out the icon container, add our own
   indicator via ::after on the summary. */
div[data-testid="stExpander"] details {
    background:#0D1A11 !important; border:1px solid #1A2E1E !important;
    border-radius:10px !important; }
div[data-testid="stExpander"] summary {
    color:#86EFAC !important; font-weight:600 !important;
    display:flex !important; align-items:center !important;
    gap:8px !important; padding:0.75rem 1rem !important;
    position: relative !important;
    overflow: hidden !important; }
div[data-testid="stExpander"] summary:hover { background:#091510 !important; }
div[data-testid="stExpander"] details * { color:#C8E6CE !important; }

/* Completely suppress the toggle icon and its text */
div[data-testid="stExpander"] summary [data-testid="stExpanderToggleIcon"] {
    position: absolute !important;
    right: 12px !important;
    top: 50% !important;
    transform: translateY(-50%) !important;
    width: 14px !important;
    height: 14px !important;
    overflow: hidden !important;
    font-size: 0 !important;
    color: transparent !important;
}
div[data-testid="stExpander"] summary [data-testid="stExpanderToggleIcon"] svg,
div[data-testid="stExpander"] summary [data-testid="stExpanderToggleIcon"] *,
div[data-testid="stExpander"] summary span.material-icons,
div[data-testid="stExpander"] summary > div > span:first-child:not([class]),
div[data-testid="stExpander"] summary svg { display:none !important; }

/* Custom collapse/expand indicator replacing the leaked "arrow" text */
div[data-testid="stExpander"] summary [data-testid="stExpanderToggleIcon"]::after {
    content: '▶' !important;
    font-size: 0.55rem !important;
    color: #22C55E !important;
    display: block !important;
    position: absolute !important;
    top: 50% !important;
    left: 50% !important;
    transform: translate(-50%,-50%) !important;
}
div[data-testid="stExpander"][open] summary [data-testid="stExpanderToggleIcon"]::after {
    content: '▼' !important;
}

/* Expander title text */
div[data-testid="stExpander"] summary p,
div[data-testid="stExpander"] summary > div > p {
    color:#86EFAC !important; font-weight:600 !important;
    margin:0 !important; padding:0 !important;
    font-size:0.88rem !important; }

/* Spinner */
div[data-testid="stSpinner"] p { color:#22C55E !important; }

/* Main area markdown */
[data-testid="stAppViewContainer"] [data-testid="stMarkdownContainer"] p { color:#C8E6CE; }
</style>
""", unsafe_allow_html=True)

# ── Constants ──────────────────────────────────────────────────────────────────
LABEL_COLORS = {
    "ENV":  "#16a34a",
    "GOV":  "#d97706",
    "NONE": "#9ca3af",
}
LABEL_FULL = {
    "ENV":  "Environmental",
    "GOV":  "Governance",
    "NONE": "No ESG Signal",
}

# Paths — adjust if needed
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR  = os.path.dirname(BASE_DIR)
MODEL_DIR   = os.path.join(PARENT_DIR, "models")
MODEL_PATH  = os.path.join(MODEL_DIR, "best_model_best_gov_tf215.keras")
TOK_PATH    = os.path.join(MODEL_DIR, "tokenizer.pkl")
ENC_PATH    = os.path.join(MODEL_DIR, "label_encoder.pkl")
MAX_LEN     = 100
ENV_CONF_THRESHOLD = 0.50   # Final evaluated verdict threshold
ENV_MIN_COUNT      = 2      # GREEN requires at least two qualifying ENV sentences


# ── Load model (cached) ────────────────────────────────────────────────────────
# TensorFlow is imported INSIDE this function — never at module level.
# Module-level TF imports crash Streamlit silently (blank page).
# The custom attention class is defined here too, then registered via
# Keras needs matching class name in custom_objects to load the model.
@st.cache_resource(show_spinner=False)
def load_model_artifacts():
    try:
        import tensorflow as tf
        import tensorflow.keras.backend as K
        from tensorflow import keras

        # Exact replica of AttentionLayer from 06_train.py.
        # No decorator — custom_objects dict is all Keras needs.
        # Weight names must match: 'att_weight' and 'att_bias'.
        # call() returns a SINGLE tensor (not a tuple).
        class AttentionLayer(keras.layers.Layer):
            def __init__(self, **kwargs):
                super(AttentionLayer, self).__init__(**kwargs)

            def build(self, input_shape):
                self.W = self.add_weight(
                    name='att_weight',
                    shape=(input_shape[-1], 1),
                    initializer='glorot_uniform',
                    trainable=True
                )
                self.b = self.add_weight(
                    name='att_bias',
                    shape=(input_shape[1], 1),
                    initializer='zeros',
                    trainable=True
                )
                super(AttentionLayer, self).build(input_shape)

            def call(self, x):
                e = K.tanh(K.dot(x, self.W) + self.b)
                a = K.softmax(e, axis=1)
                output = x * a
                return K.sum(output, axis=1)

            def compute_output_shape(self, input_shape):
                return (input_shape[0], input_shape[-1])

            def get_config(self):
                return super(AttentionLayer, self).get_config()

        # compile=False skips loss/optimizer deserialization.
        # The app only calls model.predict() — no compile config needed.
        # Without this, Keras crashes trying to find 'focal_loss_g2.0_a0.25'.
        model = keras.models.load_model(
            MODEL_PATH,
            custom_objects={"AttentionLayer": AttentionLayer},
            compile=False
        )
        with open(TOK_PATH, "rb") as f:
            tokenizer = pickle.load(f)
        with open(ENC_PATH, "rb") as f:
            label_enc = pickle.load(f)
        return model, tokenizer, label_enc, None
    except Exception as e:
        return None, None, None, str(e)



# ── Text extraction helpers ───────────────────────────────────────────────────
_NOISE_PAT = [
    r'this new version of the portal', r'old\s*version',
    r'search masco code or job title', r'major group',
    r'sub-major group', r'minor group', r'unit group',
    r'compare\s*\+?', r'kementerian sumber manusia', r'bahagian dasar',
    r'hrdc?orp|jpk', r'masco\s*code\s*:', r'^\s*tvet\s*$',
    r'^\s*stem\s*$', r'^\s*green\s*$', r'^\s*gig\s*$',
    r'alternative titles', r'^\s*\d{4,}\s*$',
]

def _is_noise(line):
    ll = line.lower().strip()
    for p in _NOISE_PAT:
        if re.search(p, ll):
            return True
    return len(ll.split()) < 4


# ── eMASCO ────────────────────────────────────────────────────────────────────
# New eMASCO portal exports use a multi-page, two-column layout. The useful
# description/tasks content is in the main left column; the related-job sidebar
# on the right is excluded before sentence segmentation.
MAIN_COLUMN_RATIO = 0.76

_EMASCO_SECTION_HEADERS = {
    "TASKS", "MSIC", "NOSS", "NEC", "SKILLS", "KEMAHIRAN",
    "ADDITIONAL INFO", "QUALIFICATION", "RELATED COURSES",
    "OUR ADDRESS", "CONTACT US", "RESOURCES", "FOLLOW US",
}
_EMASCO_STOP_AFTER_TASKS = {
    "MSIC", "NOSS", "NEC", "SKILLS", "KEMAHIRAN",
    "ADDITIONAL INFO", "QUALIFICATION", "RELATED COURSES",
    "OUR ADDRESS", "CONTACT US", "RESOURCES", "FOLLOW US",
}
_EMASCO_PORTAL_NOISE_PATTERNS = [
    r"^this new version of the portal", r"^old version$",
    r"^introduction(?:\s+index.*)?$", r"^index$", r"^job directory$",
    r"^publication$", r"^statistics$", r"^agency login$", r"^bm\s+en$",
    r"^search masco code or job title$",
    r"^major group(?: structure job category.*)?$", r"^sub-major group$",
    r"^minor group$", r"^unit group$", r"^minor unit group$",
    r"^structure$", r"^job category$", r"^starting basic salary.*$",
    r"^skill level$", r"^compare\s*\+?$", r"^claimable course$",
    r"^e-latih online course$", r"^madani tvet course$",
    r"^suggestion\s*/\s*feedback$", r"^enquiry$", r"^related sites$",
    r"^frequently asked question$", r"^sitemap$",
    r"^terms\s*&\s*conditions$", r"^©\s*\d{4}.*all rights reserved.*$",
]
_EMASCO_PORTAL_NOISE_RE = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in _EMASCO_PORTAL_NOISE_PATTERNS
]
_EMASCO_BADGE_RE = re.compile(
    r"^(?:(?:STEM|TVET|GREEN|GIG|\d{1,4})\s*)+$", re.IGNORECASE
)
_EMASCO_CODE_RE = re.compile(
    r"\bMASCO\s*CODE\s*[:\-]?\s*(\d{4}-\d{2})\b", re.IGNORECASE
)
_EMASCO_RELATED_JOB_CODE_RE = re.compile(r"^\s*\d{4}-\d{2}(?:\s+.+)?\s*$")
_EMASCO_GROUP_NUMBER_RE = re.compile(r"^\s*\d{1,4}\s*$")
_EMASCO_WS_RE = re.compile(r"\s+")
_EMASCO_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.;:!?])")
_EMASCO_TITLE_RE = re.compile(
    r"^[A-Z][A-Z0-9 /&()'\-]{2,}\b"
    r"(?:MANAGER|ENGINEER|TECHNICIAN|OFFICER|SPECIALIST|SCIENTIST|ANALYST|"
    r"SUPERVISOR|DIRECTOR|CONSULTANT|OPERATOR|WORKER|PROFESSIONAL)$"
)
_EMASCO_DESCRIPTION_PREFIXES = (
    "the role ", "their role ", "this role ", "it also ",
    "the manager's role ", "the manager’s role ", "the job ",
)


@dataclass(frozen=True)
class EmascoSentence:
    section: str
    sentence: str


def _emasco_clean_line(line):
    line = str(line).replace("\u00a0", " ").replace("\ufeff", " ")
    # Remove isolated portal layout marker "1" without damaging MASCO codes,
    # ISO numbers, years, percentages, or sentence content.
    line = re.sub(r"(?<!\d)\b1\b(?!\d)", " ", line)
    line = _EMASCO_WS_RE.sub(" ", line).strip()
    line = _EMASCO_SPACE_BEFORE_PUNCT_RE.sub(r"\1", line)
    return line


def _emasco_strip_layout_numbers(line):
    return re.sub(
        r"(?:\s+\d{1,4})+$", "", _emasco_clean_line(line)
    ).strip()


def _emasco_header_name(line):
    upper = _emasco_clean_line(line).upper().rstrip(":")
    if upper in _EMASCO_SECTION_HEADERS:
        return upper
    tokens = set(upper.split())
    if tokens and tokens.issubset({"MSIC", "NOSS", "NEC"}):
        return "MSIC"
    return None


def _emasco_is_portal_noise(line):
    cleaned = _emasco_clean_line(line)
    if not cleaned:
        return True
    if _EMASCO_BADGE_RE.fullmatch(cleaned):
        return True
    if _EMASCO_RELATED_JOB_CODE_RE.fullmatch(cleaned):
        return True
    if _EMASCO_GROUP_NUMBER_RE.fullmatch(cleaned):
        return True
    return any(pattern.search(cleaned) for pattern in _EMASCO_PORTAL_NOISE_RE)


def _emasco_looks_like_short_sidebar_job(line, main_title):
    cleaned = _emasco_clean_line(line)
    if not cleaned or cleaned.upper() == main_title.upper():
        return False
    # Keep the first description sentence, which usually begins with the full
    # occupation title, e.g. "Agricultural Manager directs ...".
    if cleaned.lower().startswith(main_title.lower() + " "):
        return False
    return len(cleaned.split()) <= 6 and bool(re.search(
        r"\b(?:Manager|Engineer|Officer|Technician|Supervisor|Director|"
        r"Specialist|Analyst|Consultant)\b",
        cleaned,
        re.IGNORECASE,
    ))


def _emasco_extract_main_column_text(page):
    try:
        cropped = page.crop((0, 0, float(page.width) * MAIN_COLUMN_RATIO, float(page.height)))
        text = cropped.extract_text(x_tolerance=2, y_tolerance=3)
        if text:
            return text
    except Exception:
        pass
    try:
        return page.extract_text(x_tolerance=2, y_tolerance=3) or ""
    except Exception:
        return ""


def _emasco_read_pages(pdf_path):
    """Read normal PDFs and ZIP-wrapped eMASCO portal exports."""
    try:
        with open(pdf_path, "rb") as file_obj:
            magic = file_obj.read(4)
    except OSError:
        return []

    if magic == b"%PDF":
        try:
            with pdfplumber.open(pdf_path) as pdf:
                return [_emasco_extract_main_column_text(page) for page in pdf.pages]
        except Exception:
            return []

    if magic[:2] == b"PK":
        try:
            with zipfile.ZipFile(pdf_path) as archive:
                names = set(archive.namelist())
                if "manifest.json" in names:
                    manifest = json.loads(
                        archive.read("manifest.json").decode("utf-8", errors="ignore")
                    )
                    pages = []
                    for page in manifest.get("pages", []):
                        text_path = page.get("text", {}).get("path")
                        if text_path and text_path in names:
                            pages.append(
                                archive.read(text_path).decode("utf-8", errors="ignore")
                            )
                    if pages:
                        return pages

                text_names = sorted(
                    (name for name in names if re.fullmatch(r"\d+\.txt", name)),
                    key=lambda name: int(name.split(".")[0]),
                )
                return [
                    archive.read(name).decode("utf-8", errors="ignore")
                    for name in text_names
                ]
        except Exception:
            return []

    return []


def _emasco_extract_code_from_pages(pages):
    for page in pages[:3]:
        match = _EMASCO_CODE_RE.search(page or "")
        if match:
            return match.group(1)
    return "UNKNOWN"


def _emasco_title_candidates(lines):
    candidates = []
    for index, raw in enumerate(lines):
        line = _emasco_strip_layout_numbers(raw)
        if not line or _emasco_is_portal_noise(line) or _emasco_header_name(line):
            continue
        if _EMASCO_TITLE_RE.fullmatch(line):
            candidates.append((index, line))
    return candidates


def _emasco_extract_title_from_pages(pages, fallback_name=""):
    if pages:
        lines = [_emasco_clean_line(line) for line in pages[0].splitlines()]
        candidates = _emasco_title_candidates(lines)
        if candidates:
            code_index = next(
                (i for i, line in enumerate(lines) if _EMASCO_CODE_RE.search(line)),
                -1,
            )
            after_code = [item for item in candidates if item[0] > code_index]
            _, title = (after_code or candidates)[-1]
            return title.title()

    base = os.path.splitext(os.path.basename(fallback_name))[0]
    base = re.sub(r"^\(?eMASCO\)?[_\s-]*", "", base, flags=re.IGNORECASE)
    return base.replace("_", " ").strip().title() or "eMASCO Profile"


def _emasco_split_sentences(text):
    cleaned = _emasco_clean_line(text)
    if not cleaned:
        return []

    protected = {
        "e.g.": "e<prd>g<prd>", "i.e.": "i<prd>e<prd>",
        "etc.": "etc<prd>", "Dr.": "Dr<prd>",
        "Mr.": "Mr<prd>", "Ms.": "Ms<prd>",
    }
    work = cleaned
    for original, token in protected.items():
        work = work.replace(original, token)

    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", work)
    output = []
    for part in parts:
        for original, token in protected.items():
            part = part.replace(token, original)
        part = _emasco_clean_line(part)
        if len(part.split()) >= 4:
            output.append(part)
    return output


def _emasco_deduplicate(records):
    seen = set()
    result = []
    for record in records:
        key = (
            record.section,
            re.sub(r"\W+", " ", record.sentence.lower()).strip(),
        )
        if key not in seen:
            seen.add(key)
            result.append(record)
    return result


def _extract_emasco_from_pages(pages, fallback_name=""):
    if not pages:
        return "UNKNOWN", _emasco_extract_title_from_pages([], fallback_name), []

    masco_code = _emasco_extract_code_from_pages(pages)
    title = _emasco_extract_title_from_pages(pages, fallback_name)
    title_upper = title.upper()

    title_page = -1
    title_line = -1
    for page_index, page in enumerate(pages[:2]):
        lines = [_emasco_clean_line(line) for line in (page or "").splitlines()]
        for line_index, line in enumerate(lines):
            if _emasco_strip_layout_numbers(line).upper() == title_upper:
                title_page, title_line = page_index, line_index
                break
        if title_page >= 0:
            break

    if title_page < 0:
        first_lines = [_emasco_clean_line(line) for line in (pages[0] or "").splitlines()]
        candidates = _emasco_title_candidates(first_lines)
        if candidates:
            title_page = 0
            title_line = candidates[-1][0]

    description_lines = []
    task_lines = []
    state = "seek_title"
    stop_all = False

    for page_index, page in enumerate(pages):
        lines = [_emasco_clean_line(line) for line in (page or "").splitlines()]
        for line_index, line in enumerate(lines):
            if not line:
                continue

            if state == "seek_title":
                if page_index == title_page and line_index >= title_line:
                    state = "description"
                    if line_index == title_line:
                        continue
                else:
                    continue

            header = _emasco_header_name(line)
            if state == "description" and header == "TASKS":
                state = "tasks"
                continue
            if state == "tasks" and header in _EMASCO_STOP_AFTER_TASKS:
                stop_all = True
                break
            if header:
                continue
            if _emasco_is_portal_noise(line):
                continue
            if _emasco_looks_like_short_sidebar_job(line, title):
                continue
            if _emasco_strip_layout_numbers(line).upper() == title_upper:
                continue

            if state == "description":
                description_lines.append(line)
            elif state == "tasks":
                task_lines.append(line)

        if stop_all:
            break

    description_sentences = _emasco_split_sentences(" ".join(description_lines))
    raw_task_sentences = _emasco_split_sentences(" ".join(task_lines))

    # ZIP exports may flatten a description continuation after TASKS. Recover
    # it as description rather than silently dropping it or treating it as task.
    task_sentences = []
    recovered_description = []
    for sentence in raw_task_sentences:
        lower = sentence.lower().strip()
        if (sentence and sentence[0].islower()) or lower.startswith(
            _EMASCO_DESCRIPTION_PREFIXES
        ):
            recovered_description.append(sentence)
        else:
            task_sentences.append(sentence)

    if recovered_description:
        description_sentences = _emasco_split_sentences(
            " ".join(description_lines + recovered_description)
        )

    records = [
        EmascoSentence("description", sentence)
        for sentence in description_sentences
    ] + [
        EmascoSentence("tasks", sentence)
        for sentence in task_sentences
    ]
    return masco_code, title, _emasco_deduplicate(records)


def extract_emasco_profile(pdf_path):
    pages = _emasco_read_pages(pdf_path)
    return _extract_emasco_from_pages(pages, fallback_name=pdf_path)


def get_emasco_title(pdf_path):
    _, title, _ = extract_emasco_profile(pdf_path)
    return title


def get_emasco_code(pdf_path):
    pages = _emasco_read_pages(pdf_path)
    return _emasco_extract_code_from_pages(pages)


def extract_emasco(pdf_path):
    """Compatibility return shape: parallel sentence and section lists."""
    _, _, records = extract_emasco_profile(pdf_path)
    return (
        [record.sentence for record in records],
        [record.section for record in records],
    )


_EMASCO_DOMAIN_STOPWORDS = {
    "about", "across", "after", "also", "among", "and", "are", "before",
    "being", "between", "including", "into", "manager", "management", "may",
    "operations", "organisation", "organisational", "other", "oversee",
    "overseeing", "plans", "provide", "related", "role", "staff", "standards",
    "support", "tasks", "teams", "their", "they", "through", "within", "with",
    "work", "working", "ensure", "implement", "manage", "monitor", "coordinate",
    "develop", "maintain", "supervise", "conduct", "activities",
}


def _emasco_content_tokens(text):
    tokens = set(re.findall(r"[a-z]{4,}", text.lower()))
    return {token for token in tokens if token not in _EMASCO_DOMAIN_STOPWORDS}


def extraction_diagnostics(records, title=""):
    description_records = [r for r in records if r.section == "description"]
    task_records = [r for r in records if r.section == "tasks"]
    warnings = []

    if not description_records:
        warnings.append("No job-description sentence was extracted.")
    if not task_records:
        warnings.append("No task sentence was extracted.")
    elif len(task_records) < 3:
        warnings.append(
            "Fewer than three task sentences were extracted; the PDF layout may have changed."
        )

    domain_overlap = None
    if description_records and len(task_records) >= 3:
        description_text = " ".join(r.sentence for r in description_records)
        task_text = " ".join(r.sentence for r in task_records)
        description_tokens = _emasco_content_tokens(f"{title} {description_text}")
        task_tokens = _emasco_content_tokens(task_text)
        union = description_tokens | task_tokens
        domain_overlap = (
            len(description_tokens & task_tokens) / len(union)
            if union else 1.0
        )
        if domain_overlap < 0.05:
            warnings.append(
                "Possible source-profile mismatch: the job description and task list "
                "have very low domain-vocabulary overlap. Review the original eMASCO "
                "PDF before relying on the profile verdict."
            )

    return {
        "description_count": len(description_records),
        "task_count": len(task_records),
        "total_count": len(records),
        "domain_overlap": domain_overlap,
        "warnings": warnings,
    }


# ── NOSS ─────────────────────────────────────────────────────────────────────
def _detect_noss_section(cell_text):
    cu = cell_text.upper().strip()

    # ── Descriptor (English + Malay) ─────────────────────────
    if "CU DESCRIPTOR" in cu:                       return "descriptor"
    if "PENERANGAN CU" in cu:                       return "descriptor"   # Malay
    if "DESCRIPTOR" in cu and "CU" not in cu:       return "descriptor"

    # ── Work Activities (English + Malay) ────────────────────
    if "WORK ACTIVITIES" in cu:                     return "work_activities"
    if "AKTIVITI KERJA" in cu:                      return "work_activities"   # Malay

    # ── Performance Criteria (English + Malay) ───────────────
    if "PERFORMANCE CRITERIA" in cu:                return "performance_criteria"
    if "KRITERIA PRESTASI" in cu:                   return "performance_criteria"  # Malay

    # ── CU Title (English + Malay) ───────────────────────────
    if "CU TITLE" in cu:                            return "cu_title"
    if "TAJUK CU" in cu:                            return "cu_title"      # Malay

    # ── CU Code (English + Malay) ────────────────────────────
    if "CU CODE" in cu:                             return "cu_code"
    if "KOD CU" in cu:                              return "cu_code"       # Malay

    return None

def _clean_cell(text):
    # FIX: was whitespace-only. Now strips the two contamination patterns
    # found in 28.2% of the training data (% weightage values and (cid:N)
    # font-decoding artifacts) so live text matches the cleaned training
    # distribution — closing the train/serve skew.
    import re as _re
    if not text:
        return ''
    s = str(text)
    s = _re.sub(r'\(cid:\d+\)', ' ', s)   # strip broken bullet glyphs
    s = _re.sub(r'\b\d+\s*%', ' ', s)     # strip weightage values
    s = _re.sub(r'\.=', '.', s)            # stray = artifact
    s = _re.sub(r'\s+', ' ', s)
    s = _re.sub(r'\s+([.,;:])', r'\1', s)
    return s.strip()

def get_noss_title(pdf_path):
    """
    Extract NOSS document title and code from page 1.
    Handles titles that wrap across multiple lines in the PDF,
    e.g. 'PRA-REKA BENTUK PEMBANGUNAN INFRASTRUKTUR AIR (PERANCANGAN DAN\nREKA BENTUK)'.
    """
    noss_title, noss_code = "NOSS Document", ""
    _SECTION_STARTS = re.compile(
        r"^(NOSS|KOD|TAJUK|ARAS|SECTION|GROUP|AREA|LEVEL|CODE|TITLE|PROFIL)",
        re.I
    )
    try:
        with pdfplumber.open(pdf_path) as pdf:
            text = pdf.pages[0].extract_text() or ""
        lines = [l.strip() for l in text.split("\n")]
        i = 0
        while i < len(lines):
            line = lines[i]
            # English and Malay NOSS title patterns
            m_title = re.search(r"(?:NOSS TITLE|TAJUK NOSS)\s*[:\-]?\s*(.+)", line, re.I)
            if m_title:
                parts = [m_title.group(1).strip()]
                # Collect continuation lines (e.g. second half of a wrapped title)
                j = i + 1
                while j < len(lines):
                    nxt = lines[j].strip()
                    if not nxt or _SECTION_STARTS.match(nxt):
                        break
                    parts.append(nxt)
                    j += 1
                noss_title = " ".join(parts).strip().title()
            # English and Malay NOSS code patterns
            m_code = re.search(r"(?:NOSS CODE|KOD NOSS)\s*[:\-]?\s*(.+)", line, re.I)
            if m_code:
                noss_code = m_code.group(1).strip()
            i += 1
    except Exception:
        pass
    return noss_title, noss_code

def extract_noss_by_cu(pdf_path):
    """
    Extract NOSS document structured by Competency Unit.
    Returns: (noss_title, noss_code, cu_list)
    cu_list = [{"code": str, "title": str, "sentences": [str]}, ...]
    Mirrors 02_extract_noss.py logic.
    """
    noss_title, noss_code = get_noss_title(pdf_path)
    cu_map   = {}   # cu_code -> {title, raw_texts}
    cu_order = []   # preserve insertion order

    cur_code        = "CU-UNKNOWN"
    cur_title       = "Unknown CU"
    cur_section     = None   # FIX: track last seen section header for continuation rows

    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                tables = page.extract_tables()
                for table in tables:
                    for row in (table or []):
                        if not row:
                            continue
                        cleaned = [_clean_cell(c) for c in row]
                        if not any(cleaned):
                            continue
                        section = _detect_noss_section(cleaned[0])

                        # ── CONTINUATION ROW FIX ─────────────────────────────
                        # NOSS tables use merged cells in column 1. pdfplumber
                        # returns continuation rows (e.g. 2nd/3rd work activity,
                        # 2nd/3rd performance criterion) with an empty first cell.
                        # Without this fix, those rows are silently dropped and
                        # each CU shows only 3 sentences instead of 10-15.
                        if section is None:
                            if not cleaned[0].strip() and cur_section in (
                                "work_activities", "performance_criteria", "descriptor"
                            ):
                                section = cur_section   # inherit — continuation row
                            else:
                                cur_section = None
                                continue
                        else:
                            cur_section = section       # update tracker on new header
                        # ─────────────────────────────────────────────────────

                        # Content = everything after label cell
                        content = " ".join(c for c in cleaned[1:] if c)
                        if section == "cu_code" and content:
                            cur_code    = content
                            cur_section = None   # reset: not a content section
                        elif section == "cu_title" and content:
                            # NOSS profile tables append RI% and TH% columns after the title
                            # e.g. "Determine water resource availability 0% 0%"
                            # Strip any trailing percentage groups like "0% 22%" or "87% 62%"
                            cur_title   = re.sub(r'(\s+\d+%){1,4}\s*$', '', content).strip()
                            cur_section = None   # reset: not a content section
                        elif section in ("descriptor", "work_activities",
                                         "performance_criteria") and content:
                            if cur_code not in cu_map:
                                cu_map[cur_code] = {"title": cur_title, "texts": []}
                                cu_order.append(cur_code)
                            cu_map[cur_code]["title"] = cur_title
                            cu_map[cur_code]["texts"].append((content, section))
    except Exception:
        pass

    # Build final list
    cu_list = []
    for code in cu_order:
        d = cu_map[code]
        sents, sents_sec = split_sentences_with_sections(d["texts"])
        if sents:
            cu_list.append({
                "code":      code,
                "title":     d["title"],
                "sentences": sents,
                "sections":  sents_sec,
            })
    return noss_title, noss_code, cu_list


def detect_doc_type(pdf_path):
    """
    Heuristic doc-type detection. Priority order:
    1. eMASCO: 'MASCO CODE' or eMASCO navigation text found in first pages
    2. NOSS:   has NOSS-specific keywords in first pages OR has tables with CU headers
    3. Default to eMASCO (safer fallback for single-job PDFs)

    Format-agnostic: eMASCO files may be ZIP-wrapped (magic bytes PK), which
    pdfplumber cannot open. We first try the byte signature — if it's a
    ZIP-wrapped file it's an eMASCO export by definition. Otherwise read the
    true PDF and scan the first 3 pages for keywords.
    """
    # ZIP-wrapped files are always eMASCO exports
    try:
        with open(pdf_path, 'rb') as f:
            magic = f.read(4)
        if magic[:2] == b'PK':
            # confirm it looks like eMASCO before committing
            pages = _emasco_read_pages(pdf_path)
            combined = " ".join(pages[:3]).lower()
            if any(s in combined for s in ("masco code", "emasco", "tasks")):
                return "emasco"
            return "emasco"  # ZIP-wrapped + our reader = eMASCO export
    except Exception:
        pass

    try:
        with pdfplumber.open(pdf_path) as pdf:
            n_pages = len(pdf.pages)
            scan_pages = pdf.pages[:min(3, n_pages)]
            combined_text = " ".join((p.extract_text() or "") for p in scan_pages).lower()

            emasco_signals = ("masco code", "emasco", "mohr.gov.my",
                              "minor unit group", "starting basic salary")
            if any(s in combined_text for s in emasco_signals):
                return "emasco"

            if n_pages <= 3:
                noss_signals = ("noss code", "noss title", "cu descriptor",
                                "competency unit", "standard kemahiran",
                                "kod noss", "tajuk noss", "penerangan cu",
                                "aktiviti kerja", "kriteria prestasi",
                                "profil noss")
                if not any(s in combined_text for s in noss_signals):
                    return "emasco"

            noss_signals = ("noss", "standard kemahiran", "competency unit",
                            "noss code", "noss title", "cu descriptor",
                            "performance criteria", "work activities",
                            "kod noss", "tajuk noss", "penerangan cu",
                            "aktiviti kerja", "kriteria prestasi",
                            "profil noss")
            if sum(1 for s in noss_signals if s in combined_text) >= 2:
                return "noss"

            return "emasco"
    except Exception:
        return "emasco"


def split_sentences(raw_lines):
    """Basic sentence segmentation."""
    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        nltk.download("punkt", quiet=True)

    sentences = []
    for line in raw_lines:
        line = re.sub(r"\s+", " ", line).strip()
        if not line:
            continue
        # split on period/semicolon if long
        if len(line) > 200:
            parts = re.split(r"(?<=[.;])\s+", line)
            sentences.extend([p.strip() for p in parts if len(p.strip()) > 10])
        else:
            sentences.append(line)
    # deduplicate while preserving order
    seen = set()
    clean = []
    for s in sentences:
        if s not in seen:
            seen.add(s)
            clean.append(s)
    return clean


def split_sentences_with_sections(texts_with_section):
    """Like split_sentences but tracks section type per sentence for dual-input model."""
    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        nltk.download("punkt", quiet=True)

    sentences = []
    sections  = []
    seen      = set()

    for (line, section) in texts_with_section:
        line = re.sub(r"\s+", " ", str(line)).strip()
        if not line:
            continue
        if section in ('work_activities', 'performance_criteria'):
            # FIX: pdfplumber emits (cid:127) for bullet glyphs, not •
            # Adding it to the split pattern so bullet boundaries are caught
            parts = re.split(r'\(cid:\d+\)|[•\n]|\s{3,}|(?<=[;])\s+', line)
        elif len(line) > 200:
            parts = re.split(r"(?<=[.;])\s+", line)
        else:
            parts = [line]

        for part in parts:
            part = part.strip()
            if len(part.split()) < 4:
                continue
            if re.match(r'^[\d\s\-:./]+$', part):
                continue
            if part not in seen:
                seen.add(part)
                sentences.append(part)
                sections.append(section)

    return sentences, sections


# ── Section encoding (dual-input model requirement) ───────────────────────────
SECTIONS    = ['descriptor', 'work_activities', 'performance_criteria',
               'description', 'tasks']
SECTION_DIM = 5

def encode_sections(section_list):
    matrix = np.zeros((len(section_list), SECTION_DIM), dtype='float32')
    for i, sec in enumerate(section_list):
        sec = str(sec).strip().lower()
        if sec in SECTIONS:
            matrix[i, SECTIONS.index(sec)] = 1.0
    return matrix


# ── GOV rule-based post-processing ───────────────────────────────────────────
GOV_CONF_OVERRIDE = 0.70

GOV_PATTERNS = [
    r'\bptw\b', r'permit to work', r'ptw.*verif', r'verif.*ptw',
    r'compliance of ptw', r'ptw.*accordance',
    r'in accordance with\s+(?:company|organisation|building|manufacturer|audit work plan)',
    r'in accordance with.*\bsop\b',
    r'according to\s+(?:company|building operation|organisation)\s+(?:sop|manual|requirement|procedure)',
    r'as per\s+(?:company|audit work|organisation|establishment)\s+(?:sop|procedure|plan|requirement)',
    r'according to building operation (?:requirements?|manual)',
    r'interpreted and confirmed according to',
    r'\bensure(?:d)?\s+compliance\b',
    r'\bcomply(?:ing)?\s+with\b.*\b(?:regulation|legislation|standard|law)',
    r'\benforce(?:ment)?\s+(?:of\s+)?(?:regulation|legislation|law|standard)',
    r'\bregulatory\s+(?:requirement|compliance)\b',
    r'\blegal\s+(?:requirement|compliance|obligation)\b',
    r'\bsop\b.*(?:developed?|prepared?|established?|implemented?)',
    r'standard operating procedure.*(?:developed?|prepared?|established?)',
    r'(?:submitted?|presented?|reported?)\s+(?:and\s+)?(?:to\s+)?(?:management|authority|authorized party|superior)',
    r'verified before submission to authorized',
    r'confirmed\s+(?:as per|according to).*(?:sop|requirement|standard)',
]

def apply_gov_override(sentences, labels, confs, probs):
    labels = list(labels)
    confs  = list(confs)
    for i, (sent, lbl, conf) in enumerate(zip(sentences, labels, confs)):
        if conf >= GOV_CONF_OVERRIDE:
            continue
        text_lower = sent.lower()
        for pattern in GOV_PATTERNS:
            if re.search(pattern, text_lower):
                labels[i] = 'GOV'
                confs[i]  = GOV_CONF_OVERRIDE
                break
    return labels, confs, probs


# ── Dual-input prediction ─────────────────────────────────────────────────────
def predict_sentences(sentences, model, tokenizer, label_enc, sections=None):
    from tensorflow.keras.preprocessing.sequence import pad_sequences

    seqs   = tokenizer.texts_to_sequences(sentences)
    padded = pad_sequences(seqs, maxlen=MAX_LEN, padding='post', truncating='post')

    if sections is None:
        sections = ['descriptor'] * len(sentences)
    sec_matrix = encode_sections(sections)

    # Dual input: [text_sequences, section_one_hot]
    probs  = model.predict([padded, sec_matrix], verbose=0)
    labels = label_enc.inverse_transform(np.argmax(probs, axis=1))
    confs  = np.max(probs, axis=1)

    # GOV rule-based override for low-confidence predictions
    labels, confs, probs = apply_gov_override(sentences, labels, confs, probs)

    # Re-cast to numpy so downstream >= comparisons work correctly
    labels = np.array(labels)
    confs  = np.array(confs, dtype='float32')

    return labels, confs, probs, (padded, sec_matrix)


# ── Dual-input BiLSTM extractor ───────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def build_bilstm_extractor(_model):
    try:
        import tensorflow as tf
        bilstm_model = tf.keras.Model(
            inputs=_model.inputs,                    # both inputs [text, section]
            outputs=_model.get_layer('bilstm').output
        )
        return bilstm_model
    except Exception:
        return None


def get_attention_weights(model, bilstm_model, x_single, sec_single):
    try:
        bilstm_out = bilstm_model.predict(
            [x_single[np.newaxis, :], sec_single[np.newaxis, :]], verbose=0
        )
        attn_layer = model.get_layer('attention')
        W = attn_layer.get_weights()[0]
        b = attn_layer.get_weights()[1]
        scores  = np.tanh(np.dot(bilstm_out[0], W) + b)
        weights = np.exp(scores) / np.sum(np.exp(scores))
        return weights.flatten()
    except Exception:
        return None



# ── Attention heatmap ──────────────────────────────────────────────────────────
def plot_attention(sentence, attn_weights, label, confidence, max_words=30):
    words = sentence.split()[:max_words]
    n     = len(words)

    if attn_weights is not None:
        # attn_weights is already a 1D array from get_attention_weights()
        attn = np.array(attn_weights).flatten()[:n]
    else:
        attn = np.ones(n) / n

    if attn.max() > 0:
        attn = attn / attn.max()

    color  = LABEL_COLORS.get(label, "#9ca3af")
    cmap   = mcolors.LinearSegmentedColormap.from_list(
        "custom", ["#f9fafb", color], N=256
    )

    fig, ax = plt.subplots(figsize=(max(8, n * 0.45), 1.4))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    for i, (word, weight) in enumerate(zip(words, attn)):
        ax.bar(i, weight, color=cmap(weight), width=0.75, edgecolor="none")
        ax.text(i, weight + 0.03, word, ha="center", va="bottom",
                fontsize=8.5, color="#1f2937",
                fontfamily="monospace", rotation=45 if n > 18 else 0)

    ax.set_xlim(-0.6, n - 0.4)
    ax.set_ylim(0, 1.55)
    ax.axis("off")
    ax.set_title(
        f"Label: {label} ({LABEL_FULL[label]})  |  Confidence: {confidence*100:.1f}%",
        fontsize=10, color="#374151", pad=6, fontfamily="sans-serif"
    )
    plt.tight_layout(pad=0.3)
    return fig



# ── Load model FIRST — must happen before sidebar (model used in disabled= param)
with st.spinner("Loading model…"):
    model, tokenizer, label_enc, load_err = load_model_artifacts()


# ══════════════════════════════════════════════════════════════════════
#  SIDEBAR — controls panel
# ══════════════════════════════════════════════════════════════════════
with st.sidebar:

    # ── Brand header ────────────────────────────────────────────────
    st.markdown("""
    <div class="sb-brand">
      <div class="sb-logo">🌿</div>
      <div>
        <div class="sb-name">GreenJob AI</div>
        <div class="sb-sub">UPM FYP · MGTC 2024</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Model performance stats ──────────────────────────────────────
    st.markdown("""
    <div class="sb-stat-row">
      <div class="sb-stat-item">
        <span class="sb-stat-val">80.0%</span>
        <span class="sb-stat-lbl">Accuracy</span>
      </div>
      <div class="sb-stat-item">
        <span class="sb-stat-val">74.6%</span>
        <span class="sb-stat-lbl">ENV Recall</span>
      </div>
      <div class="sb-stat-item">
        <span class="sb-stat-val">3,816</span>
        <span class="sb-stat-lbl">Sentences</span>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── CARD: Upload Document ────────────────────────────────────────
    st.markdown("""
    <div class="sb-card-hdr">
      <span class="sb-card-icon">📄</span>
      <span class="sb-card-title">Upload Document</span>
    </div>""", unsafe_allow_html=True)

    uploaded = st.file_uploader(
        label="", type=["pdf"],
        help="Upload an eMASCO or NOSS PDF",
        label_visibility="collapsed",
    )
    if uploaded:
        st.markdown(
            f'<div class="info-card">✅ <strong>{uploaded.name}</strong>'
            f' · {uploaded.size/1024:.1f} KB</div>',
            unsafe_allow_html=True
        )
    st.markdown('<div class="sb-card-ftr"></div>', unsafe_allow_html=True)

    # ── CARD: Document Type ──────────────────────────────────────────
    st.markdown("""
    <div class="sb-card-hdr">
      <span class="sb-card-icon">🗂</span>
      <span class="sb-card-title">Document Type</span>
    </div>""", unsafe_allow_html=True)

    doc_type = st.radio(
        label="", options=["Auto-detect", "eMASCO", "NOSS"],
        horizontal=False, label_visibility="collapsed",
    )
    st.markdown('<div class="sb-card-ftr"></div>', unsafe_allow_html=True)

    # ── CARD: Analysis Options ───────────────────────────────────────
    st.markdown("""
    <div class="sb-card-hdr">
      <span class="sb-card-icon">⚙️</span>
      <span class="sb-card-title">Analysis Options</span>
    </div>""", unsafe_allow_html=True)

    show_attention = st.checkbox("Show attention heatmaps", value=True)
    show_all_sents = st.checkbox("Show all sentences (incl. NONE)", value=False)
    min_conf       = st.slider("Min confidence", 0.0, 1.0, 0.3, 0.05, format="%.2f")
    st.markdown('<div class="sb-card-ftr"></div>', unsafe_allow_html=True)

    # ── Analyse button ───────────────────────────────────────────────
    st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
    run_btn = st.button(
        "🔍  Analyse Document",
        type="primary",
        use_container_width=True,
        disabled=(uploaded is None or model is None),
    )
    st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)

    # ── CARD: How It Works ───────────────────────────────────────────
    st.markdown("""
    <div class="sb-card-hdr">
      <span class="sb-card-icon">ℹ️</span>
      <span class="sb-card-title">How It Works</span>
    </div>""", unsafe_allow_html=True)

    for i, (t, d) in enumerate([
        ("Extract",  "PDF text from relevant sections"),
        ("Segment",  "Split into individual sentences"),
        ("Classify", "BiLSTM+Attention → ENV / GOV / NONE"),
        ("Verdict",  f"GREEN if ≥{ENV_MIN_COUNT} ENV sentences ≥{int(ENV_CONF_THRESHOLD*100)}% confident"),
    ], 1):
        st.markdown(f"""
        <div class="step-row">
          <div class="step-num">{i}</div>
          <div class="step-text"><strong>{t}</strong> — {d}</div>
        </div>""", unsafe_allow_html=True)
    st.markdown('<div class="sb-card-ftr"></div>', unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════
#  MAIN AREA
# ══════════════════════════════════════════════════════════════════════

if load_err:
    st.markdown(
        f'<div class="warn-card">⚠️ <strong>Model not loaded:</strong> {load_err}<br>'
        f'Ensure <code>best_model_best_gov_tf215.keras</code>, <code>tokenizer.pkl</code>, '
        f'<code>label_encoder.pkl</code> are in the <code>models/</code> folder.</div>',
        unsafe_allow_html=True
    )

# ── Top bar
st.markdown("""
<div class="topbar">
  <div class="topbar-title">
    🌿 &nbsp;<span class="hl">Green Job</span> Classifier
    <span style="font-size:0.78rem;color:#3A5A40;font-weight:500;display:block;margin-top:2px;">
    BiLSTM + Attention &nbsp;·&nbsp; MGTC ESG Framework 2024 &nbsp;·&nbsp; UPM FYP</span>
  </div>
  <div class="topbar-pills">
    <span class="topbar-pill">eMASCO &amp; NOSS</span>
    <span class="topbar-pill">ENV · GOV · NONE</span>
    <span class="topbar-pill">Section-Aware</span>
    <span class="topbar-pill">v6 Model</span>
  </div>
</div>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════
#  RESULTS
# ══════════════════════════════════════════════════════════════════════

if not run_btn or uploaded is None:
    # ── Placeholder with model stat cards
    st.markdown("""
    <div class="dash-cards">
      <div class="dash-card dc-env">
        <span class="dash-card-icon">🌱</span>
        <span class="dash-card-val">ENV</span>
        <span class="dash-card-lbl">Environmental</span>
        <span class="dash-card-sub">Direct environmental work</span>
      </div>
      <div class="dash-card dc-gov">
        <span class="dash-card-icon">⚖️</span>
        <span class="dash-card-val">GOV</span>
        <span class="dash-card-lbl">Governance</span>
        <span class="dash-card-sub">Compliance-primary actions</span>
      </div>
      <div class="dash-card dc-none">
        <span class="dash-card-icon">📋</span>
        <span class="dash-card-val">NONE</span>
        <span class="dash-card-lbl">No ESG Signal</span>
        <span class="dash-card-sub">Admin / informational</span>
      </div>
      <div class="dash-card dc-total">
        <span class="dash-card-icon">🎯</span>
        <span class="dash-card-val">80.0%</span>
        <span class="dash-card-lbl">Model Accuracy</span>
        <span class="dash-card-sub">ENV Recall: 74.6% · 5-fold CV</span>
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="placeholder">
      <span class="placeholder-icon">🌿</span>
      <div class="placeholder-title">No document analysed yet</div>
      <div class="placeholder-sub">
        Upload a PDF in the sidebar and click "Analyse Document"<br>
        to see sentence-level ESG predictions and GREEN/NON-GREEN verdict.
      </div>
    </div>
    """, unsafe_allow_html=True)

elif run_btn and uploaded is not None:
    suffix = ".pdf"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded.getbuffer())
        tmp_path = tmp.name

    try:
        # ── Detect doc type
        with st.spinner("Detecting document type…"):
            actual_type = doc_type.upper()
            if doc_type == "Auto-detect":
                actual_type = detect_doc_type(tmp_path).upper()
                st.markdown(
                    f'<div class="info-card">🔍 Auto-detected: <strong>{actual_type}</strong></div>',
                    unsafe_allow_html=True
                )

        # ── render_analysis helper
        def render_analysis(sentences, section_label="", sections=None, source="emasco", analysis_code="", analysis_title=""):
            if not sentences:
                st.markdown('<div class="warn-card">No sentences found.</div>',
                            unsafe_allow_html=True)
                return False

            if sections is None:
                sections = ["unknown"] * len(sentences)
            if len(sections) != len(sentences):
                raise ValueError(
                    f"Section count ({len(sections)}) does not match "
                    f"sentence count ({len(sentences)})."
                )

            # Sections are a required second input to the trained model. Previously this
            # always defaulted to 'descriptor' for eMASCO — a section value
            # that never occurs in eMASCO training data — which was silently
            # collapsing eMASCO predictions toward NONE. Callers now build
            # the correct section list ('description'/'tasks' for eMASCO,
            # or the real NOSS section) via split_sentences_with_sections().
            labels, confs, _, attn_all = predict_sentences(
                sentences, model, tokenizer, label_enc, sections=sections
            )

            env_count     = int(np.sum(labels == "ENV"))
            gov_count     = int(np.sum(labels == "GOV"))
            none_count    = int(np.sum(labels == "NONE"))
            env_qualified = int(np.sum((labels == "ENV") & (confs >= ENV_CONF_THRESHOLD)))
            is_green      = env_qualified >= ENV_MIN_COUNT
            esg_pct       = (env_count + gov_count) / len(sentences) * 100

            # ── Dashboard metric cards
            env_low  = env_count - env_qualified
            env_disp = (f"{env_qualified}" if env_low == 0
                        else f"{env_qualified}<span style='font-size:0.9rem;color:#6B7280;'>+{env_low}⚠</span>")
            st.markdown(f"""
            <div class="dash-cards">
              <div class="dash-card dc-env">
                <span class="dash-card-icon">🌱</span>
                <span class="dash-card-val">{env_disp}</span>
                <span class="dash-card-lbl">ENV Sentences</span>
                <span class="dash-card-sub">≥{int(ENV_CONF_THRESHOLD*100)}% conf / total detected</span>
              </div>
              <div class="dash-card dc-gov">
                <span class="dash-card-icon">⚖️</span>
                <span class="dash-card-val">{gov_count}</span>
                <span class="dash-card-lbl">GOV Sentences</span>
                <span class="dash-card-sub">Compliance / regulatory</span>
              </div>
              <div class="dash-card dc-none">
                <span class="dash-card-icon">📋</span>
                <span class="dash-card-val">{none_count}</span>
                <span class="dash-card-lbl">NONE Sentences</span>
                <span class="dash-card-sub">No ESG signal</span>
              </div>
              <div class="dash-card dc-total">
                <span class="dash-card-icon">📊</span>
                <span class="dash-card-val">{esg_pct:.0f}%</span>
                <span class="dash-card-lbl">ESG Content</span>
                <span class="dash-card-sub">{len(sentences)} total · avg {confs.mean()*100:.0f}% conf</span>
              </div>
            </div>""", unsafe_allow_html=True)

            # ── Verdict
            if is_green:
                st.markdown(f"""
                <div class="verdict-green">
                  <span class="verdict-icon">✅</span>
                  <span class="verdict-label">GREEN JOB</span>
                  <span class="verdict-sub">
                    {env_qualified} high-confidence ENV sentence{"s" if env_qualified!=1 else ""}
                    detected (≥{int(ENV_CONF_THRESHOLD*100)}% confidence, min {ENV_MIN_COUNT} required)
                    — MGTC ENV-Primary rule satisfied
                  </span>
                </div>""", unsafe_allow_html=True)
            else:
                low_note = (f" ({env_count - env_qualified} below {int(ENV_CONF_THRESHOLD*100)}% threshold)"
                            if env_count > env_qualified else "")
                st.markdown(f"""
                <div class="verdict-none">
                  <span class="verdict-icon">❌</span>
                  <span class="verdict-label">NON-GREEN JOB</span>
                  <span class="verdict-sub">
                    MGTC ENV-Primary rule not satisfied{low_note}
                    (requires ≥{ENV_MIN_COUNT} ENV sentences at ≥{int(ENV_CONF_THRESHOLD*100)}% confidence)
                  </span>
                </div>""", unsafe_allow_html=True)

            # ── Sentence table
            st.markdown('<div class="sec-header">🔬 Sentence-Level Predictions</div>',
                        unsafe_allow_html=True)
            results = list(zip(sentences, sections, labels, confs, range(len(sentences))))
            if not show_all_sents:
                results = [(s,sec,l,c,i) for s,sec,l,c,i in results if l != "NONE"]
            results = [(s,sec,l,c,i) for s,sec,l,c,i in results if c >= min_conf]

            if not results:
                st.markdown(
                    '<div class="warn-card">No sentences match filter. Lower threshold or enable "Show all".</div>',
                    unsafe_allow_html=True
                )
            else:
                rows = ""
                for sent, sec, lbl, conf, idx in results:
                    col_hex = LABEL_COLORS.get(lbl, "#9ca3af")
                    pct     = conf * 100
                    disp    = sent[:160] + "…" if len(sent) > 160 else sent
                    rows += f"""<tr>
                      <td style='color:#3A5A40;font-size:0.72rem;'>{idx+1}</td>
                      <td style='color:#86EFAC;font-size:0.72rem;text-transform:uppercase;'>{sec}</td>
                      <td><span class="badge badge-{lbl}">{lbl}</span></td>
                      <td>
                        <span style='font-size:0.78rem;font-weight:700;color:{col_hex};'>{pct:.0f}%</span>
                        <div class="conf-bar-bg">
                          <div class="conf-bar-fill" style='width:{pct:.0f}%;background:{col_hex};'></div>
                        </div>
                      </td>
                      <td style='color:#C8E6CE;'>{disp}</td></tr>"""
                st.markdown(
                    '<table class="sent-table"><thead><tr>'
                    '<th>#</th><th>Section</th><th>Label</th><th>Confidence</th><th>Sentence</th>'
                    f'</tr></thead><tbody>{rows}</tbody></table>',
                    unsafe_allow_html=True
                )

            # ── Attention heatmaps
            if show_attention:
                st.markdown('<div class="sec-header">🧠 Attention Heatmaps</div>',
                            unsafe_allow_html=True)
                bilstm_model = build_bilstm_extractor(model)
                top_sents = sorted(
                    [(i,s,l,c) for i,(s,l,c) in
                     enumerate(zip(sentences, labels, confs)) if l != "NONE"],
                    key=lambda x: x[3], reverse=True
                )[:4]
                if top_sents and bilstm_model is not None:
                    padded_data, sec_data = attn_all   # unpack dual-input tuple
                    for idx, sent, lbl, conf in top_sents:
                        attn_w = get_attention_weights(
                            model, bilstm_model,
                            padded_data[idx], sec_data[idx]
                        )
                        fig    = plot_attention(sent, attn_w, lbl, conf)
                        fig.patch.set_facecolor("#091510")
                        st.pyplot(fig, use_container_width=True)
                        plt.close(fig)

            # ── CSV download
            resolved_title = analysis_title or section_label or "eMASCO Profile"
            resolved_code = analysis_code or "UNKNOWN"
            resolved_source = str(source or "emasco").strip().lower()
            df_dl = pd.DataFrame({
                "sentence_id": [f"PRED_{i:04d}" for i in range(1, len(sentences) + 1)],
                "doc_id": [resolved_code] * len(sentences),
                "source": [resolved_source] * len(sentences),
                "cu_code": [resolved_code] * len(sentences),
                "analysis_title": [resolved_title] * len(sentences),
                "section": sections,
                "sentence_text": sentences,
                "word_count": [len(str(sentence).split()) for sentence in sentences],
                "predicted_label": labels,
                "confidence": np.round(confs, 4),
                "confidence_percent": [f"{confidence*100:.1f}%" for confidence in confs],
                "label_full": [LABEL_FULL.get(label, label) for label in labels],
                "qualified_env_evidence": [
                    bool(label == "ENV" and confidence >= ENV_CONF_THRESHOLD)
                    for label, confidence in zip(labels, confs)
                ],
            })
            slug = section_label.replace(" ","_")[:30] + "_" if section_label else ""
            st.download_button(
                label="📥  Download predictions as CSV",
                data=df_dl.to_csv(index=False).encode("utf-8"),
                file_name=f"predictions_{slug}{uploaded.name.replace('.pdf','')}.csv",
                mime="text/csv",
                use_container_width=True,
            )
            return is_green

        # ══════════════════════════════════════════
        # eMASCO FLOW
        # ══════════════════════════════════════════
        if actual_type in ("EMASCO", "AUTO-DETECT"):
            with st.spinner("Extracting eMASCO job description and tasks…"):
                masco_code, job_title, records = extract_emasco_profile(tmp_path)
                diagnostics = extraction_diagnostics(records, title=job_title)
                sentences = [record.sentence for record in records]
                sections = [record.section for record in records]

            st.markdown(f"""
            <div class="doc-header">
              <div class="doc-title">💼 {job_title}</div>
              <div class="doc-sub">
                eMASCO Profile · MASCO Code: {masco_code} ·
                {diagnostics['description_count']} description sentence(s) ·
                {diagnostics['task_count']} task sentence(s) · {uploaded.name}
              </div>
            </div>""", unsafe_allow_html=True)

            for warning in diagnostics["warnings"]:
                st.markdown(
                    f'<div class="warn-card">⚠️ {warning}</div>',
                    unsafe_allow_html=True,
                )

            if not sentences:
                st.markdown(
                    '<div class="warn-card">⚠️ No job-description or task text was extracted. '
                    'The PDF may be scanned or its layout may be unsupported.</div>',
                    unsafe_allow_html=True,
                )
            else:
                with st.spinner(f"Classifying {len(sentences)} sentences…"):
                    render_analysis(
                        sentences,
                        section_label=job_title,
                        sections=sections,
                        source="emasco",
                        analysis_code=masco_code,
                        analysis_title=job_title,
                    )

        # ══════════════════════════════════════════
        # NOSS FLOW
        # ══════════════════════════════════════════
        else:
            with st.spinner("Extracting NOSS content by Competency Unit…"):
                noss_title, noss_code, cu_list = extract_noss_by_cu(tmp_path)

            if not cu_list:
                with st.spinner("No CU tables found — trying eMASCO fallback…"):
                    masco_code, job_title, fallback_records = extract_emasco_profile(tmp_path)
                    fallback_diagnostics = extraction_diagnostics(
                        fallback_records, title=job_title
                    )
                    fallback_sents = [record.sentence for record in fallback_records]
                    fallback_sections = [record.section for record in fallback_records]
                if fallback_sents:
                    st.markdown(
                        '<div class="info-card">ℹ️ No NOSS CU tables found. '
                        'Switched to <strong>eMASCO</strong> extraction automatically.</div>',
                        unsafe_allow_html=True
                    )
                    st.markdown(f"""
                    <div class="doc-header">
                      <div class="doc-title">💼 {job_title}</div>
                      <div class="doc-sub">eMASCO (auto-detected) · MASCO Code: {masco_code} · {fallback_diagnostics['description_count']} description sentence(s) · {fallback_diagnostics['task_count']} task sentence(s) · {uploaded.name}</div>
                    </div>""", unsafe_allow_html=True)
                    with st.spinner(f"Classifying {len(fallback_sents)} sentences…"):
                        render_analysis(
                            fallback_sents, section_label=job_title,
                            sections=fallback_sections, source="emasco",
                            analysis_code=masco_code, analysis_title=job_title
                        )
                else:
                    st.markdown(
                        '<div class="warn-card">⚠️ Could not extract content. '
                        'PDF may be scanned or unsupported.</div>',
                        unsafe_allow_html=True
                    )
            else:
                # NOSS doc header
                st.markdown(f"""
                <div class="doc-header">
                  <div class="doc-title">📄 {noss_title}</div>
                  <div class="doc-sub">NOSS Code: {noss_code} &nbsp;·&nbsp;
                    {len(cu_list)} Competency Unit{"s" if len(cu_list)!=1 else ""}
                    &nbsp;·&nbsp; {uploaded.name}</div>
                </div>""", unsafe_allow_html=True)

                # Classify all CUs
                cu_verdicts  = []
                total_sents  = sum(len(cu["sentences"]) for cu in cu_list)

                with st.spinner(f"Classifying {total_sents} sentences across {len(cu_list)} CUs…"):
                    for cu in cu_list:
                        cu_labels, cu_confs, _, _ = predict_sentences(
                            cu["sentences"], model, tokenizer, label_enc,
                            sections=cu.get("sections")   # pass section per sentence
                        )
                        env_q = int(np.sum(
                            (cu_labels == "ENV") & (cu_confs >= ENV_CONF_THRESHOLD)
                        ))
                        cu["labels"]   = cu_labels
                        cu["confs"]    = cu_confs
                        cu["env_q"]    = env_q
                        cu["is_green"] = env_q >= ENV_MIN_COUNT
                        cu_verdicts.append(cu["is_green"])

                green_n     = sum(cu_verdicts)
                non_green_n = len(cu_verdicts) - green_n
                doc_green   = green_n >= 1

                # Overall stat cards
                all_labels = np.concatenate([cu["labels"] for cu in cu_list])
                all_confs  = np.concatenate([cu["confs"]  for cu in cu_list])
                env_tot    = int(np.sum(all_labels == "ENV"))
                gov_tot    = int(np.sum(all_labels == "GOV"))
                none_tot   = int(np.sum(all_labels == "NONE"))
                esg_pct    = (env_tot + gov_tot) / len(all_labels) * 100

                st.markdown(f"""
                <div class="dash-cards">
                  <div class="dash-card dc-env">
                    <span class="dash-card-icon">🟢</span>
                    <span class="dash-card-val">{green_n}</span>
                    <span class="dash-card-lbl">GREEN CUs</span>
                    <span class="dash-card-sub">of {len(cu_list)} total</span>
                  </div>
                  <div class="dash-card dc-gov">
                    <span class="dash-card-icon">🔴</span>
                    <span class="dash-card-val">{non_green_n}</span>
                    <span class="dash-card-lbl">NON-GREEN CUs</span>
                    <span class="dash-card-sub">of {len(cu_list)} total</span>
                  </div>
                  <div class="dash-card dc-none">
                    <span class="dash-card-icon">📊</span>
                    <span class="dash-card-val">{env_tot}</span>
                    <span class="dash-card-lbl">ENV Sentences</span>
                    <span class="dash-card-sub">{gov_tot} GOV · {none_tot} NONE</span>
                  </div>
                  <div class="dash-card dc-total">
                    <span class="dash-card-icon">🎯</span>
                    <span class="dash-card-val">{esg_pct:.0f}%</span>
                    <span class="dash-card-lbl">ESG Content</span>
                    <span class="dash-card-sub">{total_sents} total sentences</span>
                  </div>
                </div>""", unsafe_allow_html=True)

                # Overall verdict
                if doc_green:
                    st.markdown(f"""
                    <div class="verdict-green">
                      <span class="verdict-icon">✅</span>
                      <span class="verdict-label">GREEN DOCUMENT</span>
                      <span class="verdict-sub">
                        {green_n} of {len(cu_list)} Competency Units classified GREEN
                      </span>
                    </div>""", unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="verdict-none">
                      <span class="verdict-icon">❌</span>
                      <span class="verdict-label">NON-GREEN DOCUMENT</span>
                      <span class="verdict-sub">
                        None of the {len(cu_list)} CUs satisfied the MGTC ENV-Primary rule
                      </span>
                    </div>""", unsafe_allow_html=True)

                # Per-CU sections
                st.markdown('<div class="sec-header">📋 Per-CU Analysis</div>',
                            unsafe_allow_html=True)

                for cu in cu_list:
                    v_icon = "✅ GREEN" if cu["is_green"] else "❌ NON-GREEN"
                    with st.expander(f"{v_icon}  ·  {cu['title']}  ({cu['code']})",
                                     expanded=cu["is_green"]):
                        env_q   = cu["env_q"]
                        env_cnt = int(np.sum(cu["labels"] == "ENV"))
                        gov_cnt = int(np.sum(cu["labels"] == "GOV"))
                        non_cnt = int(np.sum(cu["labels"] == "NONE"))
                        env_low = env_cnt - env_q
                        env_disp = (f"{env_q}" if env_low == 0
                                    else f"{env_q}+{env_low}⚠")

                        st.markdown(f"""
                        <div class="dash-cards" style="grid-template-columns:repeat(3,1fr);">
                          <div class="dash-card dc-env">
                            <span class="dash-card-val">{env_disp}</span>
                            <span class="dash-card-lbl">ENV (≥{int(ENV_CONF_THRESHOLD*100)}% / total)</span>
                          </div>
                          <div class="dash-card dc-gov">
                            <span class="dash-card-val">{gov_cnt}</span>
                            <span class="dash-card-lbl">GOV</span>
                          </div>
                          <div class="dash-card dc-none">
                            <span class="dash-card-val">{non_cnt}</span>
                            <span class="dash-card-lbl">NONE</span>
                          </div>
                        </div>""", unsafe_allow_html=True)

                        cu_results = list(zip(
                            cu["sentences"], cu["labels"], cu["confs"],
                            range(len(cu["sentences"]))
                        ))
                        if not show_all_sents:
                            cu_results = [(s,l,c,i) for s,l,c,i in cu_results if l != "NONE"]
                        cu_results = [(s,l,c,i) for s,l,c,i in cu_results if c >= min_conf]

                        if cu_results:
                            rows = ""
                            for sent, lbl, conf, idx in cu_results:
                                col_hex = LABEL_COLORS.get(lbl, "#9ca3af")
                                pct     = conf * 100
                                disp    = sent
                                rows += f"""<tr>
                                  <td style='color:#3A5A40;font-size:0.72rem;'>{idx+1}</td>
                                  <td><span class="badge badge-{lbl}">{lbl}</span></td>
                                  <td>
                                    <span style='font-size:0.78rem;font-weight:700;color:{col_hex};'>{pct:.0f}%</span>
                                    <div class="conf-bar-bg">
                                      <div class="conf-bar-fill" style='width:{pct:.0f}%;background:{col_hex};'></div>
                                    </div>
                                  </td>
                                  <td style='color:#C8E6CE;'>{disp}</td></tr>"""
                            st.markdown(
                                '<table class="sent-table"><thead><tr>'
                                '<th>#</th><th>Label</th><th>Confidence</th><th>Sentence</th>'
                                f'</tr></thead><tbody>{rows}</tbody></table>',
                                unsafe_allow_html=True
                            )

                        df_cu = pd.DataFrame({
                            "cu_code":    cu["code"],
                            "cu_title":   cu["title"],
                            "sentence":   cu["sentences"],
                            "label":      cu["labels"],
                            "confidence": [f"{c*100:.1f}%" for c in cu["confs"]],
                        })
                        st.download_button(
                            label=f"📥  Download {cu['code']} CSV",
                            data=df_cu.to_csv(index=False).encode("utf-8"),
                            file_name=f"{cu['code']}_predictions.csv",
                            mime="text/csv",
                            key=f"dl_{cu['code']}",
                        )

    except Exception as e:
        st.markdown(
            f'<div class="warn-card">❌ <strong>Error:</strong> {str(e)}</div>',
            unsafe_allow_html=True
        )
    finally:
        try: os.unlink(tmp_path)
        except: pass


st.markdown("""
<div class="footer">
  Green Job Classifier &nbsp;·&nbsp; UPM FYP &nbsp;·&nbsp;
  Ikmal bin Abdul Rahim (214151) &nbsp;·&nbsp;
  Supervisor: Prof. Dr. Mohd. Fadlee B. A. Rasid &nbsp;·&nbsp;
  BiLSTM + Attention · GloVe 300D Fine-tuned · EDA Augmentation · MGTC 2024
</div>
""", unsafe_allow_html=True)
