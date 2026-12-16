"""
FreshKeep — A Multimodal GenAI System for Zero-Waste Food Management
Single-file Streamlit application.

Pipeline
  Stage 1: Image preprocessing -> Gemini food detection -> JSON validation
           -> Editable inventory -> Human confirmation
  Stage 2: Confirmed inventory -> Earliest Expiry First sorting
           -> Gemini plan generation -> Validation -> Results dashboard
           -> SQLite storage
"""

import io
import json
import os
import re
import sqlite3
import tempfile
import time
from datetime import date, datetime, timedelta

import altair as alt
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

try:
    from google import genai
    from google.genai import types as genai_types
    GENAI_IMPORT_ERROR = None
except Exception as _exc:  # pragma: no cover
    genai = None
    genai_types = None
    GENAI_IMPORT_ERROR = str(_exc)

# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------
APP_NAME = "FreshKeep"
APP_TAGLINE = "Multimodal GenAI for Zero-Waste Food Management"
DEFAULT_MODEL = "gemini-flash-latest"
FALLBACK_MODELS = ["gemini-2.5-flash", "gemini-flash-latest", "gemini-2.0-flash"]
MAX_ATTEMPTS = 3
MAX_IMAGES = 6
MAX_IMAGE_SIDE = 1280
MAX_UPLOAD_MB = 15

CATEGORIES = [
    "Fruits", "Vegetables", "Dairy", "Meat & Poultry", "Seafood", "Eggs",
    "Grains & Bakery", "Legumes & Pulses", "Condiments & Sauces", "Beverages",
    "Snacks", "Frozen", "Herbs & Spices", "Leftovers", "Other",
]
FRESHNESS_LEVELS = ["Fresh", "Good", "Use Soon", "Spoiled"]
DIET_OPTIONS = [
    "No restriction", "Vegetarian", "Vegan", "Eggetarian", "Pescatarian",
    "Jain", "Gluten-free", "Dairy-free", "Low-carb", "High-protein", "Diabetic-friendly",
]
CUISINE_OPTIONS = ["Any", "Indian", "North Indian", "South Indian", "Continental",
                   "Italian", "Chinese", "Mexican", "Mediterranean", "Thai"]

st.set_page_config(
    page_title=f"{APP_NAME} · Zero-Waste AI",
    page_icon="🥑",
    layout="wide",
    initial_sidebar_state="expanded",
)


def get_secret(name, default=None):
    """Read a value from Streamlit Secrets, then the environment."""
    try:
        if name in st.secrets:
            return st.secrets[name]
    except Exception:
        pass
    return os.environ.get(name, default)


API_KEY = get_secret("GEMINI_API_KEY")
MODEL_NAME = str(get_secret("GEMINI_MODEL", DEFAULT_MODEL) or DEFAULT_MODEL).strip()

# --------------------------------------------------------------------------------------
# Styling
# --------------------------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@500;600;700;800&family=Inter:wght@400;500;600;700&display=swap');

:root {
  --ink: #0f172a;
  --ink-2: #334155;
  --muted: #64748b;
  --bg: #f5f6fb;
  --card: #ffffff;
  --line: #e7e9f3;
  --brand: #6d5efc;
  --brand-2: #b55cf6;
  --brand-3: #ff7a59;
  --brand-soft: #efedff;
  --ok: #10b981;   --ok-bg: #e7f8f1;
  --warn: #f59e0b; --warn-bg: #fff4dd;
  --bad: #f43f5e;  --bad-bg: #ffe8ec;
  --info: #0ea5e9; --info-bg: #e3f4fd;
  --radius: 18px;
  --shadow-sm: 0 1px 2px rgba(15,23,42,.04);
  --shadow: 0 1px 2px rgba(15,23,42,.04), 0 10px 30px -12px rgba(49,46,129,.18);
  --grad: linear-gradient(135deg, #6d5efc 0%, #b55cf6 55%, #ff7a59 100%);
}

html, body, .stApp, .stMarkdown, p, li, label, input, textarea, button, select, [class*="st-"] {
  font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif;
}
.stApp {
  background:
    radial-gradient(1200px 500px at 100% -10%, rgba(181,92,246,.10), transparent 60%),
    radial-gradient(900px 400px at -10% 0%, rgba(109,94,252,.08), transparent 60%),
    var(--bg);
  color: var(--ink);
}

#MainMenu, footer, [data-testid="stDecoration"], [data-testid="stStatusWidget"] { visibility: hidden; height: 0; }
header[data-testid="stHeader"] { background: transparent; height: 0; }
[data-testid="stToolbar"] { display: none; }
.block-container { padding: 1.8rem 2.6rem 3rem 2.6rem !important; max-width: 100% !important; }

/* ---------- Sidebar ---------- */
section[data-testid="stSidebar"] {
  background: radial-gradient(600px 300px at 0% 0%, rgba(109,94,252,.35), transparent 60%),
              radial-gradient(500px 300px at 100% 100%, rgba(255,122,89,.18), transparent 60%),
              #0d0f1e;
  border-right: 1px solid rgba(255,255,255,.04);
}
section[data-testid="stSidebar"] * { color: #c9cde0 !important; }
section[data-testid="stSidebar"] .block-container { padding-top: 1rem !important; }
section[data-testid="stSidebar"] [role="radiogroup"] { gap: 2px; }
section[data-testid="stSidebar"] [role="radiogroup"] label {
  padding: .62rem .85rem; border-radius: 12px; width: 100%; transition: all .15s ease; border: 1px solid transparent;
}
section[data-testid="stSidebar"] [role="radiogroup"] label:hover { background: rgba(255,255,255,.05); }
section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
  background: linear-gradient(135deg, rgba(109,94,252,.35), rgba(181,92,246,.18));
  border-color: rgba(255,255,255,.08);
}
section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) * { color: #fff !important; font-weight: 600; }
section[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child:not(:has([data-testid="stMarkdownContainer"])),
section[data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:first-child:not([data-testid]) { display: none; }
section[data-testid="stSidebar"] .stButton > button {
  background: rgba(255,255,255,.06); border: 1px solid rgba(255,255,255,.1); color: #fff;
}
.fk-brand { display:flex; align-items:center; gap:.75rem; padding:.2rem .2rem 1.2rem .2rem; }
.fk-logo { width:42px; height:42px; border-radius:13px; background: var(--grad); display:flex; align-items:center;
  justify-content:center; font-size:21px; box-shadow: 0 8px 24px -6px rgba(181,92,246,.6); }
.fk-brand-name { font-family:'Plus Jakarta Sans', sans-serif; font-size:1.35rem; font-weight:800; color:#fff !important; letter-spacing:-.02em; line-height:1; }
.fk-brand-sub { font-size:.68rem; letter-spacing:.14em; text-transform:uppercase; opacity:.6; margin-top:5px; }
.fk-navcap { font-size:.66rem; letter-spacing:.14em; text-transform:uppercase; opacity:.45; margin:.2rem 0 .4rem .3rem; }
.fk-side-card { background: rgba(255,255,255,.04); border:1px solid rgba(255,255,255,.08); border-radius:14px; padding:.85rem .9rem; font-size:.8rem; line-height:1.5; }
.fk-side-stat { display:flex; justify-content:space-between; margin-top:.35rem; }
.fk-side-stat b { color:#fff !important; }
.fk-dot { display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:7px; box-shadow:0 0 0 3px rgba(255,255,255,.06); }

/* ---------- Typography ---------- */
h1, h2, h3, h4 { font-family:'Plus Jakarta Sans', sans-serif; color: var(--ink); letter-spacing:-.02em; }
.fk-top { display:flex; justify-content:space-between; align-items:flex-end; gap:1rem; margin-bottom:1.4rem; flex-wrap:wrap; }
.fk-eyebrow { display:inline-flex; align-items:center; gap:.4rem; font-size:.72rem; font-weight:700; letter-spacing:.12em;
  text-transform:uppercase; color: var(--brand); background: var(--brand-soft); padding:.28rem .65rem; border-radius:999px; }
.fk-title { font-family:'Plus Jakarta Sans', sans-serif; font-size:2.05rem; font-weight:800; letter-spacing:-.03em; color:var(--ink); margin:.55rem 0 0 0; line-height:1.1; }
.fk-subtitle { color: var(--muted); font-size:.98rem; margin-top:.4rem; max-width: 760px; }
.fk-h { font-family:'Plus Jakarta Sans', sans-serif; font-size:1.08rem; font-weight:700; color:var(--ink); margin:1.6rem 0 .8rem 0; display:flex; align-items:center; gap:.55rem; }
.fk-h .ic { width:28px; height:28px; border-radius:9px; background: var(--brand-soft); display:inline-flex; align-items:center; justify-content:center; font-size:.9rem; }
.fk-muted { color: var(--muted); font-size:.82rem; }

/* ---------- Cards ---------- */
.fk-card { background: var(--card); border:1px solid var(--line); border-radius: var(--radius); padding:1.2rem 1.3rem; box-shadow: var(--shadow); }
.fk-kpi { background: var(--card); border:1px solid var(--line); border-radius: var(--radius); padding:1.1rem 1.2rem; box-shadow: var(--shadow); display:flex; gap:.95rem; align-items:center; }
.fk-kpi-ic { width:48px; height:48px; border-radius:14px; display:flex; align-items:center; justify-content:center; font-size:1.35rem; flex-shrink:0; }
.fk-kpi-label { font-size:.76rem; font-weight:600; color:var(--muted); text-transform:uppercase; letter-spacing:.07em; }
.fk-kpi-value { font-family:'Plus Jakarta Sans', sans-serif; font-size:1.75rem; font-weight:800; color:var(--ink); line-height:1.1; margin-top:.15rem; }
.fk-kpi-foot { font-size:.78rem; color:var(--muted); margin-top:.1rem; }

.fk-hero { position:relative; overflow:hidden; border-radius: 24px; padding: 2.1rem 2.3rem; color:#fff; margin-bottom: 1.4rem;
  background:
    radial-gradient(500px 260px at 85% 20%, rgba(255,122,89,.55), transparent 60%),
    radial-gradient(600px 300px at 10% 110%, rgba(34,211,238,.35), transparent 60%),
    linear-gradient(135deg, #1b1840 0%, #3b2a8f 50%, #6d3fd6 100%);
  box-shadow: 0 30px 60px -30px rgba(59,42,143,.7); }
.fk-hero h2 { color:#fff; font-size:1.95rem; font-weight:800; margin:0 0 .5rem 0; line-height:1.15; max-width:680px; }
.fk-hero p { color: rgba(255,255,255,.82); margin:0; font-size:1rem; max-width:640px; }
.fk-hero-pills { display:flex; gap:.5rem; margin-top:1.2rem; flex-wrap:wrap; }
.fk-hero-pill { background: rgba(255,255,255,.12); border:1px solid rgba(255,255,255,.18); padding:.35rem .8rem; border-radius:999px; font-size:.8rem; backdrop-filter: blur(6px); }
.fk-hero-art { position:absolute; right:2.2rem; top:50%; transform:translateY(-50%); font-size:5.2rem; opacity:.95; letter-spacing:-.4rem; filter: drop-shadow(0 12px 24px rgba(0,0,0,.25)); }

/* Score ring */
.fk-ring { --p: 70; --c: var(--brand); width:132px; height:132px; border-radius:50%; margin:0 auto;
  background: conic-gradient(var(--c) calc(var(--p) * 1%), #eef0f7 0); display:flex; align-items:center; justify-content:center; }
.fk-ring > div { width:104px; height:104px; border-radius:50%; background:#fff; display:flex; flex-direction:column; align-items:center; justify-content:center; }
.fk-ring b { font-family:'Plus Jakarta Sans', sans-serif; font-size:1.8rem; font-weight:800; color:var(--ink); line-height:1; }
.fk-ring span { font-size:.7rem; color:var(--muted); text-transform:uppercase; letter-spacing:.08em; margin-top:.2rem; }

/* Badges */
.fk-badge { display:inline-flex; align-items:center; gap:.3rem; padding:.22rem .62rem; border-radius:999px; font-size:.72rem; font-weight:650; white-space:nowrap; }
.fk-badge::before { content:''; width:6px; height:6px; border-radius:50%; background: currentColor; opacity:.9; }
.fk-badge.plain::before { display:none; }
.b-bad { background:var(--bad-bg); color:#d61f45; }
.b-warn { background:var(--warn-bg); color:#b26b00; }
.b-ok { background:var(--ok-bg); color:#05875d; }
.b-info { background:var(--info-bg); color:#0369a1; }
.b-brand { background:var(--brand-soft); color:#4f3fe0; }
.b-grey { background:#f1f2f7; color:#475569; }

/* Item tiles */
.fk-tiles { display:grid; grid-template-columns: repeat(auto-fill, minmax(230px, 1fr)); gap: .9rem; }
.fk-tile { background:#fff; border:1px solid var(--line); border-radius:16px; padding:.95rem 1rem; box-shadow: var(--shadow-sm); position:relative; }
.fk-tile-top { display:flex; align-items:center; gap:.7rem; }
.fk-emoji { width:42px; height:42px; border-radius:12px; display:flex; align-items:center; justify-content:center; font-size:1.35rem; background:#f4f3ff; flex-shrink:0; }
.fk-tile-name { font-weight:700; color:var(--ink); font-size:.95rem; line-height:1.2; }
.fk-tile-meta { font-size:.76rem; color:var(--muted); }
.fk-rank { position:absolute; top:.7rem; right:.8rem; font-size:.7rem; font-weight:700; color:#94a3b8; }
.fk-bar { height:6px; background:#eef0f7; border-radius:99px; overflow:hidden; margin:.75rem 0 .45rem 0; }
.fk-bar > span { display:block; height:100%; border-radius:99px; }
.fk-tile-foot { display:flex; justify-content:space-between; align-items:center; font-size:.76rem; color:var(--muted); }

/* List rows */
.fk-row { display:flex; align-items:center; gap:.8rem; padding:.7rem 0; border-bottom:1px dashed var(--line); }
.fk-row:last-child { border-bottom:none; }
.fk-row-main { flex:1; min-width:0; }
.fk-row-name { font-weight:650; color:var(--ink); font-size:.9rem; }

/* Stepper */
.fk-stepper { display:flex; gap:.6rem; margin: 0 0 1.4rem 0; flex-wrap:wrap; }
.fk-step { flex:1; min-width:150px; display:flex; align-items:center; gap:.65rem; background:#fff; border:1px solid var(--line); border-radius:14px; padding:.7rem .85rem; box-shadow: var(--shadow-sm); }
.fk-step-n { width:30px; height:30px; border-radius:10px; display:flex; align-items:center; justify-content:center; font-weight:800; font-size:.82rem; background:#f1f2f7; color:#64748b; flex-shrink:0; }
.fk-step.done .fk-step-n { background: var(--ok-bg); color: #05875d; }
.fk-step.active { border-color: rgba(109,94,252,.45); box-shadow: 0 0 0 4px rgba(109,94,252,.08); }
.fk-step.active .fk-step-n { background: var(--grad); color:#fff; }
.fk-step b { display:block; font-size:.85rem; color:var(--ink); }
.fk-step span { font-size:.74rem; color:var(--muted); }

/* Recipe cards */
.fk-recipe { background:#fff; border:1px solid var(--line); border-radius:20px; overflow:hidden; box-shadow: var(--shadow); margin-bottom:1.1rem; }
.fk-recipe-head { padding:1.1rem 1.2rem 1rem 1.2rem; position:relative; color:#fff; min-height:118px; }
.fk-recipe-head .em { position:absolute; right:1rem; top:.7rem; font-size:2.6rem; filter: drop-shadow(0 6px 12px rgba(0,0,0,.2)); }
.fk-recipe-type { font-size:.68rem; font-weight:700; letter-spacing:.14em; text-transform:uppercase; opacity:.85; }
.fk-recipe-title { font-family:'Plus Jakarta Sans', sans-serif; font-size:1.18rem; font-weight:800; line-height:1.2; margin-top:.35rem; padding-right:3.4rem; color:#fff; }
.fk-recipe-body { padding: 1rem 1.2rem 1.1rem 1.2rem; }
.fk-recipe-desc { color:var(--ink-2); font-size:.86rem; margin-bottom:.8rem; }
.fk-stats { display:grid; grid-template-columns: repeat(3, 1fr); gap:.5rem; margin-bottom:.85rem; }
.fk-stat { background:#f7f7fc; border-radius:12px; padding:.5rem .6rem; text-align:center; }
.fk-stat b { display:block; font-family:'Plus Jakarta Sans', sans-serif; font-size:1rem; color:var(--ink); }
.fk-stat span { font-size:.68rem; color:var(--muted); text-transform:uppercase; letter-spacing:.06em; }
.fk-chips { display:flex; flex-wrap:wrap; gap:.35rem; margin:.2rem 0 .7rem 0; }
.fk-label { font-size:.7rem; font-weight:700; letter-spacing:.1em; text-transform:uppercase; color:var(--brand); margin:.8rem 0 .35rem 0; }
.fk-recipe ul, .fk-recipe ol { padding-left:1.1rem; margin:0; font-size:.86rem; color:var(--ink-2); }
.fk-recipe li { margin-bottom:.25rem; }
.fk-recipe details { border-top:1px solid var(--line); margin-top:.9rem; padding-top:.7rem; }
.fk-recipe summary { cursor:pointer; font-weight:650; font-size:.86rem; color: var(--brand); list-style:none; }
.fk-recipe summary::-webkit-details-marker { display:none; }
.fk-recipe summary::after { content:' ↓'; }
.fk-recipe details[open] summary::after { content:' ↑'; }
.fk-tip { background: linear-gradient(135deg, #fff7ed, #fff1f2); border:1px solid #ffe1cf; border-radius:12px; padding:.6rem .75rem; font-size:.82rem; color:#9a3412; margin-top:.8rem; }

/* Meal plan */
.fk-day { background:#fff; border:1px solid var(--line); border-radius:18px; box-shadow: var(--shadow); padding:1rem 1.05rem; margin-bottom:1rem; }
.fk-day-head { display:flex; justify-content:space-between; align-items:center; margin-bottom:.75rem; }
.fk-day-num { display:flex; align-items:center; gap:.6rem; }
.fk-day-num .n { width:36px; height:36px; border-radius:11px; background: var(--grad); color:#fff; font-weight:800; display:flex; align-items:center; justify-content:center; font-family:'Plus Jakarta Sans'; }
.fk-day-num b { font-family:'Plus Jakarta Sans'; color:var(--ink); }
.fk-meal { display:flex; gap:.7rem; padding:.6rem .65rem; border-radius:12px; margin-bottom:.4rem; }
.fk-meal.m-b { background:#fff8eb; } .fk-meal.m-l { background:#eefaf5; } .fk-meal.m-d { background:#f2f0ff; }
.fk-meal .mi { font-size:1.15rem; }
.fk-meal-label { font-size:.66rem; letter-spacing:.12em; font-weight:700; text-transform:uppercase; color:var(--muted); }
.fk-meal-name { font-weight:650; font-size:.9rem; color:var(--ink); line-height:1.25; }
.fk-meal-uses { font-size:.74rem; color:var(--muted); margin-top:.1rem; }

/* Preservation */
.fk-pres { background:#fff; border:1px solid var(--line); border-radius:18px; padding:1rem 1.1rem; margin-bottom:.9rem; box-shadow: var(--shadow); }
.fk-pres-head { display:flex; justify-content:space-between; align-items:center; gap:.7rem; }
.fk-pres-grid { display:grid; grid-template-columns: repeat(3, minmax(0,1fr)); gap:.6rem; margin-top:.8rem; }
.fk-pres-cell { background:#f7f7fc; border-radius:12px; padding:.55rem .7rem; font-size:.83rem; color:var(--ink-2); }
.fk-pres-cell b { display:block; font-size:.66rem; text-transform:uppercase; letter-spacing:.09em; color:var(--muted); margin-bottom:.15rem; }

.fk-disclaimer { display:flex; gap:.7rem; align-items:flex-start; background:#fffbeb; border:1px solid #fde7b0; border-radius:14px; padding:.85rem 1rem; color:#854d0e; font-size:.83rem; margin-top:1.6rem; }
.fk-empty { background: #fff; border:1.5px dashed #d8dbea; border-radius: var(--radius); padding:2.6rem 1.5rem; text-align:center; color:var(--muted); }
.fk-empty .em { font-size:2.4rem; margin-bottom:.4rem; }
.fk-empty h4 { margin:0 0 .3rem 0; color:var(--ink); }

/* ---------- Streamlit widgets ---------- */
.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {
  border-radius: 12px; font-weight: 600; border: 1px solid var(--line); padding: .55rem 1.15rem; background:#fff; color:var(--ink);
  box-shadow: var(--shadow-sm); transition: all .15s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover { border-color: rgba(109,94,252,.5); color: var(--brand); }
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"], .stFormSubmitButton > button {
  background: var(--grad); border: none; color: #fff; box-shadow: 0 10px 24px -10px rgba(109,94,252,.8);
}
.stButton > button[kind="primary"]:hover, .stFormSubmitButton > button:hover { color:#fff; filter: brightness(1.05); transform: translateY(-1px); }
.stButton > button:disabled, .stFormSubmitButton > button:disabled { opacity:.5; transform:none; }
[data-testid="stFileUploaderDropzone"] { background: linear-gradient(180deg, #fff, #faf9ff); border: 1.5px dashed #c7c2fb; border-radius: var(--radius); padding: 1.6rem; }
[data-testid="stDataFrame"], [data-testid="stDataEditor"] { border:1px solid var(--line); border-radius: 14px; overflow:hidden; background:#fff; box-shadow: var(--shadow-sm); }
[data-testid="stForm"] { background:#fff; border:1px solid var(--line); border-radius: var(--radius); padding: 1.3rem 1.4rem; box-shadow: var(--shadow); }
.stTabs [data-baseweb="tab-list"] { gap:.3rem; background:#eceef6; padding:.3rem; border-radius:12px; width:fit-content; }
.stTabs [data-baseweb="tab"] { padding:.45rem 1rem; border-radius:9px; font-weight:600; background:transparent; }
.stTabs [aria-selected="true"] { background:#fff !important; color: var(--brand) !important; box-shadow: var(--shadow-sm); }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display:none; }
[data-testid="stExpander"] { background:#fff; border:1px solid var(--line); border-radius:14px; }
[data-testid="stImage"] img { border-radius: 14px; border:1px solid var(--line); box-shadow: var(--shadow-sm); }
[data-baseweb="tag"] { background: var(--brand-soft) !important; }
[data-baseweb="tag"] span { color: #4f3fe0 !important; }
[data-testid="stSlider"] [role="slider"] { background: var(--brand) !important; box-shadow: 0 0 0 4px rgba(109,94,252,.18) !important; }
div[data-baseweb="input"], div[data-baseweb="select"] > div { border-radius: 11px !important; }
[data-testid="stStatusWidget"], [data-testid="stExpanderDetails"] { font-size:.88rem; }

@media (max-width: 1000px) {
  .block-container { padding: 1rem 1rem 2rem 1rem !important; }
  .fk-pres-grid { grid-template-columns: 1fr; }
  .fk-title { font-size: 1.6rem; }
  .fk-hero-art { display:none; }
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def esc(value):
    """HTML-escape text for safe rendering in custom markup."""
    text = "" if value is None else str(value)
    return (text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            .replace('"', "&quot;").replace("'", "&#39;"))


# --------------------------------------------------------------------------------------
# Database (SQLite) — falls back to a temp directory on read-only / ephemeral hosts
# --------------------------------------------------------------------------------------
def _resolve_db_path():
    candidates = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "freshkeep.db"),
                  os.path.join(tempfile.gettempdir(), "freshkeep.db")]
    for path in candidates:
        try:
            conn = sqlite3.connect(path)
            conn.execute("CREATE TABLE IF NOT EXISTS _probe (id INTEGER)")
            conn.commit()
            conn.close()
            return path
        except Exception:
            continue
    return ":memory:"


@st.cache_resource(show_spinner=False)
def get_db():
    path = _resolve_db_path()
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS scans (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            image_count INTEGER,
            item_count INTEGER,
            items_json TEXT
        )""")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS plans (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            household_size INTEGER,
            diet TEXT,
            allergies TEXT,
            days INTEGER,
            inventory_json TEXT,
            plan_json TEXT
        )""")
    conn.commit()
    return conn, path


def db_save_scan(image_count, items):
    try:
        conn, _ = get_db()
        conn.execute("INSERT INTO scans (created_at, image_count, item_count, items_json) VALUES (?,?,?,?)",
                     (datetime.now().isoformat(timespec="seconds"), image_count, len(items), json.dumps(items)))
        conn.commit()
        return True
    except Exception:
        return False


def db_save_plan(prefs, inventory, plan):
    try:
        conn, _ = get_db()
        conn.execute(
            "INSERT INTO plans (created_at, household_size, diet, allergies, days, inventory_json, plan_json) "
            "VALUES (?,?,?,?,?,?,?)",
            (datetime.now().isoformat(timespec="seconds"), prefs["household_size"], ", ".join(prefs["diet"]),
             prefs["allergies"], prefs["days"], json.dumps(inventory), json.dumps(plan)))
        conn.commit()
        return True
    except Exception:
        return False


def db_query(sql, params=()):
    try:
        conn, _ = get_db()
        return pd.read_sql_query(sql, conn, params=params)
    except Exception:
        return pd.DataFrame()


def db_delete_all():
    try:
        conn, _ = get_db()
        conn.execute("DELETE FROM scans")
        conn.execute("DELETE FROM plans")
        conn.commit()
        return True
    except Exception:
        return False


# --------------------------------------------------------------------------------------
# Session state
# --------------------------------------------------------------------------------------
INVENTORY_COLUMNS = ["name", "category", "quantity", "unit", "freshness", "shelf_life_days", "storage", "notes"]

DEFAULT_STATE = {
    "page": "Dashboard",
    "detected": [],            # raw validated detection output (Stage 1)
    "draft_df": None,          # DataFrame shown in editor
    "editor_version": 0,       # bump to reset editor widget
    "inventory": [],           # human-confirmed inventory
    "inventory_confirmed": False,
    "plan": None,              # validated Stage 2 output
    "plan_meta": None,
    "prefs": {
        "household_size": 2,
        "diet": ["No restriction"],
        "allergies": "",
        "days": 3,
        "cuisine": "Any",
        "skill": "Intermediate",
    },
    "last_scan_info": None,
    "previews": [],
    "model_used": None,
}
for _k, _v in DEFAULT_STATE.items():
    if _k not in st.session_state:
        st.session_state[_k] = json.loads(json.dumps(_v)) if isinstance(_v, (dict, list)) else _v


# --------------------------------------------------------------------------------------
# Gemini helpers
# --------------------------------------------------------------------------------------
class GeminiError(Exception):
    pass


@st.cache_resource(show_spinner=False)
def get_client(api_key):
    return genai.Client(api_key=api_key)


def gemini_ready():
    return genai is not None and bool(API_KEY)


def _extract_json(text):
    """Parse JSON from a model response, tolerating code fences or stray prose."""
    if not text:
        raise ValueError("Empty response from model.")
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            return json.loads(cleaned[start:end + 1])
        raise


def _is_model_not_found(exc):
    msg = str(exc).lower()
    return ("404" in msg or "not_found" in msg or "not found" in msg) and "model" in msg


def call_gemini_json(contents, validator, temperature=0.3, max_attempts=MAX_ATTEMPTS, status=None):
    """
    Call Gemini expecting JSON. Each attempt: generate -> parse -> validate.
    Retries up to max_attempts with corrective feedback. Falls back across Flash
    models if the configured model is unavailable.
    """
    if genai is None:
        raise GeminiError(f"google-genai SDK could not be imported: {GENAI_IMPORT_ERROR}")
    if not API_KEY:
        raise GeminiError("GEMINI_API_KEY is missing. Add it in Streamlit Secrets.")

    client = get_client(API_KEY)
    models = [MODEL_NAME] + [m for m in FALLBACK_MODELS if m != MODEL_NAME]
    model_idx = 0
    last_error = "Unknown error"
    feedback = None

    attempt = 0
    while attempt < max_attempts:
        attempt += 1
        model = models[model_idx]
        if status is not None:
            status.write(f"Attempt {attempt} of {max_attempts} · model `{model}`")
        request = list(contents)
        if feedback:
            request.append(
                "Your previous response was rejected for this reason: " + feedback +
                "\nReturn ONLY a corrected JSON object that follows the schema exactly."
            )
        try:
            response = client.models.generate_content(
                model=model,
                contents=request,
                config=genai_types.GenerateContentConfig(
                    temperature=temperature,
                    response_mime_type="application/json",
                ),
            )
            text = getattr(response, "text", None)
            data = _extract_json(text)
            validated = validator(data)
            st.session_state.model_used = model
            return validated, attempt
        except (json.JSONDecodeError, ValueError, KeyError, TypeError) as exc:
            last_error = f"Malformed or invalid JSON: {exc}"
            feedback = str(exc)[:400]
        except Exception as exc:  # API / network errors
            if _is_model_not_found(exc) and model_idx < len(models) - 1:
                model_idx += 1
                attempt -= 1  # a missing model does not consume an attempt
                last_error = f"Model `{model}` unavailable; trying `{models[model_idx]}`."
                continue
            msg = str(exc)
            low = msg.lower()
            if "api key" in low or "api_key" in low or "permission" in low or "401" in low or "403" in low:
                raise GeminiError("The Gemini API rejected the key. Check GEMINI_API_KEY in Streamlit Secrets.")
            if "429" in low or "quota" in low or "resource_exhausted" in low:
                last_error = "Rate limit or quota reached on the Gemini API."
                time.sleep(2 * attempt)
            else:
                last_error = f"Gemini API error: {msg[:300]}"
                time.sleep(1)
            feedback = None
    raise GeminiError(f"Could not get a valid response after {max_attempts} attempts. Last error: {last_error}")


# --------------------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------------------
def _num(value, default=0.0, lo=None, hi=None):
    try:
        if isinstance(value, str):
            m = re.search(r"-?\d+(\.\d+)?", value)
            value = float(m.group()) if m else default
        out = float(value)
    except Exception:
        out = default
    if out != out:  # NaN
        out = default
    if lo is not None:
        out = max(lo, out)
    if hi is not None:
        out = min(hi, out)
    return out


def _str(value, default=""):
    if value is None:
        return default
    text = str(value).strip()
    return text if text else default


def _list_of_str(value):
    if isinstance(value, list):
        return [_str(v) for v in value if _str(v)]
    if isinstance(value, str) and value.strip():
        return [s.strip() for s in re.split(r"[\n;]+", value) if s.strip()]
    return []


def _norm_choice(value, options, default):
    text = _str(value).lower()
    for opt in options:
        if text == opt.lower():
            return opt
    for opt in options:
        if text and (text in opt.lower() or opt.lower() in text):
            return opt
    return default


def _norm_freshness(value):
    text = _str(value).lower()
    if any(w in text for w in ["spoil", "rotten", "mould", "mold", "bad", "expired", "unsafe"]):
        return "Spoiled"
    if any(w in text for w in ["soon", "ripe", "wilting", "aging", "ageing", "fair", "moderate"]):
        return "Use Soon"
    if "good" in text:
        return "Good"
    if "fresh" in text or "excellent" in text:
        return "Fresh"
    return _norm_choice(value, FRESHNESS_LEVELS, "Good")


def validate_detection(data):
    if not isinstance(data, dict):
        raise ValueError("Top-level JSON must be an object with an 'items' array.")
    items = data.get("items")
    if not isinstance(items, list):
        raise ValueError("Missing 'items' array.")
    cleaned = []
    for raw in items:
        if not isinstance(raw, dict):
            continue
        name = _str(raw.get("name"))
        if not name:
            continue
        freshness = _norm_freshness(raw.get("freshness"))
        shelf = int(round(_num(raw.get("shelf_life_days"), 3, 0, 365)))
        if freshness == "Spoiled":
            shelf = 0
        cleaned.append({
            "name": name.title()[:60],
            "category": _norm_choice(raw.get("category"), CATEGORIES, "Other"),
            "quantity": round(_num(raw.get("quantity"), 1, 0, 10000), 2),
            "unit": _str(raw.get("unit"), "pcs")[:20],
            "freshness": freshness,
            "shelf_life_days": shelf,
            "storage": _str(raw.get("storage"), "Refrigerator")[:40],
            "confidence": round(_num(raw.get("confidence"), 0.7, 0, 1), 2),
            "notes": _str(raw.get("visual_notes") or raw.get("notes"))[:160],
        })
    # Merge duplicates detected across multiple images
    merged = {}
    for it in cleaned:
        key = (it["name"].lower(), it["unit"].lower(), it["freshness"] == "Spoiled")
        if key in merged:
            prev = merged[key]
            prev["quantity"] = round(prev["quantity"] + it["quantity"], 2)
            prev["shelf_life_days"] = min(prev["shelf_life_days"], it["shelf_life_days"])
            if FRESHNESS_LEVELS.index(it["freshness"]) > FRESHNESS_LEVELS.index(prev["freshness"]):
                prev["freshness"] = it["freshness"]
            prev["confidence"] = max(prev["confidence"], it["confidence"])
        else:
            merged[key] = dict(it)
    result = {
        "items": list(merged.values()),
        "image_quality": _str(data.get("image_quality"), "Not reported"),
        "summary": _str(data.get("summary"), ""),
        "non_food_ignored": _list_of_str(data.get("non_food_ignored")),
    }
    return result


def validate_plan(data, days, allowed_names, spoiled_names):
    if not isinstance(data, dict):
        raise ValueError("Top-level JSON must be an object.")
    recipes_raw = data.get("recipes")
    if not isinstance(recipes_raw, list) or not recipes_raw:
        raise ValueError("'recipes' must be a non-empty array.")
    recipes = []
    for r in recipes_raw:
        if not isinstance(r, dict) or not _str(r.get("name")):
            continue
        ingredients = []
        for ing in r.get("ingredients", []) or []:
            if isinstance(ing, dict):
                item = _str(ing.get("item") or ing.get("name"))
                if item:
                    ingredients.append({
                        "item": item,
                        "amount": _str(ing.get("amount") or ing.get("quantity"), "as needed"),
                        "from_inventory": bool(ing.get("from_inventory", True)),
                    })
            elif _str(ing):
                ingredients.append({"item": _str(ing), "amount": "as needed", "from_inventory": True})
        steps = _list_of_str(r.get("instructions") or r.get("steps"))
        if not ingredients or not steps:
            raise ValueError(f"Recipe '{r.get('name')}' must include ingredients and instructions.")
        for ing in ingredients:
            if ing["item"].lower() in spoiled_names:
                raise ValueError(f"Recipe '{r.get('name')}' uses spoiled item '{ing['item']}'. Remove it.")
        recipes.append({
            "name": _str(r.get("name"))[:80],
            "description": _str(r.get("description"))[:300],
            "meal_type": _str(r.get("meal_type"), "Any"),
            "prep_time_min": int(_num(r.get("prep_time_min") or r.get("prep_time"), 10, 0, 600)),
            "cook_time_min": int(_num(r.get("cook_time_min") or r.get("cook_time"), 15, 0, 900)),
            "servings": int(_num(r.get("servings"), 2, 1, 50)),
            "difficulty": _str(r.get("difficulty"), "Easy"),
            "priority_items_used": _list_of_str(r.get("priority_items_used")),
            "ingredients": ingredients,
            "instructions": steps,
            "zero_waste_tip": _str(r.get("zero_waste_tip")),
            "diet_tags": _list_of_str(r.get("diet_tags")),
        })
    if not recipes:
        raise ValueError("No valid recipes were returned.")

    plan_raw = data.get("meal_plan")
    if not isinstance(plan_raw, list) or not plan_raw:
        raise ValueError("'meal_plan' must be a non-empty array of day objects.")
    meal_plan = []
    for i, d in enumerate(plan_raw[:days]):
        if not isinstance(d, dict):
            continue
        day = {"day": int(_num(d.get("day"), i + 1, 1, 14))}
        for meal in ("breakfast", "lunch", "dinner"):
            m = d.get(meal) or {}
            if isinstance(m, str):
                m = {"dish": m}
            day[meal] = {
                "dish": _str(m.get("dish") or m.get("name"), "Chef's choice"),
                "uses": _list_of_str(m.get("uses") or m.get("ingredients_used")),
                "note": _str(m.get("note")),
            }
        meal_plan.append(day)
    if len(meal_plan) < days:
        raise ValueError(f"'meal_plan' must contain exactly {days} days; got {len(meal_plan)}.")

    preservation = []
    for p in data.get("preservation", []) or []:
        if isinstance(p, dict) and _str(p.get("item")):
            preservation.append({
                "item": _str(p.get("item")),
                "method": _str(p.get("method"), "Refrigerate"),
                "storage": _str(p.get("storage") or p.get("how")),
                "extends_by": _str(p.get("extends_by") or p.get("extended_shelf_life"), "—"),
                "tip": _str(p.get("tip")),
            })

    shopping = []
    for s in data.get("shopping_list", []) or []:
        if isinstance(s, dict) and _str(s.get("item")):
            shopping.append({
                "item": _str(s.get("item")),
                "quantity": _str(s.get("quantity"), "—"),
                "category": _norm_choice(s.get("category"), CATEGORIES, "Other"),
                "reason": _str(s.get("reason")),
                "priority": _norm_choice(s.get("priority"), ["High", "Medium", "Low"], "Medium"),
            })
        elif _str(s):
            shopping.append({"item": _str(s), "quantity": "—", "category": "Other", "reason": "", "priority": "Medium"})

    return {
        "summary": _str(data.get("summary")),
        "recipes": recipes,
        "meal_plan": meal_plan,
        "preservation": preservation,
        "shopping_list": shopping,
        "waste_reduction_tips": _list_of_str(data.get("waste_reduction_tips")),
        "safety_notes": _list_of_str(data.get("safety_notes")),
    }


# --------------------------------------------------------------------------------------
# Image preprocessing
# --------------------------------------------------------------------------------------
def preprocess_image(uploaded_file):
    """Validate, orient, convert to RGB and downscale an uploaded image."""
    size_mb = uploaded_file.size / (1024 * 1024)
    if size_mb > MAX_UPLOAD_MB:
        raise ValueError(f"{uploaded_file.name}: file is {size_mb:.1f} MB (limit {MAX_UPLOAD_MB} MB).")
    try:
        raw = uploaded_file.getvalue()
        img = Image.open(io.BytesIO(raw))
        img.verify()
        img = Image.open(io.BytesIO(raw))
        img = ImageOps.exif_transpose(img)
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise ValueError(f"{uploaded_file.name}: not a valid image ({exc}).")
    if img.mode not in ("RGB",):
        background = Image.new("RGB", img.size, (255, 255, 255))
        if img.mode in ("RGBA", "LA", "P"):
            img = img.convert("RGBA")
            background.paste(img, mask=img.split()[-1])
            img = background
        else:
            img = img.convert("RGB")
    if min(img.size) < 64:
        raise ValueError(f"{uploaded_file.name}: image is too small to analyse ({img.size[0]}×{img.size[1]}).")
    img.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE), Image.LANCZOS)
    return img


# --------------------------------------------------------------------------------------
# Prompts
# --------------------------------------------------------------------------------------
DETECTION_PROMPT = f"""You are FreshKeep's food-recognition engine. You are given {{n}} photo(s) of a refrigerator,
pantry or grocery haul. Identify every distinct FOOD item that is clearly visible.

For each item estimate:
- name: common specific name (e.g. "Tomato", "Paneer", "Spinach")
- category: one of {CATEGORIES}
- quantity: numeric estimate of how much is visible
- unit: one of pcs, g, kg, ml, L, bunch, pack, bottle, cup, dozen
- freshness: one of Fresh, Good, Use Soon, Spoiled — based ONLY on visible cues (colour, wilting, bruising, mould, packaging)
- shelf_life_days: integer estimate of remaining safe shelf life in days given current visible condition and typical storage (0 if Spoiled)
- storage: Refrigerator, Freezer, Pantry or Counter
- confidence: 0.0–1.0 confidence in the identification
- visual_notes: short note on visible condition

Rules:
- Ignore non-food objects; list any notable ones in non_food_ignored.
- Do not invent items that are not visible. If the same item appears in multiple images, report it once with combined quantity.
- Mark items with visible mould, rot, sliminess or severe discolouration as Spoiled.
- If no food is visible, return an empty items array.

Return ONLY JSON with this exact schema:
{{{{
  "items": [{{{{"name": str, "category": str, "quantity": number, "unit": str, "freshness": str,
              "shelf_life_days": int, "storage": str, "confidence": number, "visual_notes": str}}}}],
  "image_quality": str,
  "non_food_ignored": [str],
  "summary": str
}}}}
"""


def build_plan_prompt(prioritised, spoiled, prefs):
    days = prefs["days"]
    n_recipes = min(max(4, days + 2), 8)
    inv_lines = "\n".join(
        f"{i + 1}. {it['name']} — {it['quantity']} {it['unit']} | {it['category']} | freshness: {it['freshness']} | "
        f"expires in ~{it['shelf_life_days']} day(s) | priority: {it['urgency']}"
        for i, it in enumerate(prioritised)
    )
    spoiled_line = ", ".join(spoiled) if spoiled else "None"
    return f"""You are FreshKeep's zero-waste meal planning engine.

HOUSEHOLD
- Household size: {prefs['household_size']} people
- Dietary preferences: {', '.join(prefs['diet'])}
- Allergies / ingredients to strictly avoid: {prefs['allergies'] or 'None'}
- Preferred cuisine: {prefs['cuisine']}
- Cooking skill: {prefs['skill']}
- Planning duration: {days} day(s)

CONFIRMED INVENTORY — sorted by Earliest Expiry First (item 1 expires first):
{inv_lines}

EXCLUDED (visibly spoiled — must NEVER appear in any recipe or meal): {spoiled_line}

TASK
1. Create {n_recipes} zero-waste recipes. Use the highest-priority (earliest-expiring) items first and in larger
   amounts. Every Critical item must appear in at least one recipe. Basic staples (salt, oil, water, common spices)
   may be assumed; mark any other non-inventory ingredient with from_inventory=false.
2. Each recipe needs detailed step-by-step instructions (at least 5 steps), prep_time_min, cook_time_min and servings
   scaled to the household size.
3. Build a {days}-day meal plan (breakfast, lunch, dinner each day). Schedule dishes that use the most urgent items
   on the earliest days. Reuse leftovers creatively to avoid waste.
4. Give preservation recommendations for items that will not be used within their remaining shelf life or that
   benefit from better storage (method, how to store, how long it extends shelf life, a tip).
5. Produce a shopping-gap list of items needed to complete the plan that are NOT in inventory, with quantity,
   category, reason and priority (High/Medium/Low).
6. Strictly respect dietary preferences and allergies. Never include allergens or spoiled items.
7. Add short food-safety notes.

Return ONLY JSON with this exact schema:
{{
  "summary": str,
  "recipes": [{{
     "name": str, "description": str, "meal_type": "Breakfast|Lunch|Dinner|Snack",
     "prep_time_min": int, "cook_time_min": int, "servings": int, "difficulty": "Easy|Medium|Hard",
     "priority_items_used": [str],
     "ingredients": [{{"item": str, "amount": str, "from_inventory": bool}}],
     "instructions": [str],
     "zero_waste_tip": str,
     "diet_tags": [str]
  }}],
  "meal_plan": [{{
     "day": int,
     "breakfast": {{"dish": str, "uses": [str], "note": str}},
     "lunch": {{"dish": str, "uses": [str], "note": str}},
     "dinner": {{"dish": str, "uses": [str], "note": str}}
  }}],
  "preservation": [{{"item": str, "method": str, "storage": str, "extends_by": str, "tip": str}}],
  "shopping_list": [{{"item": str, "quantity": str, "category": str, "reason": str, "priority": "High|Medium|Low"}}],
  "waste_reduction_tips": [str],
  "safety_notes": [str]
}}
The meal_plan array must contain exactly {days} day objects numbered 1 to {days}.
"""


# --------------------------------------------------------------------------------------
# Earliest Expiry First prioritisation
# --------------------------------------------------------------------------------------
FRESHNESS_PENALTY = {"Fresh": 0, "Good": 0.5, "Use Soon": 1.5, "Spoiled": 99}


def urgency_label(days, freshness):
    if freshness == "Spoiled":
        return "Spoiled"
    if days <= 2 or (freshness == "Use Soon" and days <= 3):
        return "Critical"
    if days <= 5:
        return "Use Soon"
    return "Fresh"


def eef_prioritise(items):
    """
    Earliest Expiry First:
      1. Exclude visibly spoiled items.
      2. Effective days = shelf_life_days − freshness penalty.
      3. Sort ascending by effective days, then by quantity (larger first) so more stock is used sooner.
    Returns (prioritised_items, spoiled_names).
    """
    usable, spoiled = [], []
    for it in items:
        it = dict(it)
        it["shelf_life_days"] = int(_num(it.get("shelf_life_days"), 3, 0, 365))
        it["quantity"] = _num(it.get("quantity"), 1, 0)
        fr = it.get("freshness", "Good")
        if fr == "Spoiled":
            spoiled.append(it["name"])
            continue
        it["effective_days"] = round(max(0.0, it["shelf_life_days"] - FRESHNESS_PENALTY.get(fr, 0.5)), 1)
        it["urgency"] = urgency_label(it["shelf_life_days"], fr)
        it["expiry_date"] = (date.today() + timedelta(days=it["shelf_life_days"])).isoformat()
        usable.append(it)
    usable.sort(key=lambda x: (x["effective_days"], -x["quantity"], x["name"]))
    for rank, it in enumerate(usable, start=1):
        it["rank"] = rank
    return usable, spoiled


# --------------------------------------------------------------------------------------
# UI components
# --------------------------------------------------------------------------------------
CATEGORY_EMOJI = {
    "Fruits": "🍎", "Vegetables": "🥦", "Dairy": "🧀", "Meat & Poultry": "🍗", "Seafood": "🐟", "Eggs": "🥚",
    "Grains & Bakery": "🍞", "Legumes & Pulses": "🫘", "Condiments & Sauces": "🫙", "Beverages": "🧃",
    "Snacks": "🍪", "Frozen": "🧊", "Herbs & Spices": "🌿", "Leftovers": "🍱", "Other": "🛒",
}
CATEGORY_TINT = {
    "Fruits": "#ffeef0", "Vegetables": "#e9f9f1", "Dairy": "#fff7e0", "Meat & Poultry": "#ffeee8",
    "Seafood": "#e6f5fd", "Eggs": "#fff8e6", "Grains & Bakery": "#fbf1e4", "Legumes & Pulses": "#f3efe6",
    "Condiments & Sauces": "#fdecef", "Beverages": "#eaf6ff", "Snacks": "#fbf0e6", "Frozen": "#eaf4ff",
    "Herbs & Spices": "#ecf8ec", "Leftovers": "#f1f0ff", "Other": "#f1f2f7",
}
URGENCY_COLOR = {"Critical": "#f43f5e", "Use Soon": "#f59e0b", "Fresh": "#10b981", "Spoiled": "#94a3b8"}
MEAL_GRADIENTS = {
    "Breakfast": "linear-gradient(135deg,#ff9a62 0%,#ff6a88 100%)",
    "Lunch": "linear-gradient(135deg,#12c2a0 0%,#3a7bd5 100%)",
    "Dinner": "linear-gradient(135deg,#6d5efc 0%,#b55cf6 100%)",
    "Snack": "linear-gradient(135deg,#f7b733 0%,#fc4a1a 100%)",
}
MEAL_EMOJI = {"Breakfast": "🥞", "Lunch": "🥗", "Dinner": "🍲", "Snack": "🥨"}


def badge(text, tone, plain=False):
    return f'<span class="fk-badge b-{tone}{" plain" if plain else ""}">{esc(text)}</span>'


def freshness_badge(freshness):
    tone = {"Fresh": "ok", "Good": "info", "Use Soon": "warn", "Spoiled": "bad"}.get(freshness, "grey")
    return badge(freshness, tone)


def urgency_badge(urgency):
    tone = {"Critical": "bad", "Use Soon": "warn", "Fresh": "ok", "Spoiled": "grey"}.get(urgency, "grey")
    return badge(urgency, tone)


def page_header(title, subtitle, eyebrow=None, right_html=""):
    eb = f'<span class="fk-eyebrow">{esc(eyebrow)}</span>' if eyebrow else ""
    st.markdown(f'<div class="fk-top"><div>{eb}<div class="fk-title">{esc(title)}</div>'
                f'<div class="fk-subtitle">{esc(subtitle)}</div></div><div>{right_html}</div></div>',
                unsafe_allow_html=True)


def section(title, icon="•"):
    st.markdown(f'<div class="fk-h"><span class="ic">{icon}</span>{esc(title)}</div>', unsafe_allow_html=True)


def kpi(label, value, foot="", icon="📦", tint="#efedff"):
    st.markdown(f'<div class="fk-kpi"><div class="fk-kpi-ic" style="background:{tint}">{icon}</div><div>'
                f'<div class="fk-kpi-label">{esc(label)}</div><div class="fk-kpi-value">{esc(value)}</div>'
                f'<div class="fk-kpi-foot">{esc(foot)}</div></div></div>', unsafe_allow_html=True)


def empty_state(title, text, emoji="🧺"):
    st.markdown(f'<div class="fk-empty"><div class="em">{emoji}</div><h4>{esc(title)}</h4><div>{esc(text)}</div></div>',
                unsafe_allow_html=True)


def disclaimer():
    st.markdown(
        '<div class="fk-disclaimer"><div style="font-size:1.1rem">🛡️</div><div><b>Food-safety notice.</b> Freshness '
        'and shelf-life values are AI estimates from visible cues only and cannot detect bacteria, toxins or '
        'allergens. Check smell, texture, packaging dates and storage history before eating. Visibly spoiled items '
        'are automatically excluded from every recipe. When in doubt, throw it out.</div></div>',
        unsafe_allow_html=True)


def stepper(active):
    inv = st.session_state.inventory
    steps = [
        ("Scan", "Upload photos", bool(st.session_state.detected) or bool(inv)),
        ("Review", "Confirm inventory", st.session_state.inventory_confirmed),
        ("Plan", "Generate with Gemini", st.session_state.plan is not None),
        ("Act", "Cook · preserve · shop", st.session_state.plan is not None),
    ]
    html = ""
    for i, (t, d, done) in enumerate(steps, start=1):
        cls = "active" if i == active else ("done" if done else "")
        mark = "✓" if done and i != active else str(i)
        html += f'<div class="fk-step {cls}"><div class="fk-step-n">{mark}</div><div><b>{t}</b><span>{d}</span></div></div>'
    st.markdown(f'<div class="fk-stepper">{html}</div>', unsafe_allow_html=True)


def freshness_score(prioritised, spoiled_count):
    """0–100 kitchen health score: average remaining life weighted, penalised by spoilage."""
    total = len(prioritised) + spoiled_count
    if total == 0:
        return 0
    life = sum(min(it["shelf_life_days"], 10) / 10 for it in prioritised)
    return int(round(100 * life / total))


def item_tiles(items, limit=None):
    html = ""
    for it in items[:limit] if limit else items:
        cat = it.get("category", "Other")
        days = it.get("shelf_life_days", 0)
        urg = it.get("urgency") or urgency_label(days, it.get("freshness", "Good"))
        pct = max(5, min(100, int(days / 10 * 100)))
        rank = f'<div class="fk-rank">#{it["rank"]}</div>' if it.get("rank") else ""
        html += (f'<div class="fk-tile">{rank}<div class="fk-tile-top">'
                 f'<div class="fk-emoji" style="background:{CATEGORY_TINT.get(cat, "#f1f2f7")}">{CATEGORY_EMOJI.get(cat, "🛒")}</div>'
                 f'<div><div class="fk-tile-name">{esc(it["name"])}</div>'
                 f'<div class="fk-tile-meta">{esc(it["quantity"])} {esc(it["unit"])} · {esc(cat)}</div></div></div>'
                 f'<div class="fk-bar"><span style="width:{pct}%;background:{URGENCY_COLOR.get(urg, "#94a3b8")}"></span></div>'
                 f'<div class="fk-tile-foot"><span>{"Discard" if urg == "Spoiled" else f"~{days} day(s) left"}</span>'
                 f'{urgency_badge(urg)}</div></div>')
    st.markdown(f'<div class="fk-tiles">{html}</div>', unsafe_allow_html=True)


def go(page):
    """Queue a navigation change; applied before the sidebar radio is drawn on the next run."""
    st.session_state.page = page
    st.session_state["_goto"] = page


def items_to_df(items):
    rows = [{c: it.get(c, "") for c in INVENTORY_COLUMNS} for it in items]
    df = pd.DataFrame(rows, columns=INVENTORY_COLUMNS)
    if not df.empty:
        df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce").fillna(1.0).astype(float)
        df["shelf_life_days"] = pd.to_numeric(df["shelf_life_days"], errors="coerce").fillna(3).astype(int)
    else:
        df = df.astype({"quantity": float, "shelf_life_days": int})
    return df


def df_to_items(df):
    items = []
    for _, row in df.iterrows():
        name = _str(row.get("name"))
        if not name or name.lower() == "nan":
            continue
        fr = row.get("freshness") if row.get("freshness") in FRESHNESS_LEVELS else "Good"
        days = int(_num(row.get("shelf_life_days"), 3, 0, 365))
        items.append({
            "name": name.title(),
            "category": row.get("category") if row.get("category") in CATEGORIES else "Other",
            "quantity": round(_num(row.get("quantity"), 1, 0), 2),
            "unit": _str(row.get("unit"), "pcs"),
            "freshness": fr,
            "shelf_life_days": 0 if fr == "Spoiled" else days,
            "storage": _str(row.get("storage"), "Refrigerator"),
            "notes": "" if _str(row.get("notes")).lower() == "nan" else _str(row.get("notes")),
        })
    return items


def expiry_bars(prioritised, limit=10):
    """Horizontal use-first timeline rendered as HTML bars (Earliest Expiry First order)."""
    rows = prioritised[:limit]
    if not rows:
        return ""
    top = max(max(r["shelf_life_days"] for r in rows), 1)
    html = ""
    for r in rows:
        pct = max(4, int(r["shelf_life_days"] / top * 100))
        color = URGENCY_COLOR.get(r["urgency"], "#94a3b8")
        html += (f'<div style="display:grid;grid-template-columns:150px 1fr 70px 92px;gap:.8rem;align-items:center;'
                 f'padding:.45rem 0">'
                 f'<div class="fk-row-name" style="white-space:nowrap;overflow:hidden;text-overflow:ellipsis">'
                 f'{CATEGORY_EMOJI.get(r["category"], "🛒")} {esc(r["name"])}</div>'
                 f'<div style="background:#eef0f7;border-radius:99px;height:12px;overflow:hidden">'
                 f'<div style="width:{pct}%;height:100%;border-radius:99px;background:linear-gradient(90deg,{color}cc,{color})">'
                 f'</div></div><div class="fk-muted" style="text-align:right">{r["shelf_life_days"]} day(s)</div>'
                 f'<div style="text-align:right">{urgency_badge(r["urgency"])}</div></div>')
    return f'<div class="fk-card">{html}</div>'


def chart_categories(items):
    s = pd.Series([i["category"] for i in items]).value_counts()
    df = s.rename_axis("Category").reset_index(name="Items")
    if df.empty:
        return None
    palette = ["#6d5efc", "#b55cf6", "#ff7a59", "#22d3ee", "#10b981", "#f59e0b", "#f43f5e", "#0ea5e9",
               "#a3e635", "#e879f9", "#fb923c", "#64748b", "#14b8a6", "#facc15", "#94a3b8"]
    return (alt.Chart(df).mark_arc(innerRadius=48, outerRadius=88, cornerRadius=5, padAngle=0.02)
            .encode(theta="Items:Q",
                    color=alt.Color("Category:N", scale=alt.Scale(range=palette),
                                    legend=alt.Legend(orient="right", title=None, labelFont="Inter",
                                                      labelColor="#475569")),
                    tooltip=["Category", "Items"])
            .properties(height=200)
            .configure_view(strokeWidth=0))


# --------------------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------------------
NAV_ITEMS = {
    "Dashboard": "🏠   Overview",
    "Scan Food": "📸   Scan food",
    "Inventory": "🧺   Inventory",
    "Meal Planner": "✨   AI meal planner",
    "Recipes": "🍳   Recipes",
    "Preservation": "🧊   Preservation",
    "Shopping List": "🛍️   Shopping list",
    "History": "🕘   History",
}

if "_goto" in st.session_state:
    st.session_state.nav = st.session_state.pop("_goto")
if "nav" not in st.session_state:
    st.session_state.nav = st.session_state.page

with st.sidebar:
    st.markdown(
        f'<div class="fk-brand"><div class="fk-logo">🥑</div><div>'
        f'<div class="fk-brand-name">{APP_NAME}</div><div class="fk-brand-sub">Zero-waste AI kitchen</div></div></div>'
        f'<div class="fk-navcap">Workspace</div>', unsafe_allow_html=True)
    selected = st.radio("Navigation", list(NAV_ITEMS.keys()), key="nav",
                        format_func=lambda k: NAV_ITEMS[k], label_visibility="collapsed")
    st.session_state.page = selected
    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)

    inv_n = len(st.session_state.inventory)
    status_color = "#34d399" if gemini_ready() else "#fbbf24"
    status_text = "Gemini connected" if gemini_ready() else "API key missing"
    model_text = st.session_state.model_used or MODEL_NAME
    n_recipes = len(st.session_state.plan["recipes"]) if st.session_state.plan else 0
    st.markdown(
        f'<div class="fk-side-card"><div><span class="fk-dot" style="background:{status_color}"></span>'
        f'<b>{esc(status_text)}</b></div><div style="opacity:.6;font-size:.74rem;margin:.15rem 0 .5rem 1.1rem">'
        f'{esc(model_text)}</div>'
        f'<div class="fk-side-stat"><span>Inventory</span><b>{inv_n} items</b></div>'
        f'<div class="fk-side-stat"><span>Status</span><b>{"Confirmed" if st.session_state.inventory_confirmed else "Draft"}</b></div>'
        f'<div class="fk-side-stat"><span>Recipes</span><b>{n_recipes}</b></div></div>',
        unsafe_allow_html=True)
    st.markdown("<div style='height:.8rem'></div>", unsafe_allow_html=True)
    if st.button("↺  Start new session", width="stretch"):
        for _k, _v in DEFAULT_STATE.items():
            if _k == "page":
                continue
            st.session_state[_k] = json.loads(json.dumps(_v)) if isinstance(_v, (dict, list)) else _v
        st.session_state.editor_version += 1
        st.rerun()
    st.markdown("<div style='font-size:.7rem;opacity:.45;margin-top:1.2rem;line-height:1.5'>Multimodal GenAI System<br>"
                "B.Tech Final-Year Project</div>", unsafe_allow_html=True)

page = st.session_state.page

if genai is None:
    st.error(f"The google-genai package failed to import: {GENAI_IMPORT_ERROR}. Check requirements.txt.")
elif not API_KEY:
    st.warning("**GEMINI_API_KEY is not set.** In Streamlit Community Cloud open *App settings → Secrets* and add:\n\n"
               "```toml\nGEMINI_API_KEY = \"your-key\"\nGEMINI_MODEL = \"gemini-flash-latest\"\n```")


# --------------------------------------------------------------------------------------
# Pages
# --------------------------------------------------------------------------------------
def page_dashboard():
    inv = st.session_state.inventory
    plan = st.session_state.plan
    prioritised, spoiled = eef_prioritise(inv) if inv else ([], [])
    critical = [i for i in prioritised if i["urgency"] == "Critical"]
    hour = datetime.now().hour
    greet = "Good morning" if hour < 12 else ("Good afternoon" if hour < 17 else "Good evening")

    page_header(f"{greet} 👋", "Here's what's happening in your kitchen today.",
                eyebrow=datetime.now().strftime("%A · %d %B %Y"))

    if not inv:
        st.markdown(
            '<div class="fk-hero"><div class="fk-hero-art">🥕🧀🍅</div>'
            '<h2>Snap your fridge. Cook smarter. Waste nothing.</h2>'
            '<p>FreshKeep uses Gemini multimodal AI to recognise your groceries from photos, estimate how fresh they '
            'are, and plan meals that use the food expiring soonest first.</p>'
            '<div class="fk-hero-pills"><span class="fk-hero-pill">📸 Image recognition</span>'
            '<span class="fk-hero-pill">⏱ Earliest-Expiry-First</span><span class="fk-hero-pill">🍳 AI recipes</span>'
            '<span class="fk-hero-pill">🛍️ Shopping gaps</span></div></div>', unsafe_allow_html=True)
        c1, c2, _ = st.columns([1, 1, 3])
        with c1:
            if st.button("📸  Scan your fridge", type="primary", width="stretch"):
                go("Scan Food")
                st.rerun()
        with c2:
            if st.button("✍️  Add items manually", width="stretch"):
                go("Inventory")
                st.rerun()
        st.write("")
        section("How FreshKeep works", "⚙️")
        stepper(1)
        disclaimer()
        return

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi("Items tracked", len(inv), "Confirmed" if st.session_state.inventory_confirmed else "Draft inventory",
            "🧺", "#efedff")
    with c2:
        kpi("Use within 48h", len(critical), "Critical priority", "⏰", "#ffe8ec")
    with c3:
        kpi("Spoiled", len(spoiled), "Excluded from recipes", "🚫", "#f1f2f7")
    with c4:
        kpi("AI recipes", len(plan["recipes"]) if plan else 0,
            f"{len(plan['meal_plan'])}-day plan ready" if plan else "Generate a plan", "🍳", "#fff4dd")

    left, right = st.columns([1.7, 1], gap="large")
    with left:
        section("Use-first timeline", "⏱")
        bars = expiry_bars(prioritised)
        if bars:
            st.markdown(bars, unsafe_allow_html=True)
        else:
            empty_state("Nothing usable", "All items are marked spoiled.", "🚫")
    with right:
        section("Kitchen health", "💚")
        score = freshness_score(prioritised, len(spoiled))
        color = "#10b981" if score >= 60 else ("#f59e0b" if score >= 35 else "#f43f5e")
        label = "Healthy" if score >= 60 else ("Act soon" if score >= 35 else "At risk")
        st.markdown(
            f'<div class="fk-card" style="text-align:center"><div class="fk-ring" style="--p:{score};--c:{color}">'
            f'<div><b>{score}</b><span>Freshness</span></div></div>'
            f'<div style="margin-top:.8rem">{badge(label, "ok" if score >= 60 else ("warn" if score >= 35 else "bad"))}</div>'
            f'<div class="fk-muted" style="margin-top:.5rem">{len(critical)} item(s) need attention in the next 2 days.</div>'
            f'</div>', unsafe_allow_html=True)
        cc = chart_categories(inv)
        if cc is not None:
            st.write("")
            with st.container(border=True):
                st.altair_chart(cc, width="stretch")

    section("Use these first", "🔥")
    item_tiles(prioritised, limit=8)

    if plan:
        section("Today's menu", "🍽️")
        today = plan["meal_plan"][0]
        cols = st.columns(3, gap="medium")
        for col, meal in zip(cols, ("Breakfast", "Lunch", "Dinner")):
            m = today[meal.lower()]
            with col:
                st.markdown(
                    f'<div class="fk-recipe"><div class="fk-recipe-head" style="background:{MEAL_GRADIENTS[meal]};min-height:96px">'
                    f'<div class="em">{MEAL_EMOJI[meal]}</div><div class="fk-recipe-type">{meal}</div>'
                    f'<div class="fk-recipe-title">{esc(m["dish"])}</div></div>'
                    f'<div class="fk-recipe-body"><div class="fk-muted">Uses: {esc(", ".join(m["uses"]) or "—")}</div></div></div>',
                    unsafe_allow_html=True)
    elif st.session_state.inventory_confirmed:
        if st.button("✨  Generate my zero-waste plan", type="primary"):
            go("Meal Planner")
            st.rerun()
    disclaimer()


def page_scan():
    page_header("Scan your food", "Upload fridge, pantry or grocery photos. Gemini identifies each item, its "
                "category, quantity, visible freshness and remaining shelf life.", eyebrow="Stage 1 · Recognition")
    stepper(1)

    up_col, tip_col = st.columns([2.2, 1], gap="large")
    with up_col:
        files = st.file_uploader("Drop images here", type=["jpg", "jpeg", "png", "webp"], accept_multiple_files=True,
                                 help=f"Up to {MAX_IMAGES} images, {MAX_UPLOAD_MB} MB each.",
                                 label_visibility="collapsed")
    with tip_col:
        st.markdown(
            '<div class="fk-card"><div class="fk-label" style="margin-top:0">📷 Pro tips</div>'
            '<div class="fk-row"><span>💡</span><div class="fk-row-main fk-muted">Bright, even lighting</div></div>'
            '<div class="fk-row"><span>🚪</span><div class="fk-row-main fk-muted">Open the door fully, shoot straight on</div></div>'
            '<div class="fk-row"><span>🏷️</span><div class="fk-row-main fk-muted">Keep labels facing the camera</div></div>'
            '<div class="fk-row"><span>🗂️</span><div class="fk-row-main fk-muted">One photo per shelf works best</div></div>'
            '</div>', unsafe_allow_html=True)

    images, errors = [], []
    if files:
        if len(files) > MAX_IMAGES:
            st.warning(f"Only the first {MAX_IMAGES} images will be analysed.")
        for f in files[:MAX_IMAGES]:
            try:
                images.append((f.name, preprocess_image(f)))
            except ValueError as exc:
                errors.append(str(exc))
        for e in errors:
            st.error(e)
        if images:
            section(f"{len(images)} image(s) ready", "🖼️")
            cols = st.columns(min(len(images), 4))
            for i, (name, img) in enumerate(images):
                with cols[i % len(cols)]:
                    st.image(img, caption=f"{name} · {img.size[0]}×{img.size[1]}", width="stretch")

    st.write("")
    analyse = st.button("✨  Analyse with Gemini", type="primary", disabled=not images or not gemini_ready())
    if analyse and images:
        with st.status("Analysing your images…", expanded=True) as status:
            try:
                status.write("🧼 Preprocessing: orientation fixed, converted to RGB, resized.")
                contents = [DETECTION_PROMPT.format(n=len(images))]
                for name, img in images:
                    contents.append(f"Image: {name}")
                    contents.append(img)
                status.write("🔍 Detecting food items with Gemini…")
                result, attempts = call_gemini_json(contents, validate_detection, temperature=0.2, status=status)
                status.write(f"✅ JSON validated on attempt {attempts}.")
                st.session_state.detected = result["items"]
                st.session_state.draft_df = items_to_df(result["items"])
                st.session_state.editor_version += 1
                st.session_state.inventory_confirmed = False
                st.session_state.last_scan_info = {
                    "images": len(images), "quality": result["image_quality"], "summary": result["summary"],
                    "ignored": result["non_food_ignored"], "time": datetime.now().strftime("%H:%M"),
                }
                db_save_scan(len(images), result["items"])
                if result["items"]:
                    status.update(label=f"Found {len(result['items'])} food item(s)", state="complete", expanded=False)
                else:
                    status.update(label="No food items detected", state="error", expanded=True)
            except GeminiError as exc:
                status.update(label="Analysis failed", state="error", expanded=True)
                st.error(str(exc))

    info = st.session_state.last_scan_info
    detected = st.session_state.detected
    if info:
        section("Detection results", "🔎")
        c1, c2, c3 = st.columns(3)
        with c1:
            kpi("Items detected", len(detected), f"{info['images']} image(s) · {info['time']}", "🔍", "#efedff")
        with c2:
            spoiled = sum(1 for d in detected if d["freshness"] == "Spoiled")
            kpi("Visibly spoiled", spoiled, "Excluded from recipes", "🚫", "#ffe8ec")
        with c3:
            avg_conf = (sum(d["confidence"] for d in detected) / len(detected)) if detected else 0
            kpi("Avg. confidence", f"{avg_conf:.0%}", f"Image quality: {info['quality']}"[:48], "🎯", "#e7f8f1")
        if info.get("summary"):
            st.markdown(f'<div class="fk-card" style="margin-top:1rem">🤖 {esc(info["summary"])}</div>',
                        unsafe_allow_html=True)
        if detected:
            st.write("")
            item_tiles(detected)
            st.write("")
            if st.button("Review & confirm inventory  →", type="primary"):
                go("Inventory")
                st.rerun()
        else:
            empty_state("No food found", "Try clearer, well-lit photos, or add items manually in Inventory.", "🤔")
    disclaimer()


def page_inventory():
    status_html = badge("Confirmed", "ok") if st.session_state.inventory_confirmed else badge("Awaiting confirmation", "warn")
    page_header("Inventory", "Review what the AI found. Fix names, quantities or freshness, add anything it missed, "
                "then confirm.", eyebrow="Stage 1 · Human review", right_html=status_html)
    stepper(2)

    if st.session_state.draft_df is None:
        st.session_state.draft_df = items_to_df(st.session_state.inventory)

    edited = st.data_editor(
        st.session_state.draft_df,
        key=f"inv_editor_{st.session_state.editor_version}",
        num_rows="dynamic", hide_index=True, width="stretch",
        column_config={
            "name": st.column_config.TextColumn("Item", required=True, max_chars=60),
            "category": st.column_config.SelectboxColumn("Category", options=CATEGORIES, default="Other", required=True),
            "quantity": st.column_config.NumberColumn("Quantity", min_value=0.0, step=0.5, default=1.0, format="%.2f"),
            "unit": st.column_config.SelectboxColumn(
                "Unit", options=["pcs", "g", "kg", "ml", "L", "bunch", "pack", "bottle", "cup", "dozen"], default="pcs"),
            "freshness": st.column_config.SelectboxColumn("Freshness", options=FRESHNESS_LEVELS, default="Good",
                                                          required=True),
            "shelf_life_days": st.column_config.NumberColumn("Shelf life (days)", min_value=0, max_value=365, step=1,
                                                             default=3),
            "storage": st.column_config.SelectboxColumn("Storage", options=["Refrigerator", "Freezer", "Pantry", "Counter"],
                                                        default="Refrigerator"),
            "notes": st.column_config.TextColumn("Notes", max_chars=160),
        },
    )
    st.caption("Tip: click a cell to edit · use the + row at the bottom to add items · select rows and press Delete to remove.")

    b1, b2, b3, _ = st.columns([1.3, 1.1, 0.8, 3])
    with b1:
        confirm = st.button("✓  Confirm inventory", type="primary", width="stretch")
    with b2:
        reset = st.button("↺  Reset to AI result", width="stretch", disabled=not st.session_state.detected)
    with b3:
        clear = st.button("Clear", width="stretch")

    if confirm:
        items = df_to_items(edited)
        if not items:
            st.error("The inventory is empty. Add at least one item before confirming.")
        else:
            st.session_state.inventory = items
            st.session_state.inventory_confirmed = True
            st.session_state.draft_df = items_to_df(items)
            st.session_state.editor_version += 1
            st.session_state.plan = None
            st.toast(f"Inventory confirmed · {len(items)} items", icon="✅")
            st.rerun()
    if reset:
        st.session_state.draft_df = items_to_df(st.session_state.detected)
        st.session_state.editor_version += 1
        st.session_state.inventory_confirmed = False
        st.rerun()
    if clear:
        st.session_state.draft_df = items_to_df([])
        st.session_state.inventory = []
        st.session_state.inventory_confirmed = False
        st.session_state.editor_version += 1
        st.rerun()

    if st.session_state.inventory_confirmed and st.session_state.inventory:
        prioritised, spoiled = eef_prioritise(st.session_state.inventory)
        section("Earliest Expiry First · priority order", "⏱")
        if prioritised:
            item_tiles(prioritised)
        if spoiled:
            st.markdown(f'<div class="fk-disclaimer" style="background:#fff1f3;border-color:#ffd0d9;color:#9f1239">'
                        f'<div>🚫</div><div><b>Excluded from recipes (visibly spoiled):</b> {esc(", ".join(spoiled))}. '
                        f'Discard or compost these safely.</div></div>', unsafe_allow_html=True)
        st.write("")
        if st.button("✨  Continue to AI meal planner  →", type="primary"):
            go("Meal Planner")
            st.rerun()
    disclaimer()


def page_planner():
    page_header("AI meal planner", "Tell FreshKeep about your household. Gemini builds recipes, a day-wise menu, "
                "preservation advice and a shopping-gap list, using the earliest-expiring food first.",
                eyebrow="Stage 2 · Generation")
    stepper(3)

    inv = st.session_state.inventory
    if not inv or not st.session_state.inventory_confirmed:
        empty_state("Confirm your inventory first",
                    "Scan images or add items manually, then confirm the inventory to unlock planning.", "🔒")
        st.write("")
        if st.button("Go to inventory  →", type="primary"):
            go("Inventory")
            st.rerun()
        return

    prefs = st.session_state.prefs
    form_col, side_col = st.columns([1.6, 1], gap="large")
    with form_col:
        with st.form("prefs_form", border=False):
            st.markdown('<div class="fk-label" style="margin-top:0">👪 Household profile</div>', unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            with c1:
                household = st.number_input("Household size", min_value=1, max_value=20,
                                            value=int(prefs["household_size"]), step=1)
                diet = st.multiselect("Dietary preferences", DIET_OPTIONS,
                                      default=[d for d in prefs["diet"] if d in DIET_OPTIONS] or ["No restriction"])
                skill = st.selectbox("Cooking skill", ["Beginner", "Intermediate", "Advanced"],
                                     index=["Beginner", "Intermediate", "Advanced"].index(prefs["skill"]))
            with c2:
                days = st.slider("Planning duration (days)", 1, 14, int(prefs["days"]))
                cuisine = st.selectbox("Preferred cuisine", CUISINE_OPTIONS,
                                       index=CUISINE_OPTIONS.index(prefs["cuisine"]) if prefs["cuisine"] in CUISINE_OPTIONS else 0)
                allergies = st.text_input("Allergies / foods to avoid", value=prefs["allergies"],
                                          placeholder="e.g. peanuts, shellfish, lactose")
            submitted = st.form_submit_button("✨  Generate zero-waste plan", type="primary", disabled=not gemini_ready(),
                                              width="stretch")

    prioritised, spoiled = eef_prioritise(inv)
    with side_col:
        rows = "".join(
            f'<div class="fk-row"><div class="fk-emoji" style="width:34px;height:34px;font-size:1rem;'
            f'background:{CATEGORY_TINT.get(it["category"], "#f1f2f7")}">{CATEGORY_EMOJI.get(it["category"], "🛒")}</div>'
            f'<div class="fk-row-main"><div class="fk-row-name">{esc(it["name"])}</div>'
            f'<div class="fk-muted">~{it["shelf_life_days"]} day(s) · {esc(it["quantity"])} {esc(it["unit"])}</div></div>'
            f'{urgency_badge(it["urgency"])}</div>' for it in prioritised[:7])
        more = f'<div class="fk-muted" style="padding-top:.5rem">+ {len(prioritised) - 7} more items</div>' \
            if len(prioritised) > 7 else ""
        sp = f'<div class="fk-muted" style="padding-top:.5rem;color:#e11d48">🚫 Excluded: {esc(", ".join(spoiled))}</div>' \
            if spoiled else ""
        st.markdown(f'<div class="fk-card"><div class="fk-label" style="margin-top:0">⏱ Priority queue</div>'
                    f'{rows or "No usable items."}{more}{sp}</div>', unsafe_allow_html=True)

    if submitted:
        diet_clean = [d for d in diet if d != "No restriction"] or ["No restriction"]
        st.session_state.prefs = {"household_size": int(household), "diet": diet_clean, "allergies": allergies.strip(),
                                  "days": int(days), "cuisine": cuisine, "skill": skill}
        if not prioritised:
            st.error("All items are marked as spoiled. Add usable items before generating a plan.")
        else:
            prefs = st.session_state.prefs
            prompt = build_plan_prompt(prioritised, spoiled, prefs)
            spoiled_lower = {s.lower() for s in spoiled}
            allowed = {p["name"].lower() for p in prioritised}
            with st.status("Cooking up your plan…", expanded=True) as status:
                try:
                    status.write(f"⏱ Earliest Expiry First applied to {len(prioritised)} items "
                                 f"({len(spoiled)} spoiled excluded).")
                    status.write("🤖 Asking Gemini for recipes, menu, preservation and shopping list…")
                    plan, attempts = call_gemini_json(
                        [prompt], lambda d: validate_plan(d, prefs["days"], allowed, spoiled_lower),
                        temperature=0.6, status=status)
                    status.write(f"✅ Plan validated on attempt {attempts}.")
                    st.session_state.plan = plan
                    st.session_state.plan_meta = {"generated": datetime.now().strftime("%d %b %Y, %H:%M"), **prefs}
                    saved = db_save_plan(prefs, inv, plan)
                    status.write("💾 Saved to history." if saved else "History storage unavailable; plan kept in session.")
                    status.update(label="Your plan is ready", state="complete", expanded=False)
                except GeminiError as exc:
                    status.update(label="Plan generation failed", state="error", expanded=True)
                    st.error(str(exc))

    plan = st.session_state.plan
    if plan:
        meta = st.session_state.plan_meta or {}
        section("Plan overview", "📋")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            kpi("Planning window", f"{len(plan['meal_plan'])} days", f"{meta.get('household_size', '')} people", "🗓️", "#efedff")
        with c2:
            kpi("Recipes", len(plan["recipes"]), "Zero-waste dishes", "🍳", "#fff4dd")
        with c3:
            used = {u.lower() for r in plan["recipes"] for u in r["priority_items_used"]}
            covered = sum(1 for p in prioritised if p["name"].lower() in used)
            kpi("Priority items used", f"{covered}/{len(prioritised)}", "Covered by recipes", "♻️", "#e7f8f1")
        with c4:
            kpi("To buy", len(plan["shopping_list"]), "Shopping-gap items", "🛍️", "#e3f4fd")
        if plan["summary"]:
            st.markdown(f'<div class="fk-card" style="margin-top:1rem">🤖 {esc(plan["summary"])}</div>',
                        unsafe_allow_html=True)

        section("Day-wise menu", "🗓️")
        render_meal_plan(plan)
        n1, n2, n3, n4, _ = st.columns([1, 1, 1, 1.1, 1.5])
        with n1:
            if st.button("🍳  Recipes", width="stretch"):
                go("Recipes")
                st.rerun()
        with n2:
            if st.button("🧊  Preservation", width="stretch"):
                go("Preservation")
                st.rerun()
        with n3:
            if st.button("🛍️  Shopping", width="stretch"):
                go("Shopping List")
                st.rerun()
        with n4:
            st.download_button("⬇  Download JSON", json.dumps({"meta": meta, "plan": plan}, indent=2),
                               file_name="freshkeep_plan.json", mime="application/json", width="stretch")
    disclaimer()


def render_meal_plan(plan):
    days = plan["meal_plan"]
    per_row = 4 if len(days) >= 4 else len(days)
    start = date.today()
    for i in range(0, len(days), per_row):
        cols = st.columns(per_row, gap="medium")
        for col, d in zip(cols, days[i:i + per_row]):
            with col:
                day_date = start + timedelta(days=d["day"] - 1)
                meals = ""
                for meal, cls in (("Breakfast", "m-b"), ("Lunch", "m-l"), ("Dinner", "m-d")):
                    m = d[meal.lower()]
                    meals += (f'<div class="fk-meal {cls}"><div class="mi">{MEAL_EMOJI[meal]}</div><div>'
                              f'<div class="fk-meal-label">{meal}</div><div class="fk-meal-name">{esc(m["dish"])}</div>'
                              f'<div class="fk-meal-uses">{esc(", ".join(m["uses"][:4]) or "—")}</div></div></div>')
                st.markdown(f'<div class="fk-day"><div class="fk-day-head"><div class="fk-day-num">'
                            f'<div class="n">{d["day"]}</div><b>Day {d["day"]}</b></div>'
                            f'<span class="fk-muted">{day_date.strftime("%a, %d %b")}</span></div>{meals}</div>',
                            unsafe_allow_html=True)


def page_recipes():
    page_header("Zero-waste recipes", "Generated by Gemini to use your earliest-expiring ingredients first.",
                eyebrow="Stage 2 · Results")
    plan = st.session_state.plan
    if not plan:
        empty_state("No recipes yet", "Generate a plan in the AI meal planner to see recipes here.", "🍳")
        return

    types_available = sorted({r["meal_type"] for r in plan["recipes"]})
    filt = st.segmented_control("Filter by meal", ["All"] + types_available, default="All", key="recipe_filter",
                                label_visibility="collapsed") if hasattr(st, "segmented_control") else "All"
    recipes = [r for r in plan["recipes"] if filt in (None, "All") or r["meal_type"] == filt]
    st.write("")

    buy_tag = ' <span class="fk-badge b-warn plain">buy</span>'
    cols = st.columns(3, gap="medium")
    for idx, r in enumerate(recipes):
        mt = next((k for k in MEAL_GRADIENTS if k.lower() in r["meal_type"].lower()), "Dinner")
        chips = "".join(badge(t, "brand", plain=True) for t in r["diet_tags"][:3])
        chips += badge(r["difficulty"], "ok" if r["difficulty"].lower() == "easy" else "warn", plain=True)
        priority = "".join(badge(p, "bad", plain=True) for p in r["priority_items_used"][:5]) or '<span class="fk-muted">—</span>'
        ings = "".join(f'<li>{esc(i["amount"])} {esc(i["item"])}{"" if i["from_inventory"] else buy_tag}</li>'
                       for i in r["ingredients"])
        steps = "".join(f"<li>{esc(s)}</li>" for s in r["instructions"])
        tip = f'<div class="fk-tip">♻️ <b>Zero-waste tip:</b> {esc(r["zero_waste_tip"])}</div>' if r["zero_waste_tip"] else ""
        with cols[idx % 3]:
            st.markdown(
                f'<div class="fk-recipe"><div class="fk-recipe-head" style="background:{MEAL_GRADIENTS[mt]}">'
                f'<div class="em">{MEAL_EMOJI[mt]}</div><div class="fk-recipe-type">{esc(r["meal_type"])}</div>'
                f'<div class="fk-recipe-title">{esc(r["name"])}</div></div>'
                f'<div class="fk-recipe-body"><div class="fk-chips">{chips}</div>'
                f'<div class="fk-recipe-desc">{esc(r["description"])}</div>'
                f'<div class="fk-stats"><div class="fk-stat"><b>{r["prep_time_min"]}m</b><span>Prep</span></div>'
                f'<div class="fk-stat"><b>{r["cook_time_min"]}m</b><span>Cook</span></div>'
                f'<div class="fk-stat"><b>{r["servings"]}</b><span>Serves</span></div></div>'
                f'<div class="fk-label">🔥 Uses up first</div><div class="fk-chips">{priority}</div>'
                f'<div class="fk-label">Ingredients</div><ul>{ings}</ul>'
                f'<details><summary>Step-by-step instructions ({len(r["instructions"])} steps)</summary>'
                f'<ol style="margin-top:.6rem">{steps}</ol></details>{tip}</div></div>',
                unsafe_allow_html=True)
    if plan["safety_notes"]:
        section("Food-safety notes", "🛡️")
        st.markdown('<div class="fk-card"><ul style="margin:0;padding-left:1.1rem;color:#334155">' +
                    "".join(f"<li>{esc(n)}</li>" for n in plan["safety_notes"]) + "</ul></div>", unsafe_allow_html=True)
    disclaimer()


def page_preservation():
    page_header("Preservation guide", "Smart storage moves to extend shelf life for food you won't use in time.",
                eyebrow="Stage 2 · Results")
    plan = st.session_state.plan
    if not plan:
        empty_state("No recommendations yet", "Generate a plan in the AI meal planner first.", "🧊")
        return
    pres = plan["preservation"]
    if not pres:
        empty_state("Nothing needs preserving", "Everything is scheduled to be eaten before it expires.", "🎉")
    else:
        inv_map = {i["name"].lower(): i for i in st.session_state.inventory}
        c1, c2 = st.columns(2, gap="large")
        for idx, p in enumerate(pres):
            src = inv_map.get(p["item"].lower())
            cat = src["category"] if src else "Other"
            extra = urgency_badge(urgency_label(src["shelf_life_days"], src["freshness"])) if src else ""
            with (c1 if idx % 2 == 0 else c2):
                st.markdown(
                    f'<div class="fk-pres"><div class="fk-pres-head"><div style="display:flex;gap:.7rem;align-items:center">'
                    f'<div class="fk-emoji" style="background:{CATEGORY_TINT.get(cat, "#f1f2f7")}">{CATEGORY_EMOJI.get(cat, "🛒")}</div>'
                    f'<div><div class="fk-tile-name">{esc(p["item"])}</div><div class="fk-muted">{esc(p["method"])}</div></div></div>'
                    f'<div>{extra}</div></div>'
                    f'<div class="fk-pres-grid"><div class="fk-pres-cell"><b>How to store</b>{esc(p["storage"] or "—")}</div>'
                    f'<div class="fk-pres-cell"><b>Extends life by</b>{esc(p["extends_by"])}</div>'
                    f'<div class="fk-pres-cell"><b>Pro tip</b>{esc(p["tip"] or "—")}</div></div></div>',
                    unsafe_allow_html=True)
    if plan["waste_reduction_tips"]:
        section("Waste-reduction tips", "♻️")
        st.markdown('<div class="fk-card"><ul style="margin:0;padding-left:1.1rem;color:#334155">' +
                    "".join(f"<li>{esc(t)}</li>" for t in plan["waste_reduction_tips"]) + "</ul></div>",
                    unsafe_allow_html=True)
    disclaimer()


def page_shopping():
    page_header("Shopping-gap list", "Only what you need to finish the plan. Nothing already in your kitchen.",
                eyebrow="Stage 2 · Results")
    plan = st.session_state.plan
    if not plan:
        empty_state("No shopping list yet", "Generate a plan in the AI meal planner first.", "🛍️")
        return
    items = plan["shopping_list"]
    if not items:
        empty_state("Nothing to buy", "Your current inventory covers the whole plan.", "🎉")
        return
    df = pd.DataFrame(items)
    c1, c2, c3 = st.columns(3)
    with c1:
        kpi("Items to buy", len(df), "Across all categories", "🛍️", "#efedff")
    with c2:
        kpi("High priority", int((df["priority"] == "High").sum()), "Needed early in the plan", "⚡", "#ffe8ec")
    with c3:
        kpi("Store sections", df["category"].nunique(), "Categories", "🗂️", "#e3f4fd")
    st.write("")
    order = {"High": 0, "Medium": 1, "Low": 2}
    df = df.assign(_o=df["priority"].map(order)).sort_values(["_o", "category", "item"]).drop(columns="_o")
    df.insert(0, "got_it", False)
    st.data_editor(df, hide_index=True, width="stretch", disabled=["item", "quantity", "category", "reason", "priority"],
                   key="shopping_editor",
                   column_config={"got_it": st.column_config.CheckboxColumn("✓", width="small"),
                                  "item": "Item", "quantity": "Quantity", "category": "Category",
                                  "reason": st.column_config.TextColumn("Why it's needed", width="large"),
                                  "priority": "Priority"})
    txt = "\n".join(f"[ ] {r['item']} — {r['quantity']} ({r['priority']})" for r in items)
    st.download_button("⬇  Download list (.txt)", txt, file_name="freshkeep_shopping_list.txt", mime="text/plain")


def page_history():
    page_header("History", "Scans and plans saved in the SQLite database.", eyebrow="Records")
    _, path = get_db()
    st.caption(f"Database: `{path}`. On Streamlit Community Cloud local storage is temporary and resets when the "
               "app restarts or sleeps. Download anything you want to keep.")
    tab1, tab2 = st.tabs(["🍳  Meal plans", "📸  Image scans"])
    with tab1:
        plans = db_query("SELECT id, created_at, household_size, diet, allergies, days, plan_json, inventory_json "
                         "FROM plans ORDER BY id DESC LIMIT 50")
        if plans.empty:
            empty_state("No saved plans", "Plans you generate will appear here.", "🗂️")
        else:
            show = plans[["id", "created_at", "household_size", "diet", "allergies", "days"]].copy()
            show["recipes"] = plans["plan_json"].apply(lambda s: len(json.loads(s).get("recipes", [])) if s else 0)
            st.dataframe(show, hide_index=True, width="stretch", column_config={
                "id": "#", "created_at": "Created", "household_size": "People", "diet": "Diet",
                "allergies": "Allergies", "days": "Days", "recipes": "Recipes"})
            pick = st.selectbox("Open a saved plan", plans["id"].tolist(),
                                format_func=lambda i: f"Plan #{i} · {plans.loc[plans['id'] == i, 'created_at'].iloc[0]}")
            row = plans.loc[plans["id"] == pick].iloc[0]
            c1, c2, _ = st.columns([1, 1, 3])
            with c1:
                if st.button("📂  Load plan", type="primary", width="stretch"):
                    try:
                        st.session_state.plan = json.loads(row["plan_json"])
                        st.session_state.inventory = json.loads(row["inventory_json"])
                        st.session_state.inventory_confirmed = True
                        st.session_state.draft_df = items_to_df(st.session_state.inventory)
                        st.session_state.editor_version += 1
                        st.session_state.plan_meta = {"generated": row["created_at"],
                                                      "household_size": int(row["household_size"]),
                                                      "days": int(row["days"])}
                        st.toast("Plan loaded", icon="📂")
                        go("Meal Planner")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Could not load this plan: {exc}")
            with c2:
                st.download_button("⬇  Download JSON", row["plan_json"], file_name=f"freshkeep_plan_{pick}.json",
                                   mime="application/json", width="stretch")
    with tab2:
        scans = db_query("SELECT id, created_at, image_count, item_count, items_json FROM scans ORDER BY id DESC LIMIT 50")
        if scans.empty:
            empty_state("No scans yet", "Image analyses will appear here.", "📸")
        else:
            scans["items"] = scans["items_json"].apply(
                lambda s: ", ".join(i["name"] for i in json.loads(s)[:8]) if s else "")
            st.dataframe(scans[["id", "created_at", "image_count", "item_count", "items"]], hide_index=True,
                         width="stretch", column_config={"id": "#", "created_at": "Scanned", "image_count": "Images",
                                                         "item_count": "Items", "items": "Detected items"})
    st.write("")
    with st.expander("Danger zone"):
        if st.button("Delete all history"):
            if db_delete_all():
                st.success("History cleared.")
                st.rerun()
            else:
                st.error("Could not clear history.")


PAGES = {
    "Dashboard": page_dashboard,
    "Scan Food": page_scan,
    "Inventory": page_inventory,
    "Meal Planner": page_planner,
    "Recipes": page_recipes,
    "Preservation": page_preservation,
    "Shopping List": page_shopping,
    "History": page_history,
}

try:
    PAGES.get(page, page_dashboard)()
except Exception as _exc:  # last-resort guard so the UI never shows a raw traceback in a demo
    st.error(f"Something went wrong while rendering this page: {_exc}")
    with st.expander("Technical details"):
        st.exception(_exc)
