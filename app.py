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
    page_icon="🥬",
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
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Fraunces:opsz,wght@9..144,600;9..144,700&display=swap');

:root {
  --fk-green-900: #14301f;
  --fk-green-800: #1d4430;
  --fk-green-700: #255a3d;
  --fk-green-600: #2f6f4c;
  --fk-green-100: #e3eee6;
  --fk-cream: #f8f5ee;
  --fk-cream-2: #f1ece0;
  --fk-ink: #1f2a24;
  --fk-muted: #6b756f;
  --fk-line: #e4dfd3;
  --fk-white: #ffffff;
  --fk-red: #b4412f;
  --fk-red-bg: #fbe9e5;
  --fk-amber: #b7791f;
  --fk-amber-bg: #fdf3dc;
  --fk-lime: #4d7c2a;
  --fk-lime-bg: #eaf3df;
  --fk-radius: 14px;
  --fk-shadow: 0 1px 2px rgba(20,48,31,.05), 0 6px 18px rgba(20,48,31,.06);
}

html, body, [class*="css"], .stApp, .stMarkdown, p, li, label, input, textarea, button, select {
  font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif;
}
.stApp { background: var(--fk-cream); color: var(--fk-ink); }

/* Hide default Streamlit chrome */
#MainMenu, footer, [data-testid="stDecoration"], [data-testid="stStatusWidget"] { visibility: hidden; height: 0; }
header[data-testid="stHeader"] { background: transparent; height: 0; }
[data-testid="stToolbar"] { display: none; }

.block-container { padding: 1.6rem 2.4rem 3rem 2.4rem !important; max-width: 100% !important; }

/* Sidebar */
section[data-testid="stSidebar"] {
  background: linear-gradient(180deg, var(--fk-green-900) 0%, var(--fk-green-800) 100%);
  border-right: none;
}
section[data-testid="stSidebar"] * { color: #e8efe9 !important; }
section[data-testid="stSidebar"] .block-container { padding-top: 1rem !important; }
section[data-testid="stSidebar"] [role="radiogroup"] label {
  padding: .55rem .8rem; border-radius: 10px; margin-bottom: 2px; width: 100%;
  transition: background .15s ease;
}
section[data-testid="stSidebar"] [role="radiogroup"] label:hover { background: rgba(255,255,255,.07); }
section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
  background: rgba(255,255,255,.13); font-weight: 600;
}
section[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child { display: none; }
section[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,.12); }
.fk-brand { display:flex; align-items:center; gap:.7rem; padding:.3rem .2rem 1rem .2rem; }
.fk-brand-logo { width:40px; height:40px; border-radius:11px; background:#e9dfc7; display:flex;
  align-items:center; justify-content:center; font-size:22px; }
.fk-brand-name { font-family:'Fraunces', Georgia, serif; font-size:1.45rem; font-weight:700; line-height:1; color:#fff !important; }
.fk-brand-sub { font-size:.72rem; letter-spacing:.08em; text-transform:uppercase; opacity:.7; margin-top:4px; }
.fk-side-card { background: rgba(255,255,255,.06); border:1px solid rgba(255,255,255,.1);
  border-radius:12px; padding:.75rem .85rem; font-size:.8rem; line-height:1.45; }
.fk-dot { display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:6px; }

/* Typography */
h1, h2, h3 { color: var(--fk-green-900); letter-spacing: -0.01em; }
.fk-page-title { font-family:'Fraunces', Georgia, serif; font-size:2rem; font-weight:700; color:var(--fk-green-900); margin:0; line-height:1.15; }
.fk-page-sub { color: var(--fk-muted); font-size: .97rem; margin: .35rem 0 1.4rem 0; }
.fk-section { font-size:1.05rem; font-weight:650; color:var(--fk-green-900); margin:1.4rem 0 .7rem 0; display:flex; align-items:center; gap:.5rem; }
.fk-eyebrow { font-size:.72rem; font-weight:600; letter-spacing:.09em; text-transform:uppercase; color:var(--fk-green-600); }

/* Cards */
.fk-card { background: var(--fk-white); border:1px solid var(--fk-line); border-radius: var(--fk-radius);
  padding: 1.15rem 1.25rem; box-shadow: var(--fk-shadow); height: 100%; }
.fk-metric { background: var(--fk-white); border:1px solid var(--fk-line); border-radius: var(--fk-radius);
  padding: 1.05rem 1.2rem; box-shadow: var(--fk-shadow); }
.fk-metric-label { font-size:.78rem; color:var(--fk-muted); font-weight:550; text-transform:uppercase; letter-spacing:.06em; }
.fk-metric-value { font-size:1.9rem; font-weight:700; color:var(--fk-green-900); margin-top:.25rem; line-height:1.1; }
.fk-metric-foot { font-size:.8rem; color:var(--fk-muted); margin-top:.3rem; }
.fk-metric.accent { background: linear-gradient(135deg, var(--fk-green-700), var(--fk-green-900)); border:none; }
.fk-metric.accent .fk-metric-label, .fk-metric.accent .fk-metric-foot { color: #cfe0d4; }
.fk-metric.accent .fk-metric-value { color: #fff; }

.fk-hero { background: linear-gradient(120deg, var(--fk-green-800) 0%, var(--fk-green-600) 100%);
  border-radius: 18px; padding: 1.8rem 2rem; color:#fff; box-shadow: var(--fk-shadow); margin-bottom: 1.2rem; }
.fk-hero h2 { color:#fff; font-family:'Fraunces', Georgia, serif; font-size:1.7rem; margin:0 0 .4rem 0; }
.fk-hero p { color:#dcebe0; margin:0; font-size:.98rem; max-width: 760px; }

/* Badges */
.fk-badge { display:inline-block; padding:.18rem .6rem; border-radius:999px; font-size:.74rem; font-weight:600; white-space:nowrap; }
.fk-b-red { background:var(--fk-red-bg); color:var(--fk-red); }
.fk-b-amber { background:var(--fk-amber-bg); color:var(--fk-amber); }
.fk-b-green { background:var(--fk-lime-bg); color:var(--fk-lime); }
.fk-b-grey { background:#eeece6; color:#5d625e; }
.fk-b-dark { background:var(--fk-green-100); color:var(--fk-green-800); }

/* Item rows */
.fk-item { display:flex; align-items:center; justify-content:space-between; padding:.65rem 0; border-bottom:1px solid var(--fk-line); gap:.8rem; }
.fk-item:last-child { border-bottom:none; }
.fk-item-name { font-weight:600; color:var(--fk-ink); }
.fk-item-meta { font-size:.8rem; color:var(--fk-muted); }
.fk-bar { height:6px; background:#eeeae0; border-radius:99px; overflow:hidden; margin-top:6px; width:140px; }
.fk-bar > span { display:block; height:100%; border-radius:99px; }

/* Recipe cards */
.fk-recipe { background:var(--fk-white); border:1px solid var(--fk-line); border-radius:var(--fk-radius);
  box-shadow:var(--fk-shadow); padding:1.2rem 1.25rem; margin-bottom:1rem; }
.fk-recipe-title { font-family:'Fraunces', Georgia, serif; font-size:1.2rem; font-weight:700; color:var(--fk-green-900); margin:.2rem 0 .35rem 0; }
.fk-recipe-desc { color:var(--fk-muted); font-size:.88rem; margin-bottom:.7rem; }
.fk-chips { display:flex; flex-wrap:wrap; gap:.35rem; margin:.4rem 0 .6rem 0; }
.fk-recipe ul, .fk-recipe ol { padding-left:1.15rem; margin:.2rem 0 .6rem 0; font-size:.88rem; }
.fk-recipe li { margin-bottom:.22rem; }
.fk-sub { font-size:.76rem; font-weight:650; text-transform:uppercase; letter-spacing:.07em; color:var(--fk-green-700); margin-top:.6rem; }

/* Meal plan */
.fk-day { background:var(--fk-white); border:1px solid var(--fk-line); border-radius:var(--fk-radius); box-shadow:var(--fk-shadow); padding:1rem 1.1rem; margin-bottom:1rem; }
.fk-day-head { display:flex; justify-content:space-between; align-items:baseline; border-bottom:1px solid var(--fk-line); padding-bottom:.5rem; margin-bottom:.6rem; }
.fk-day-title { font-weight:700; color:var(--fk-green-900); font-size:1.02rem; }
.fk-meal { padding:.45rem 0; }
.fk-meal-label { font-size:.7rem; letter-spacing:.09em; font-weight:650; text-transform:uppercase; color:var(--fk-green-600); }
.fk-meal-name { font-weight:600; font-size:.92rem; color:var(--fk-ink); }
.fk-meal-uses { font-size:.78rem; color:var(--fk-muted); }

/* Preservation */
.fk-pres { background:var(--fk-white); border:1px solid var(--fk-line); border-left:4px solid var(--fk-green-600);
  border-radius:12px; padding:.9rem 1.05rem; margin-bottom:.8rem; box-shadow:var(--fk-shadow); }
.fk-pres-title { font-weight:700; color:var(--fk-green-900); }
.fk-pres-grid { display:grid; grid-template-columns: repeat(3, minmax(0,1fr)); gap:.8rem; margin-top:.5rem; font-size:.85rem; }
.fk-pres-grid b { display:block; font-size:.7rem; text-transform:uppercase; letter-spacing:.07em; color:var(--fk-muted); margin-bottom:2px; }

.fk-disclaimer { background:#fff8ea; border:1px solid #efdcb2; border-radius:12px; padding:.8rem 1rem; color:#7a5a1c; font-size:.84rem; margin-top:1rem; }
.fk-empty { background:var(--fk-white); border:1px dashed #d6cfbd; border-radius:var(--fk-radius); padding:2.2rem; text-align:center; color:var(--fk-muted); }
.fk-empty h4 { color:var(--fk-green-900); margin:0 0 .3rem 0; }
.fk-step { display:flex; gap:.75rem; align-items:flex-start; margin-bottom:.8rem; }
.fk-step-n { width:28px; height:28px; border-radius:50%; background:var(--fk-green-100); color:var(--fk-green-800); font-weight:700; display:flex; align-items:center; justify-content:center; flex-shrink:0; font-size:.85rem; }

/* Widgets */
.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {
  border-radius: 10px; font-weight: 600; border: 1px solid var(--fk-line); padding: .5rem 1.1rem;
}
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"] {
  background: var(--fk-green-700); border-color: var(--fk-green-700); color: #fff;
}
.stButton > button[kind="primary"]:hover, .stFormSubmitButton > button[kind="primary"]:hover {
  background: var(--fk-green-800); border-color: var(--fk-green-800);
}
[data-testid="stFileUploaderDropzone"] { background: var(--fk-white); border: 1.5px dashed #c9c1ac; border-radius: var(--fk-radius); }
[data-testid="stDataFrame"], [data-testid="stDataEditor"] { border:1px solid var(--fk-line); border-radius: 12px; overflow:hidden; background:#fff; }
.stTabs [data-baseweb="tab-list"] { gap: .3rem; border-bottom: 1px solid var(--fk-line); }
.stTabs [data-baseweb="tab"] { padding: .5rem 1rem; font-weight: 600; }
.stTabs [aria-selected="true"] { color: var(--fk-green-700) !important; }
[data-testid="stExpander"] { background:#fff; border:1px solid var(--fk-line); border-radius:12px; }
[data-testid="stImage"] img { border-radius: 12px; border:1px solid var(--fk-line); }

@media (max-width: 900px) {
  .block-container { padding: 1rem 1rem 2rem 1rem !important; }
  .fk-pres-grid { grid-template-columns: 1fr; }
  .fk-page-title { font-size: 1.55rem; }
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
def badge(text, tone):
    return f'<span class="fk-badge fk-b-{tone}">{esc(text)}</span>'


def freshness_badge(freshness):
    tone = {"Fresh": "green", "Good": "dark", "Use Soon": "amber", "Spoiled": "red"}.get(freshness, "grey")
    return badge(freshness, tone)


def urgency_badge(urgency):
    tone = {"Critical": "red", "Use Soon": "amber", "Fresh": "green", "Spoiled": "grey"}.get(urgency, "grey")
    return badge(urgency, tone)


def page_header(title, subtitle, eyebrow=None):
    eb = f'<div class="fk-eyebrow">{esc(eyebrow)}</div>' if eyebrow else ""
    st.markdown(f'{eb}<div class="fk-page-title">{esc(title)}</div><div class="fk-page-sub">{esc(subtitle)}</div>',
                unsafe_allow_html=True)


def section(title, icon=""):
    st.markdown(f'<div class="fk-section">{icon} {esc(title)}</div>', unsafe_allow_html=True)


def metric_card(label, value, foot="", accent=False):
    cls = "fk-metric accent" if accent else "fk-metric"
    st.markdown(f'<div class="{cls}"><div class="fk-metric-label">{esc(label)}</div>'
                f'<div class="fk-metric-value">{esc(value)}</div><div class="fk-metric-foot">{esc(foot)}</div></div>',
                unsafe_allow_html=True)


def empty_state(title, text):
    st.markdown(f'<div class="fk-empty"><h4>{esc(title)}</h4><div>{esc(text)}</div></div>', unsafe_allow_html=True)


def disclaimer():
    st.markdown(
        '<div class="fk-disclaimer"><b>Food-safety notice.</b> Freshness and shelf-life values are AI estimates '
        'from visible cues only and cannot detect bacteria, toxins or allergens. Always check smell, texture, '
        'packaging dates and storage history before eating. Visibly spoiled items are excluded from all recipes. '
        'When in doubt, throw it out.</div>', unsafe_allow_html=True)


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


# --------------------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------------------
NAV_ITEMS = {
    "Dashboard": "◧  Dashboard",
    "Scan Food": "◎  Scan Food",
    "Inventory": "☰  Inventory",
    "Meal Planner": "✦  Meal Planner",
    "Recipes": "❖  Recipes",
    "Preservation": "❄  Preservation",
    "Shopping List": "◫  Shopping List",
    "History": "↺  History",
}

if "_goto" in st.session_state:
    st.session_state.nav = st.session_state.pop("_goto")
if "nav" not in st.session_state:
    st.session_state.nav = st.session_state.page

with st.sidebar:
    st.markdown(
        f'<div class="fk-brand"><div class="fk-brand-logo">🥬</div><div>'
        f'<div class="fk-brand-name">{APP_NAME}</div><div class="fk-brand-sub">Zero-Waste AI</div></div></div>',
        unsafe_allow_html=True)
    selected = st.radio("Navigation", list(NAV_ITEMS.keys()), key="nav",
                        format_func=lambda k: NAV_ITEMS[k], label_visibility="collapsed")
    st.session_state.page = selected
    st.markdown("<hr>", unsafe_allow_html=True)

    inv_n = len(st.session_state.inventory)
    status_color = "#7bd389" if gemini_ready() else "#f0a35e"
    status_text = "Gemini connected" if gemini_ready() else "API key not configured"
    model_text = st.session_state.model_used or MODEL_NAME
    conf_text = "Confirmed" if st.session_state.inventory_confirmed else "Awaiting confirmation"
    st.markdown(
        f'<div class="fk-side-card"><span class="fk-dot" style="background:{status_color}"></span>{esc(status_text)}'
        f'<br><span style="opacity:.7">Model: {esc(model_text)}</span><br><br>'
        f'<b>{inv_n}</b> items in inventory<br><span style="opacity:.7">{esc(conf_text)}</span></div>',
        unsafe_allow_html=True)
    st.markdown("<div style='height:.8rem'></div>", unsafe_allow_html=True)
    if st.button("Start new session", width="stretch"):
        for _k, _v in DEFAULT_STATE.items():
            if _k in ("page",):
                continue
            st.session_state[_k] = json.loads(json.dumps(_v)) if isinstance(_v, (dict, list)) else _v
        st.session_state.editor_version += 1
        st.rerun()
    st.markdown("<div style='font-size:.72rem;opacity:.55;margin-top:1rem'>B.Tech Final-Year Project · "
                "Multimodal GenAI System</div>", unsafe_allow_html=True)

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
    page_header("Kitchen overview", "Your pantry at a glance — what to use first, what to save, and what to buy.",
                eyebrow=datetime.now().strftime("%A, %d %B %Y"))

    inv = st.session_state.inventory
    plan = st.session_state.plan
    prioritised, spoiled = eef_prioritise(inv) if inv else ([], [])
    critical = [i for i in prioritised if i["urgency"] == "Critical"]

    if not inv:
        st.markdown(
            '<div class="fk-hero"><h2>Turn what you have into what you eat.</h2>'
            '<p>Upload photos of your fridge, pantry or grocery haul. FreshKeep identifies each item with Gemini '
            'multimodal AI, estimates freshness and shelf life, and builds a zero-waste meal plan that uses the '
            'earliest-expiring food first.</p></div>', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("Items tracked", len(inv), "Confirmed inventory" if st.session_state.inventory_confirmed
                    else "Not yet confirmed", accent=True)
    with c2:
        metric_card("Use within 2 days", len(critical), "Critical priority")
    with c3:
        metric_card("Spoiled / excluded", len(spoiled), "Removed from recipes")
    with c4:
        metric_card("Recipes generated", len(plan["recipes"]) if plan else 0,
                    f"{len(plan['meal_plan'])}-day plan" if plan else "No plan yet")

    left, right = st.columns([1.35, 1], gap="large")
    with left:
        section("Use-first queue (Earliest Expiry First)", "⏱")
        if prioritised:
            rows = []
            for it in prioritised[:8]:
                pct = max(4, min(100, int(100 - (it["shelf_life_days"] / 14) * 100)))
                color = {"Critical": "#b4412f", "Use Soon": "#b7791f"}.get(it["urgency"], "#4d7c2a")
                rows.append(
                    f'<div class="fk-item"><div><div class="fk-item-name">{it["rank"]}. {esc(it["name"])}</div>'
                    f'<div class="fk-item-meta">{esc(it["quantity"])} {esc(it["unit"])} · {esc(it["category"])} · '
                    f'~{it["shelf_life_days"]} day(s) left</div>'
                    f'<div class="fk-bar"><span style="width:{pct}%;background:{color}"></span></div></div>'
                    f'<div>{urgency_badge(it["urgency"])}</div></div>')
            st.markdown(f'<div class="fk-card">{"".join(rows)}</div>', unsafe_allow_html=True)
        else:
            empty_state("No inventory yet", "Scan food images to build your inventory.")
            st.write("")
            if st.button("Scan food now", type="primary"):
                go("Scan Food")
                st.rerun()

    with right:
        section("Workflow", "➜")
        steps = [
            ("Scan", "Upload fridge, pantry or grocery photos.", bool(st.session_state.detected) or bool(inv)),
            ("Review", "Edit detected items and confirm the inventory.", st.session_state.inventory_confirmed),
            ("Plan", "Set household needs and generate a zero-waste plan.", plan is not None),
            ("Act", "Cook, preserve and shop using the results.", plan is not None),
        ]
        html = ""
        for i, (t, d, done) in enumerate(steps, start=1):
            mark = "✓" if done else str(i)
            bg = "background:#2f6f4c;color:#fff;" if done else ""
            html += (f'<div class="fk-step"><div class="fk-step-n" style="{bg}">{mark}</div>'
                     f'<div><b>{esc(t)}</b><div class="fk-item-meta">{esc(d)}</div></div></div>')
        st.markdown(f'<div class="fk-card">{html}</div>', unsafe_allow_html=True)

        if inv:
            section("Category mix", "◔")
            cat = pd.Series([i["category"] for i in inv]).value_counts().rename_axis("Category").reset_index(name="Items")
            st.bar_chart(cat, x="Category", y="Items", color="#2f6f4c", height=220)

    if plan:
        section("Today's meals", "🍽")
        today = plan["meal_plan"][0]
        cols = st.columns(3)
        for col, meal in zip(cols, ("breakfast", "lunch", "dinner")):
            with col:
                m = today[meal]
                st.markdown(f'<div class="fk-card"><div class="fk-meal-label">{meal}</div>'
                            f'<div class="fk-meal-name">{esc(m["dish"])}</div>'
                            f'<div class="fk-meal-uses">Uses: {esc(", ".join(m["uses"]) or "—")}</div></div>',
                            unsafe_allow_html=True)
    disclaimer()


def page_scan():
    page_header("Scan food", "Stage 1 · Upload one or more images. Gemini identifies each food item, its category, "
                "quantity, visible freshness and remaining shelf life.", eyebrow="Multimodal recognition")

    up_col, tip_col = st.columns([2, 1], gap="large")
    with up_col:
        files = st.file_uploader("Upload refrigerator, pantry or grocery images",
                                 type=["jpg", "jpeg", "png", "webp"], accept_multiple_files=True,
                                 help=f"Up to {MAX_IMAGES} images, {MAX_UPLOAD_MB} MB each.")
    with tip_col:
        st.markdown(
            '<div class="fk-card"><div class="fk-sub" style="margin-top:0">For best results</div><ul style="font-size:.86rem;'
            'padding-left:1.1rem;margin:.4rem 0 0 0"><li>Use good, even lighting</li><li>Open the fridge fully and '
            'shoot straight on</li><li>Keep labels facing the camera</li><li>Use separate photos for each shelf</li>'
            '</ul></div>', unsafe_allow_html=True)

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
            section(f"Preview · {len(images)} image(s) ready", "🖼")
            cols = st.columns(min(len(images), 4))
            for i, (name, img) in enumerate(images):
                with cols[i % len(cols)]:
                    st.image(img, caption=f"{name} · {img.size[0]}×{img.size[1]}", width="stretch")

    st.write("")
    analyse = st.button("Analyse images with Gemini", type="primary", disabled=not images or not gemini_ready())
    if analyse and images:
        with st.status("Analysing images with Gemini…", expanded=True) as status:
            try:
                status.write("Preprocessing complete: orientation fixed, converted to RGB, resized.")
                contents = [DETECTION_PROMPT.format(n=len(images))]
                for name, img in images:
                    contents.append(f"Image: {name}")
                    contents.append(img)
                status.write("Sending images to Gemini for food detection…")
                result, attempts = call_gemini_json(contents, validate_detection, temperature=0.2, status=status)
                status.write(f"JSON validated on attempt {attempts}.")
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
                    status.update(label=f"Detected {len(result['items'])} food item(s)", state="complete", expanded=False)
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
            metric_card("Items detected", len(detected), f"From {info['images']} image(s) at {info['time']}", accent=True)
        with c2:
            spoiled = sum(1 for d in detected if d["freshness"] == "Spoiled")
            metric_card("Visibly spoiled", spoiled, "Will be excluded from recipes")
        with c3:
            avg_conf = (sum(d["confidence"] for d in detected) / len(detected)) if detected else 0
            metric_card("Avg. confidence", f"{avg_conf:.0%}", f"Image quality: {info['quality']}")
        if info.get("summary"):
            st.caption(info["summary"])
        if detected:
            df = pd.DataFrame(detected)[["name", "category", "quantity", "unit", "freshness",
                                         "shelf_life_days", "storage", "confidence", "notes"]]
            st.dataframe(
                df, hide_index=True, width="stretch",
                column_config={
                    "name": "Item", "category": "Category", "quantity": "Qty", "unit": "Unit",
                    "freshness": "Freshness", "shelf_life_days": st.column_config.NumberColumn("Shelf life (days)"),
                    "storage": "Storage",
                    "confidence": st.column_config.ProgressColumn("Confidence", min_value=0, max_value=1, format="%.2f"),
                    "notes": "Visual notes",
                })
            if st.button("Review & confirm inventory →", type="primary"):
                go("Inventory")
                st.rerun()
        else:
            empty_state("No food found", "Try clearer, well-lit photos, or add items manually on the Inventory page.")
    disclaimer()


def page_inventory():
    page_header("Inventory", "Human-in-the-loop review · Correct names, quantities, freshness or shelf life, add "
                "missing items, then confirm.", eyebrow="Stage 1 · Confirmation")

    if st.session_state.draft_df is None:
        st.session_state.draft_df = items_to_df(st.session_state.inventory)

    status_html = (badge("Confirmed", "green") if st.session_state.inventory_confirmed
                   else badge("Awaiting confirmation", "amber"))
    st.markdown(f"Status: {status_html}", unsafe_allow_html=True)
    st.write("")

    edited = st.data_editor(
        st.session_state.draft_df,
        key=f"inv_editor_{st.session_state.editor_version}",
        num_rows="dynamic",
        hide_index=True,
        width="stretch",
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

    b1, b2, b3, _ = st.columns([1.3, 1, 1, 3])
    with b1:
        confirm = st.button("✓ Confirm inventory", type="primary", width="stretch")
    with b2:
        reset = st.button("Reset to AI detection", width="stretch", disabled=not st.session_state.detected)
    with b3:
        clear = st.button("Clear all", width="stretch")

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
            st.toast(f"Inventory confirmed with {len(items)} items.", icon="✅")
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
        section("Earliest Expiry First priority order", "⏱")
        if prioritised:
            pdf = pd.DataFrame(prioritised)[["rank", "name", "quantity", "unit", "category", "freshness",
                                             "shelf_life_days", "expiry_date", "urgency"]]

            def _style(v):
                return {"Critical": "background-color:#fbe9e5;color:#b4412f;font-weight:600",
                        "Use Soon": "background-color:#fdf3dc;color:#b7791f;font-weight:600",
                        "Fresh": "background-color:#eaf3df;color:#4d7c2a;font-weight:600"}.get(v, "")
            styler = pdf.style.map(_style, subset=["urgency"]) if hasattr(pdf.style, "map") \
                else pdf.style.applymap(_style, subset=["urgency"])
            st.dataframe(styler, hide_index=True, width="stretch", column_config={
                "rank": "#", "name": "Item", "quantity": "Qty", "unit": "Unit", "category": "Category",
                "freshness": "Freshness", "shelf_life_days": "Days left", "expiry_date": "Est. expiry",
                "urgency": "Priority"})
        if spoiled:
            st.markdown(f'<div class="fk-disclaimer"><b>Excluded from recipes (visibly spoiled):</b> '
                        f'{esc(", ".join(spoiled))}. Please discard these safely or compost them.</div>',
                        unsafe_allow_html=True)
        st.write("")
        if st.button("Continue to meal planner →", type="primary"):
            go("Meal Planner")
            st.rerun()
    disclaimer()


def page_planner():
    page_header("Meal planner", "Stage 2 · Tell FreshKeep about your household. Gemini builds recipes, a day-wise "
                "schedule, preservation advice and a shopping-gap list using Earliest Expiry First.",
                eyebrow="Zero-waste planning")

    inv = st.session_state.inventory
    if not inv or not st.session_state.inventory_confirmed:
        empty_state("Confirm your inventory first",
                    "Scan images or add items manually, then confirm the inventory to unlock planning.")
        st.write("")
        if st.button("Go to inventory", type="primary"):
            go("Inventory")
            st.rerun()
        return

    prefs = st.session_state.prefs
    form_col, side_col = st.columns([1.6, 1], gap="large")
    with form_col:
        with st.form("prefs_form"):
            st.markdown('<div class="fk-section" style="margin-top:0">Household profile</div>', unsafe_allow_html=True)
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
            submitted = st.form_submit_button("Generate zero-waste plan", type="primary", disabled=not gemini_ready())

    prioritised, spoiled = eef_prioritise(inv)
    with side_col:
        st.markdown('<div class="fk-section" style="margin-top:0">Priority inputs</div>', unsafe_allow_html=True)
        rows = "".join(
            f'<div class="fk-item"><div><div class="fk-item-name">{it["rank"]}. {esc(it["name"])}</div>'
            f'<div class="fk-item-meta">~{it["shelf_life_days"]} day(s) · {esc(it["quantity"])} {esc(it["unit"])}</div></div>'
            f'{urgency_badge(it["urgency"])}</div>' for it in prioritised[:7])
        more = f'<div class="fk-item-meta" style="padding-top:.5rem">+ {len(prioritised) - 7} more</div>' \
            if len(prioritised) > 7 else ""
        sp = f'<div class="fk-item-meta" style="padding-top:.5rem;color:#b4412f">Excluded: {esc(", ".join(spoiled))}</div>' \
            if spoiled else ""
        st.markdown(f'<div class="fk-card">{rows or "No usable items."}{more}{sp}</div>', unsafe_allow_html=True)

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
            with st.status("Generating your zero-waste plan…", expanded=True) as status:
                try:
                    status.write(f"Earliest Expiry First applied to {len(prioritised)} items "
                                 f"({len(spoiled)} spoiled excluded).")
                    status.write("Requesting recipes, meal schedule, preservation and shopping list from Gemini…")
                    plan, attempts = call_gemini_json(
                        [prompt],
                        lambda d: validate_plan(d, prefs["days"], allowed, spoiled_lower),
                        temperature=0.6, status=status)
                    status.write(f"Plan validated on attempt {attempts}.")
                    st.session_state.plan = plan
                    st.session_state.plan_meta = {"generated": datetime.now().strftime("%d %b %Y, %H:%M"),
                                                  **prefs}
                    saved = db_save_plan(prefs, inv, plan)
                    status.write("Saved to history." if saved else "History storage unavailable; plan kept in session.")
                    status.update(label="Plan ready", state="complete", expanded=False)
                except GeminiError as exc:
                    status.update(label="Plan generation failed", state="error", expanded=True)
                    st.error(str(exc))

    plan = st.session_state.plan
    if plan:
        meta = st.session_state.plan_meta or {}
        section("Plan overview", "📋")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            metric_card("Planning window", f"{len(plan['meal_plan'])} days",
                        f"{meta.get('household_size', '')} people", accent=True)
        with c2:
            metric_card("Recipes", len(plan["recipes"]), "Zero-waste dishes")
        with c3:
            used = {u.lower() for r in plan["recipes"] for u in r["priority_items_used"]}
            covered = sum(1 for p in prioritised if p["name"].lower() in used)
            metric_card("Priority items used", f"{covered}/{len(prioritised)}", "Covered by recipes")
        with c4:
            metric_card("To buy", len(plan["shopping_list"]), "Shopping-gap items")
        if plan["summary"]:
            st.markdown(f'<div class="fk-card" style="margin-top:1rem">{esc(plan["summary"])}</div>',
                        unsafe_allow_html=True)

        section("Day-wise meal schedule", "🗓")
        render_meal_plan(plan)
        nav1, nav2, nav3, _ = st.columns([1, 1, 1, 3])
        with nav1:
            if st.button("View recipes →", width="stretch"):
                go("Recipes")
                st.rerun()
        with nav2:
            if st.button("Preservation →", width="stretch"):
                go("Preservation")
                st.rerun()
        with nav3:
            if st.button("Shopping list →", width="stretch"):
                go("Shopping List")
                st.rerun()
        st.download_button("Download plan (JSON)", json.dumps({"meta": meta, "plan": plan}, indent=2),
                           file_name="freshkeep_plan.json", mime="application/json")
    disclaimer()


def render_meal_plan(plan):
    days = plan["meal_plan"]
    per_row = 3 if len(days) != 4 else 2
    start = date.today()
    for i in range(0, len(days), per_row):
        cols = st.columns(per_row, gap="medium")
        for col, d in zip(cols, days[i:i + per_row]):
            with col:
                day_date = start + timedelta(days=d["day"] - 1)
                meals = ""
                for meal in ("breakfast", "lunch", "dinner"):
                    m = d[meal]
                    note = f'<div class="fk-meal-uses"><i>{esc(m["note"])}</i></div>' if m["note"] else ""
                    meals += (f'<div class="fk-meal"><div class="fk-meal-label">{meal}</div>'
                              f'<div class="fk-meal-name">{esc(m["dish"])}</div>'
                              f'<div class="fk-meal-uses">Uses: {esc(", ".join(m["uses"]) or "—")}</div>{note}</div>')
                st.markdown(f'<div class="fk-day"><div class="fk-day-head"><div class="fk-day-title">Day {d["day"]}</div>'
                            f'<div class="fk-item-meta">{day_date.strftime("%a, %d %b")}</div></div>{meals}</div>',
                            unsafe_allow_html=True)


def page_recipes():
    page_header("Zero-waste recipes", "AI-generated recipes that use your earliest-expiring ingredients first.",
                eyebrow="Stage 2 · Results")
    plan = st.session_state.plan
    if not plan:
        empty_state("No recipes yet", "Generate a plan in the Meal Planner to see recipes here.")
        return

    types_available = sorted({r["meal_type"] for r in plan["recipes"]})
    filt = st.segmented_control("Filter by meal", ["All"] + types_available, default="All", key="recipe_filter") \
        if hasattr(st, "segmented_control") else "All"
    recipes = [r for r in plan["recipes"] if filt in (None, "All") or r["meal_type"] == filt]

    cols = st.columns(3, gap="medium")
    for idx, r in enumerate(recipes):
        with cols[idx % 3]:
            chips = (badge(r["meal_type"], "dark") + badge(f"⏱ {r['prep_time_min'] + r['cook_time_min']} min", "grey") +
                     badge(f"Serves {r['servings']}", "grey") + badge(r["difficulty"], "amber" if r["difficulty"] != "Easy" else "green"))
            chips += "".join(badge(t, "green") for t in r["diet_tags"][:3])
            priority = ", ".join(r["priority_items_used"]) or "—"
            buy_tag = ' <span class="fk-badge fk-b-amber">buy</span>'
            ings = "".join(
                f'<li>{esc(i["amount"])} {esc(i["item"])}{"" if i["from_inventory"] else buy_tag}</li>'
                for i in r["ingredients"])
            steps = "".join(f"<li>{esc(s)}</li>" for s in r["instructions"])
            tip = (f'<div class="fk-sub">Zero-waste tip</div><div style="font-size:.86rem">{esc(r["zero_waste_tip"])}</div>'
                   if r["zero_waste_tip"] else "")
            st.markdown(
                f'<div class="fk-recipe"><div class="fk-recipe-title">{esc(r["name"])}</div>'
                f'<div class="fk-chips">{chips}</div>'
                f'<div class="fk-recipe-desc">{esc(r["description"])}</div>'
                f'<div class="fk-item-meta"><b>Prep</b> {r["prep_time_min"]} min · <b>Cook</b> {r["cook_time_min"]} min</div>'
                f'<div class="fk-sub">Priority items used</div><div style="font-size:.86rem">{esc(priority)}</div>'
                f'<div class="fk-sub">Ingredients</div><ul>{ings}</ul>'
                f'<div class="fk-sub">Instructions</div><ol>{steps}</ol>{tip}</div>',
                unsafe_allow_html=True)
    if plan["safety_notes"]:
        section("Food-safety notes", "⚠")
        st.markdown('<div class="fk-card"><ul style="margin:0;padding-left:1.1rem">' +
                    "".join(f"<li>{esc(n)}</li>" for n in plan["safety_notes"]) + "</ul></div>", unsafe_allow_html=True)
    disclaimer()


def page_preservation():
    page_header("Preservation guide", "Structured recommendations to extend shelf life for items you won't use in time.",
                eyebrow="Stage 2 · Results")
    plan = st.session_state.plan
    if not plan:
        empty_state("No recommendations yet", "Generate a plan in the Meal Planner first.")
        return
    pres = plan["preservation"]
    if not pres:
        empty_state("Nothing needs preserving", "All items are scheduled to be used before they expire.")
    else:
        inv_map = {i["name"].lower(): i for i in st.session_state.inventory}
        c1, c2 = st.columns(2, gap="large")
        for idx, p in enumerate(pres):
            src = inv_map.get(p["item"].lower())
            extra = urgency_badge(urgency_label(src["shelf_life_days"], src["freshness"])) if src else ""
            with (c1 if idx % 2 == 0 else c2):
                st.markdown(
                    f'<div class="fk-pres"><div style="display:flex;justify-content:space-between;align-items:center">'
                    f'<div class="fk-pres-title">{esc(p["item"])}</div><div>{badge(p["method"], "dark")} {extra}</div></div>'
                    f'<div class="fk-pres-grid"><div><b>How to store</b>{esc(p["storage"] or "—")}</div>'
                    f'<div><b>Extends shelf life</b>{esc(p["extends_by"])}</div>'
                    f'<div><b>Tip</b>{esc(p["tip"] or "—")}</div></div></div>', unsafe_allow_html=True)
        with st.expander("View as table"):
            st.dataframe(pd.DataFrame(pres), hide_index=True, width="stretch")
    if plan["waste_reduction_tips"]:
        section("Waste-reduction tips", "♻")
        st.markdown('<div class="fk-card"><ul style="margin:0;padding-left:1.1rem">' +
                    "".join(f"<li>{esc(t)}</li>" for t in plan["waste_reduction_tips"]) + "</ul></div>",
                    unsafe_allow_html=True)
    disclaimer()


def page_shopping():
    page_header("Shopping-gap list", "Only what you need to complete the plan — nothing that's already in your kitchen.",
                eyebrow="Stage 2 · Results")
    plan = st.session_state.plan
    if not plan:
        empty_state("No shopping list yet", "Generate a plan in the Meal Planner first.")
        return
    items = plan["shopping_list"]
    if not items:
        empty_state("Nothing to buy", "Your current inventory covers the whole plan.")
        return
    df = pd.DataFrame(items)
    c1, c2, c3 = st.columns(3)
    with c1:
        metric_card("Items to buy", len(df), "Across all categories", accent=True)
    with c2:
        metric_card("High priority", int((df["priority"] == "High").sum()), "Needed early in the plan")
    with c3:
        metric_card("Categories", df["category"].nunique(), "Store sections")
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
    st.download_button("Download list (.txt)", txt, file_name="freshkeep_shopping_list.txt", mime="text/plain")


def page_history():
    page_header("History", "Scans and plans stored in the local SQLite database.", eyebrow="Records")
    _, path = get_db()
    st.caption(f"Database: `{path}`. On Streamlit Community Cloud local storage is temporary and resets when the "
               "app restarts or sleeps; download anything you want to keep.")
    tab1, tab2 = st.tabs(["Meal plans", "Image scans"])
    with tab1:
        plans = db_query("SELECT id, created_at, household_size, diet, allergies, days, plan_json, inventory_json "
                         "FROM plans ORDER BY id DESC LIMIT 50")
        if plans.empty:
            empty_state("No saved plans", "Plans you generate will appear here.")
        else:
            show = plans[["id", "created_at", "household_size", "diet", "allergies", "days"]].copy()
            show["recipes"] = plans["plan_json"].apply(lambda s: len(json.loads(s).get("recipes", [])) if s else 0)
            st.dataframe(show, hide_index=True, width="stretch", column_config={
                "id": "#", "created_at": "Created", "household_size": "People", "diet": "Diet",
                "allergies": "Allergies", "days": "Days", "recipes": "Recipes"})
            pick = st.selectbox("Open a saved plan", plans["id"].tolist(),
                                format_func=lambda i: f"Plan #{i} · {plans.loc[plans['id'] == i, 'created_at'].iloc[0]}")
            c1, c2, _ = st.columns([1, 1, 3])
            with c1:
                if st.button("Load into dashboard", type="primary", width="stretch"):
                    row = plans.loc[plans["id"] == pick].iloc[0]
                    try:
                        st.session_state.plan = json.loads(row["plan_json"])
                        st.session_state.inventory = json.loads(row["inventory_json"])
                        st.session_state.inventory_confirmed = True
                        st.session_state.draft_df = items_to_df(st.session_state.inventory)
                        st.session_state.editor_version += 1
                        st.session_state.plan_meta = {"generated": row["created_at"],
                                                      "household_size": int(row["household_size"]),
                                                      "days": int(row["days"])}
                        st.toast("Plan loaded.", icon="📂")
                        go("Meal Planner")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Could not load this plan: {exc}")
            with c2:
                row = plans.loc[plans["id"] == pick].iloc[0]
                st.download_button("Download JSON", row["plan_json"], file_name=f"freshkeep_plan_{pick}.json",
                                   mime="application/json", width="stretch")
    with tab2:
        scans = db_query("SELECT id, created_at, image_count, item_count, items_json FROM scans ORDER BY id DESC LIMIT 50")
        if scans.empty:
            empty_state("No scans yet", "Image analyses will appear here.")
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
