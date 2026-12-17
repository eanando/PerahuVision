from __future__ import annotations

import hashlib
import html
import shutil
import time
import urllib.request
from io import BytesIO
from pathlib import Path

import numpy as np
import onnxruntime as ort
import streamlit as st
from PIL import Image

from preprocess import preprocess

# -----------------------------------------------------------------------------
# Konfigurasi aplikasi — PerahuVision UI v3 (wide layout + reliable theme selector)
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="PerahuVision | Klasifikasi Perahu Tradisional",
    page_icon="🛶",
    layout="wide",
    initial_sidebar_state="expanded",
)

RELEASE_URL = "https://github.com/eanando/perahuvision/releases/download/v1.0/"
MODEL_FILE = "vision_fp32.onnx"  # Gunakan vision_int8.onnx jika RAM server tidak mencukupi.
TEXT_FILE = "text_e7.npy"
CLASSES = ["Katinting", "Bagan Perahu", "Koli-koli"]
# Ambang awal dibuat lebih konservatif setelah contoh poster mendapat skor 0.17615.
# Nilai ini tetap perlu divalidasi dengan kumpulan foto kelas dan non-kelas yang terpisah.
MIN_SCORE = 0.20
MIN_MARGIN = 0.01

INFO = {
    "Katinting": "Perahu kayu panjang bermotor, biasanya menggunakan mesin tempel atau poros baling-baling di bagian belakang.",
    "Bagan Perahu": "Perahu penangkap ikan yang memiliki rangka atau tiang tinggi untuk menopang jaring angkat.",
    "Koli-koli": "Perahu kayu kecil, ramping, dan umumnya digerakkan menggunakan dayung.",
}

# -----------------------------------------------------------------------------
# Pengunduhan dan pemuatan model
# -----------------------------------------------------------------------------
def download_asset(filename: str) -> Path:
    """Gunakan file lokal jika tersedia; jika tidak, unduh dari GitHub Release."""
    model_dir = Path("model")
    model_dir.mkdir(parents=True, exist_ok=True)
    destination = model_dir / filename

    if destination.exists() and destination.stat().st_size > 0:
        return destination

    temporary = destination.with_name(destination.name + ".part")
    request = urllib.request.Request(
        RELEASE_URL + filename,
        headers={"User-Agent": "PerahuVision-Streamlit"},
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            with temporary.open("wb") as output:
                shutil.copyfileobj(response, output, length=8 * 1024 * 1024)
        if not temporary.exists() or temporary.stat().st_size == 0:
            raise RuntimeError(f"File {filename} terunduh dalam keadaan kosong.")
        temporary.replace(destination)
    except Exception:
        if temporary.exists():
            temporary.unlink(missing_ok=True)
        raise

    return destination


@st.cache_resource(show_spinner=False)
def load_model():
    """Muat ONNX image encoder dan embedding teks E7 satu kali per sesi server."""
    model_path = download_asset(MODEL_FILE)
    text_path = download_asset(TEXT_FILE)

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    options.enable_cpu_mem_arena = False
    options.enable_mem_pattern = False

    session = ort.InferenceSession(
        str(model_path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    text_embeddings = np.load(text_path, allow_pickle=False).astype(np.float32)

    if text_embeddings.ndim != 2 or text_embeddings.shape[0] != len(CLASSES):
        raise ValueError(
            "Format text_e7.npy tidak sesuai. Seharusnya berisi satu embedding untuk setiap dari 3 kelas."
        )

    return session, text_embeddings


def get_prediction_state(scores: np.ndarray) -> dict:
    """Terapkan ambang luar kategori dan ambang ketidakpastian yang digunakan aplikasi."""
    order = np.argsort(scores)[::-1]
    top_index = int(order[0])
    top_score = float(scores[top_index])
    second_score = float(scores[int(order[1])])
    margin = top_score - second_score

    if top_score < MIN_SCORE:
        state = "outside"
    elif margin < MIN_MARGIN:
        state = "ambiguous"
    else:
        state = "predicted"

    return {
        "state": state,
        "order": order,
        "top_index": top_index,
        "top_class": CLASSES[top_index],
        "top_score": top_score,
        "second_score": second_score,
        "margin": margin,
    }


# -----------------------------------------------------------------------------
# Tampilan dan tema
# -----------------------------------------------------------------------------
# Pilihan tema disimpan sebagai state aplikasi dan diubah melalui callback tombol.
# Menggunakan st.button + callback menghindari perilaku radio yang sebelumnya
# membuat pilihan terlihat berubah tetapi palet CSS tidak selalu ter-render ulang.
if "pv_theme" not in st.session_state:
    st.session_state["pv_theme"] = "light"


def set_theme(value: str) -> None:
    """Simpan tema sebelum Streamlit menjalankan ulang aplikasi."""
    if value in {"light", "dark"}:
        st.session_state["pv_theme"] = value


theme = st.session_state.get("pv_theme", "light")

if theme == "dark":
    palette = {
        "bg": "#081720",
        "bg2": "#102630",
        "surface": "#142d38",
        "surface2": "#193743",
        "ink": "#edf6f7",
        "muted": "#adc1c8",
        "line": "#31505b",
        "accent": "#38c8a8",
        "accent_hover": "#25aa8e",
        "accent_ink": "#06241f",
        "hero1": "#123c40",
        "hero2": "#17384f",
        "success": "#153e35",
        "warning": "#493b24",
        "danger": "#492832",
        "shadow": "rgba(0,0,0,.28)",
        "scheme": "dark",
    }
else:
    palette = {
        "bg": "#f2f8f8",
        "bg2": "#eaf3f4",
        "surface": "#ffffff",
        "surface2": "#f8fcfc",
        "ink": "#163442",
        "muted": "#71858e",
        "line": "#dce8e9",
        "accent": "#119b80",
        "accent_hover": "#087f6b",
        "accent_ink": "#ffffff",
        "hero1": "#e0f4ee",
        "hero2": "#e2eef7",
        "success": "#e7f6f0",
        "warning": "#fff5e4",
        "danger": "#fff0f1",
        "shadow": "rgba(20,65,78,.07)",
        "scheme": "light",
    }

css = r"""
<style>
/* Tema dipasang pada root dokumen dan seluruh kontainer Streamlit. */
:root, html, body, #root, .stApp,
[data-testid="stApp"], [data-testid="stAppViewContainer"],
[data-testid="stMain"], [data-testid="stMainBlockContainer"],
[data-testid="stSidebar"] {
  --pv-bg: @BG@;
  --pv-bg2: @BG2@;
  --pv-surface: @SURFACE@;
  --pv-surface2: @SURFACE2@;
  --pv-ink: @INK@;
  --pv-muted: @MUTED@;
  --pv-line: @LINE@;
  --pv-accent: @ACCENT@;
  --pv-accent-hover: @ACCENT_HOVER@;
  --pv-accent-ink: @ACCENT_INK@;
  --pv-hero1: @HERO1@;
  --pv-hero2: @HERO2@;
  --pv-success: @SUCCESS@;
  --pv-warning: @WARNING@;
  --pv-danger: @DANGER@;
  --pv-shadow: @SHADOW@;
  --background-color: @BG@ !important;
  --secondary-background-color: @SURFACE@ !important;
  --text-color: @INK@ !important;
  --primary-color: @ACCENT@ !important;
  --border-color: @LINE@ !important;
  color-scheme: @SCHEME@ !important;
}
html, body, #root, .stApp, [data-testid="stApp"],
[data-testid="stAppViewContainer"], [data-testid="stMain"],
[data-testid="stMainBlockContainer"] {
  background: var(--pv-bg) !important;
  color: var(--pv-ink) !important;
  color-scheme: @SCHEME@ !important;
}
[data-testid="stAppViewContainer"] > .main,
[data-testid="stMain"], [data-testid="stMainBlockContainer"] {
  background: radial-gradient(circle at 90% 2%, rgba(40,165,160,.10), transparent 30rem),
              linear-gradient(145deg, var(--pv-bg), var(--pv-bg2)) !important;
  color: var(--pv-ink) !important;
}
[data-testid="stMainBlockContainer"] { max-width: 100% !important; }
[data-testid="stHeader"], [data-testid="stToolbar"] { background: transparent !important; }
[data-testid="stDecoration"] { display: none !important; }
[data-testid="stVerticalBlock"], [data-testid="stHorizontalBlock"] { color: var(--pv-ink) !important; }
.block-container {
  width: 100% !important; max-width: 100% !important;
  margin-left: auto !important; margin-right: auto !important;
  padding: 1.35rem clamp(1.15rem, 3.2vw, 3.6rem) 3.4rem !important;
}

/* Teks bawaan, termasuk widget label dan caption. */
.stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2,
.stApp h3, .stApp h4, .stApp [data-testid="stMarkdownContainer"],
.stApp [data-testid="stWidgetLabel"], .stApp [data-testid="stText"] {
  color: var(--pv-ink) !important;
}
.stApp [data-testid="stCaptionContainer"],
.stApp [data-testid="stCaptionContainer"] p { color: var(--pv-muted) !important; }

/* Header brand */
.pv-brand { display:flex; align-items:center; gap:14px; min-height:58px; }
.pv-logo {
  width:54px; height:54px; flex:0 0 54px; border-radius:18px;
  display:flex; align-items:center; justify-content:center; font-size:27px;
  background:linear-gradient(145deg,#20b79c,#55a9bf);
  box-shadow:0 9px 24px rgba(17,155,128,.20);
}
.pv-brand-name { color:var(--pv-ink); font-size:1.28rem; font-weight:900; line-height:1.15; letter-spacing:-.035em; }
.pv-brand-caption { color:var(--pv-muted); font-size:.62rem; letter-spacing:.17em; margin-top:6px; font-weight:850; }
.pv-brand-caption span { color:var(--pv-accent); padding:0 3px; }

/* Buttons, including the theme selector. */
.stButton > button {
  min-height:42px; border-radius:13px !important;
  border:1px solid var(--pv-line) !important;
  background:var(--pv-surface) !important;
  color:var(--pv-ink) !important;
  font-weight:800 !important;
  transition:transform .16s ease, border-color .16s ease, background .16s ease;
}
.stButton > button:hover { border-color:var(--pv-accent) !important; transform:translateY(-1px); }
.stButton > button[kind="primary"] {
  background:var(--pv-accent) !important;
  border-color:var(--pv-accent) !important;
  color:var(--pv-accent-ink) !important;
}
.stButton > button[kind="primary"] p,
.stButton > button[kind="primary"] span { color:var(--pv-accent-ink) !important; }

/* Sidebar dashboard navigation */
[data-testid="stSidebar"] {
  min-width: 258px !important;
  max-width: 258px !important;
  background:var(--pv-surface) !important;
  border-right:1px solid var(--pv-line) !important;
}
[data-testid="stSidebar"] > div:first-child {
  background:var(--pv-surface) !important;
  padding:1.15rem .9rem 1.5rem !important;
}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap:.55rem !important; }
.pv-side-heading {
  color:var(--pv-muted); font-size:.66rem; font-weight:950;
  letter-spacing:.17em; text-transform:uppercase;
  padding:8px 10px 11px; margin:0 0 5px;
  border-bottom:1px solid var(--pv-line);
}
.st-key-pv_navigation div[data-testid="stRadio"] > label { display:none !important; }
.st-key-pv_navigation div[role="radiogroup"] {
  display:flex !important; flex-direction:column !important;
  align-items:stretch !important; gap:6px !important;
  width:100%; background:transparent !important;
  border:0 !important; border-radius:0 !important;
  padding:4px 0 !important; margin:0 !important;
  box-shadow:none !important;
}
.st-key-pv_navigation div[role="radiogroup"] label {
  display:flex !important; align-items:center !important; justify-content:flex-start !important;
  width:100% !important; min-height:45px !important;
  border-radius:11px !important; padding:10px 13px !important;
  margin:0 !important; border:1px solid transparent !important;
  background:transparent !important; color:var(--pv-muted) !important;
  font-weight:750 !important; cursor:pointer !important;
  transition:background .16s ease, color .16s ease, border-color .16s ease;
}
.st-key-pv_navigation div[role="radiogroup"] label:hover {
  background:var(--pv-bg2) !important; color:var(--pv-ink) !important;
}
.st-key-pv_navigation div[role="radiogroup"] label:has(input:checked) {
  background:var(--pv-success) !important; color:var(--pv-accent) !important;
  border-color:color-mix(in srgb, var(--pv-accent) 26%, transparent) !important;
}
.st-key-pv_navigation div[role="radiogroup"] label p,
.st-key-pv_navigation div[role="radiogroup"] label span { color:inherit !important; }
.st-key-pv_navigation [data-baseweb="radio"] { background:transparent !important; }
.st-key-pv_navigation [data-baseweb="radio"] > div:first-child {
  width:8px !important; height:8px !important; min-width:8px !important;
  border:1px solid var(--pv-muted) !important; background:transparent !important;
  margin-right:11px !important;
}
.st-key-pv_navigation label:has(input:checked) [data-baseweb="radio"] > div:first-child {
  border:2px solid var(--pv-accent) !important; background:var(--pv-accent) !important;
}
.pv-sidebar-meta {
  margin-top:18px; padding:14px 13px; border:1px solid var(--pv-line);
  border-radius:13px; background:var(--pv-bg2);
}
.pv-sidebar-meta small {
  display:block; color:var(--pv-muted); font-size:.61rem; font-weight:900;
  letter-spacing:.14em; text-transform:uppercase; margin-bottom:6px;
}
.pv-sidebar-meta strong { display:block; color:var(--pv-ink); font-size:.88rem; }
.pv-sidebar-meta span { display:block; color:var(--pv-muted); font-size:.72rem; margin-top:4px; }
/* Compact icon-only theme switch */
.st-key-pv_theme_toggle > div { display:flex; justify-content:flex-end; }
.st-key-pv_theme_toggle button {
  width:44px !important; min-width:44px !important; height:44px !important;
  min-height:44px !important; padding:0 !important; border-radius:13px !important;
  font-size:1.25rem !important; line-height:1 !important;
  background:var(--pv-surface) !important; border:1px solid var(--pv-line) !important;
  color:var(--pv-ink) !important; box-shadow:0 5px 15px var(--pv-shadow) !important;
}
.st-key-pv_theme_toggle button p { font-size:1.2rem !important; color:var(--pv-ink) !important; }

/* Hero */
.pv-hero {
  position:relative; isolation:isolate; overflow:hidden;
  display:grid; grid-template-columns:minmax(0,1.65fr) minmax(210px,.75fr);
  gap:24px; align-items:center; border:1px solid var(--pv-line);
  border-radius:28px; padding:40px 42px; margin:.65rem 0 1.3rem;
  background:linear-gradient(118deg,var(--pv-hero1),var(--pv-hero2));
  box-shadow:0 16px 38px var(--pv-shadow);
}
.pv-hero:before {
  content:""; position:absolute; width:380px; height:380px; right:-110px; top:-210px;
  border:1px solid rgba(35,167,153,.22); border-radius:50%;
  box-shadow:0 0 0 32px rgba(35,167,153,.045),0 0 0 66px rgba(35,167,153,.03); z-index:-1;
}
.pv-kicker { color:var(--pv-accent); font-size:.69rem; font-weight:950; letter-spacing:.19em; text-transform:uppercase; margin-bottom:13px; }
.pv-hero h1 { color:var(--pv-ink); font-size:clamp(2.05rem,4vw,3.35rem); line-height:1.06; letter-spacing:-.055em; margin:0 0 17px; font-weight:950; }
.pv-hero p { color:var(--pv-muted); font-size:1rem; line-height:1.8; max-width:760px; margin:0; }
.pv-chip-row { display:flex; flex-wrap:wrap; gap:8px; margin-top:22px; }
.pv-chip { display:inline-flex; align-items:center; gap:7px; border:1px solid var(--pv-line); background:rgba(255,255,255,.14); color:var(--pv-ink); padding:7px 11px; border-radius:99px; font-size:.72rem; font-weight:850; }
.pv-hero-art { min-height:180px; display:flex; align-items:center; justify-content:center; position:relative; }
.pv-orbit { width:190px; height:190px; border:1px solid rgba(40,160,153,.30); border-radius:50%; display:flex; align-items:center; justify-content:center; position:relative; box-shadow:0 0 0 18px rgba(40,160,153,.045),0 0 0 42px rgba(40,160,153,.025); }
.pv-orbit:before,.pv-orbit:after { content:""; position:absolute; border:1px dashed rgba(40,160,153,.35); border-radius:50%; inset:17px; }
.pv-orbit:after { inset:42px; border-style:solid; opacity:.6; }
.pv-boat-mark { z-index:1; font-size:4.4rem; filter:drop-shadow(0 9px 12px rgba(0,0,0,.16)); }
.pv-orbit-label { position:absolute; bottom:-8px; background:var(--pv-surface); border:1px solid var(--pv-line); border-radius:99px; padding:7px 12px; color:var(--pv-muted); font-size:.65rem; font-weight:900; letter-spacing:.13em; white-space:nowrap; }

/* Cards and sections */
.pv-section-title { color:var(--pv-ink); font-size:1.42rem; font-weight:950; letter-spacing:-.035em; margin:1.35rem 0 .25rem; }
.pv-section-subtitle { color:var(--pv-muted); font-size:.91rem; line-height:1.7; margin:0 0 1rem; }
.pv-card { background:var(--pv-surface); border:1px solid var(--pv-line); border-radius:21px; padding:22px 23px; height:100%; box-shadow:0 8px 24px var(--pv-shadow); }
.pv-eyebrow { color:var(--pv-muted); font-size:.65rem; font-weight:950; letter-spacing:.17em; text-transform:uppercase; margin-bottom:9px; }
.pv-card-title { color:var(--pv-ink); font-size:1.17rem; font-weight:900; margin-bottom:7px; line-height:1.35; }
.pv-card-copy { color:var(--pv-muted); font-size:.88rem; line-height:1.72; }
.pv-stat { min-height:126px; position:relative; overflow:hidden; }
.pv-stat:after { content:""; position:absolute; width:92px; height:92px; border:1px solid var(--pv-line); border-radius:50%; right:-35px; bottom:-48px; box-shadow:0 0 0 13px var(--pv-bg2); opacity:.65; }
.pv-stat .pv-card-title { font-size:1.42rem; letter-spacing:-.03em; }
.pv-feature { min-height:190px; }
.pv-feature-icon { width:45px; height:45px; display:flex; align-items:center; justify-content:center; border-radius:15px; background:var(--pv-bg2); color:var(--pv-accent); font-size:1.25rem; margin-bottom:14px; }
.pv-cta { background:linear-gradient(110deg,var(--pv-surface),var(--pv-bg2)); border:1px solid var(--pv-line); border-radius:20px; padding:21px 24px; margin-top:20px; }
.pv-note { background:var(--pv-bg2); border:1px solid var(--pv-line); border-left:4px solid var(--pv-accent); color:var(--pv-muted); border-radius:0 13px 13px 0; padding:15px 18px; font-size:.82rem; line-height:1.7; margin-top:16px; }
.pv-note b { color:var(--pv-ink); }

/* Status and results */
.pv-status { border-radius:16px; padding:16px 19px; border:1px solid var(--pv-line); margin:15px 0; }
.pv-status-title { color:var(--pv-ink); font-weight:900; font-size:.98rem; margin-bottom:5px; }
.pv-status-copy { color:var(--pv-muted); font-size:.85rem; line-height:1.65; }
.pv-status-danger { background:var(--pv-danger); border-color:#c97983; }
.pv-status-warning { background:var(--pv-warning); border-color:#c79b4b; }
.pv-status-success { background:var(--pv-success); border-color:#55ad91; }
.pv-result { min-height:230px; background:var(--pv-bg2); border:1px solid var(--pv-line); border-radius:20px; padding:23px; }
.pv-result-label { color:var(--pv-muted); font-size:.65rem; letter-spacing:.16em; font-weight:950; text-transform:uppercase; margin-bottom:11px; }
.pv-result-value { font-size:1.95rem; line-height:1.2; font-weight:950; margin-bottom:11px; letter-spacing:-.04em; }
.pv-result-value.good { color:var(--pv-accent); }
.pv-result-value.warn { color:#d59d3e; }
.pv-result-value.bad { color:#dc6876; }
.pv-score-row { margin:15px 0 17px; }
.pv-score-head { display:flex; align-items:center; justify-content:space-between; gap:12px; color:var(--pv-ink); font-weight:800; font-size:.86rem; margin-bottom:7px; }
.pv-score-number { color:var(--pv-muted); font-variant-numeric:tabular-nums; font-family:ui-monospace,monospace; }
.pv-track { height:9px; background:var(--pv-line); border-radius:99px; overflow:hidden; }
.pv-fill { height:100%; background:linear-gradient(90deg,#139a80,#36a5bd); border-radius:99px; }
.pv-footer { text-align:center; color:var(--pv-muted); font-size:.67rem; letter-spacing:.12em; line-height:1.9; padding-top:30px; }

/* Streamlit widgets: file uploader, inputs, alerts, progress and tables. */
[data-testid="stFileUploader"] { background:var(--pv-surface2) !important; border:1px dashed var(--pv-line) !important; border-radius:17px !important; padding:11px !important; }
[data-testid="stFileUploaderDropzone"], [data-testid="stFileUploaderDropzone"] > div,
[data-testid="stFileUploader"] section { background:var(--pv-surface2) !important; color:var(--pv-ink) !important; border-color:var(--pv-line) !important; }
[data-testid="stFileUploader"] button { background:var(--pv-surface) !important; color:var(--pv-ink) !important; border:1px solid var(--pv-line) !important; }
[data-testid="stFileUploader"] small, [data-testid="stFileUploaderDropzoneInstructions"] { color:var(--pv-muted) !important; }
[data-testid="stImage"] img { border-radius:16px; border:1px solid var(--pv-line); }
[data-testid="stProgress"] > div { background:var(--pv-line) !important; }
[data-testid="stProgress"] [role="progressbar"] > div { background:linear-gradient(90deg,#139a80,#36a5bd) !important; }
[data-testid="stAlert"], [data-testid="stExpander"], [data-testid="stExpander"] details { background:var(--pv-surface) !important; color:var(--pv-ink) !important; border-color:var(--pv-line) !important; }
[data-testid="stAlert"] p, [data-testid="stAlert"] span { color:var(--pv-ink) !important; }
input, textarea, select, [data-baseweb="select"] > div,
[data-baseweb="input"] > div, [data-baseweb="textarea"] textarea,
[data-testid="stTextInput"] input, [data-testid="stNumberInput"] input,
[data-testid="stDateInput"] input, [data-testid="stTimeInput"] input {
  background-color:var(--pv-surface) !important; color:var(--pv-ink) !important;
  border-color:var(--pv-line) !important;
}
[data-baseweb="popover"], [data-baseweb="menu"], [role="listbox"] {
  background:var(--pv-surface) !important; color:var(--pv-ink) !important;
}
[data-baseweb="menu"] *, [role="option"] { color:var(--pv-ink) !important; }

@media (min-width: 1500px) {
  .block-container { padding-left:3.6vw !important; padding-right:3.6vw !important; }
  .pv-hero { padding:clamp(40px,3.4vw,62px); }
}
@media (max-width: 850px) {
  [data-testid="stSidebar"] { min-width:220px !important; max-width:220px !important; }
  .block-container { padding:1rem 1rem 2.2rem !important; }
  .pv-hero { grid-template-columns:1fr; padding:29px 25px; }
  .pv-hero-art { display:none; }
  .pv-brand-caption { letter-spacing:.1em; }
  .pv-card { padding:19px; }
}
@media (max-width: 560px) {
  [data-testid="stSidebar"] { min-width: min(82vw, 270px) !important; max-width: min(82vw, 270px) !important; }
  .block-container { padding:.8rem .75rem 2rem !important; }
  .pv-brand-name { font-size:1.05rem; }
  .pv-logo { width:44px; height:44px; flex-basis:44px; }
  .pv-brand-caption { font-size:.52rem; }
}
</style>
"""

replacements = {
    "@BG@": palette["bg"], "@BG2@": palette["bg2"],
    "@SURFACE@": palette["surface"], "@SURFACE2@": palette["surface2"],
    "@INK@": palette["ink"], "@MUTED@": palette["muted"],
    "@LINE@": palette["line"], "@ACCENT@": palette["accent"],
    "@ACCENT_HOVER@": palette["accent_hover"], "@ACCENT_INK@": palette["accent_ink"],
    "@HERO1@": palette["hero1"], "@HERO2@": palette["hero2"],
    "@SUCCESS@": palette["success"], "@WARNING@": palette["warning"],
    "@DANGER@": palette["danger"], "@SHADOW@": palette["shadow"],
    "@SCHEME@": palette["scheme"],
}
for old, new_value in replacements.items():
    css = css.replace(old, new_value)
st.markdown(css, unsafe_allow_html=True)

# Header utama: identitas di kiri, satu tombol tema berbentuk ikon di kanan.
brand_col, theme_col = st.columns([12, 0.7], vertical_alignment="center")
with brand_col:
    st.markdown(
        """
        <div class="pv-brand">
          <div class="pv-logo">🛶</div>
          <div class="pv-brand-copy">
            <div class="pv-brand-name">PerahuVision</div>
            <div class="pv-brand-caption">SULAWESI TENGGARA <span>·</span> COMPUTER VISION</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

def toggle_theme() -> None:
    """Beralih antara tema terang dan gelap melalui satu tombol ikon."""
    current = st.session_state.get("pv_theme", "light")
    st.session_state["pv_theme"] = "dark" if current == "light" else "light"

with theme_col:
    theme_icon = "☀️" if theme == "light" else "🌙"
    theme_help = "Tema terang aktif — klik untuk beralih ke gelap" if theme == "light" else "Tema gelap aktif — klik untuk beralih ke terang"
    st.button(
        theme_icon,
        key="pv_theme_toggle",
        help=theme_help,
        on_click=toggle_theme,
        type="secondary",
    )

# Navigasi halaman berada di sidebar kiri, seperti dashboard aplikasi.
if "pv_navigation" not in st.session_state:
    st.session_state["pv_navigation"] = "Beranda"

def go_to_classification() -> None:
    """Pindah ke halaman klasifikasi melalui callback Streamlit."""
    st.session_state["pv_navigation"] = "Klasifikasi"

def save_uploaded_image() -> None:
    """Salin file dari state widget ke state aplikasi yang tidak dihapus saat pindah halaman."""
    upload = st.session_state.get("pv_image_upload_widget")
    if upload is None:
        return
    raw = upload.getvalue()
    if not raw:
        return
    signature = hashlib.sha256(raw).hexdigest()
    if signature != st.session_state.get("pv_active_image"):
        st.session_state["pv_uploaded_image_bytes"] = raw
        st.session_state["pv_uploaded_image_name"] = upload.name
        st.session_state["pv_active_image"] = signature
        st.session_state.pop("pv_last_result", None)

with st.sidebar:
    st.markdown('<div class="pv-side-heading">MENU UTAMA</div>', unsafe_allow_html=True)
    page = st.radio(
        "Navigasi PerahuVision",
        ["Beranda", "Klasifikasi", "Jenis perahu", "Metodologi", "Tentang"],
        horizontal=False,
        label_visibility="collapsed",
        key="pv_navigation",
    )
    st.markdown(
        """
        <div class="pv-sidebar-meta">
          <small>Model aktif</small>
          <strong>CLIP ViT-L/14</strong>
          <span>Prompt E7 · Zero-shot</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_card(eyebrow: str, title: str, copy: str = "", extra_class: str = "") -> None:
    st.markdown(
        f"""
        <div class="pv-card {extra_class}">
          <div class="pv-eyebrow">{eyebrow}</div>
          <div class="pv-card-title">{title}</div>
          <div class="pv-card-copy">{copy}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_footer() -> None:
    st.markdown(
        """
        <div class="pv-footer">
          PERAHUVISION · DEMONSTRASI PENELITIAN COMPUTER VISION · SULAWESI TENGGARA<br>
          OpenAI CLIP ViT-L/14 · Prompt E7 · Zero-shot image classification
        </div>
        """,
        unsafe_allow_html=True,
    )


# -----------------------------------------------------------------------------
# Beranda
# -----------------------------------------------------------------------------
if page == "Beranda":
    st.markdown(
        """
        <div class="pv-hero">
          <div class="pv-hero-copy">
            <div class="pv-kicker">Vision-language · Zero-shot image classification</div>
            <h1>Mengenali perahu.<br>Memahami karakter visualnya.</h1>
            <p>PerahuVision membantu mengenali tiga jenis perahu tradisional Sulawesi Tenggara melalui citra. Sistem menggunakan OpenAI CLIP ViT-L/14 dengan strategi prompt E7, tanpa pelatihan ulang pada dataset aplikasi.</p>
            <div class="pv-chip-row">
              <span class="pv-chip">◈ CLIP ViT-L/14</span>
              <span class="pv-chip">✳ Prompt E7</span>
              <span class="pv-chip">⌁ 3 kategori perahu</span>
            </div>
          </div>
          <div class="pv-hero-art" aria-hidden="true">
            <div class="pv-orbit">
              <div class="pv-boat-mark">🛶</div>
              <div class="pv-orbit-label">MARITIME AI</div>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    stat_cols = st.columns(4)
    stats = [
        ("Model visual", "ViT-L/14", "OpenAI CLIP"),
        ("Strategi prompt", "E7", "Dua deskripsi per kelas"),
        ("Kategori", "03 kelas", "Katinting · Bagan · Koli-koli"),
        ("Inferensi", "ONNX Runtime", "Eksekusi model di server"),
    ]
    for col, stat in zip(stat_cols, stats):
        with col:
            render_card(stat[0], stat[1], stat[2], "pv-stat")

    st.markdown('<div class="pv-section-title">Yang dapat dilakukan</div>', unsafe_allow_html=True)
    st.markdown('<div class="pv-section-subtitle">Kenali fitur utama PerahuVision</div>', unsafe_allow_html=True)
    f1, f2, f3 = st.columns(3)
    feature_items = [
        ("📷", "Klasifikasi foto", "Unggah citra perahu dan dapatkan kandidat kelas berdasarkan skor cosine similarity tertinggi."),
        ("🧭", "Mengenal tiga kelas", "Pelajari karakter visual Katinting, Bagan Perahu, dan Koli-koli sebagai acuan."),
        ("🔬", "Metode transparan", "Lihat ringkasan model, prompt E7, preprocessing, dan mekanisme pengambilan keputusan."),
    ]
    for col, (icon, title, copy) in zip((f1, f2, f3), feature_items):
        with col:
            st.markdown(
                f"""
                <div class="pv-card pv-feature">
                  <div class="pv-feature-icon">{icon}</div>
                  <div class="pv-card-title">{title}</div>
                  <div class="pv-card-copy">{copy}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown(
        """
        <div class="pv-cta">
          <div class="pv-card-title">Mulai eksplorasi visual perahu</div>
          <div class="pv-card-copy">Gunakan foto yang menampilkan bentuk perahu dengan jelas, tidak terlalu jauh, dan tidak tertutup objek lain.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.button(
        "✦ Buka klasifikasi →",
        type="primary",
        use_container_width=True,
        key="go_classify",
        on_click=go_to_classification,
    )

# -----------------------------------------------------------------------------
# Klasifikasi gambar
# -----------------------------------------------------------------------------
elif page == "Klasifikasi":
    st.markdown('<div class="pv-section-title">Klasifikasi gambar</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="pv-section-subtitle">Unggah satu foto perahu. Sistem membandingkan representasi visual gambar dengan representasi teks dari tiga kelas menggunakan cosine similarity.</div>',
        unsafe_allow_html=True,
    )

    s1, s2 = st.columns(2)
    with s1:
        render_card("Model aktif", "ViT-L/14", "OpenAI CLIP")
    with s2:
        render_card("Strategi prompt", "E7", "Visual description")
    s3, s4 = st.columns(2)
    with s3:
        render_card("Jumlah kelas", "3 kelas", "Klasifikasi zero-shot")
    with s4:
        render_card("Perangkat", "CPU · ONNX Runtime", "Inferensi dilakukan pada server aplikasi")

    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
    upload_col, config_col = st.columns([1.05, 0.95], gap="large")

    image = None
    image_bytes = None
    image_name = None
    with upload_col:
        st.markdown('<div class="pv-card-title">01 / Unggah foto perahu</div>', unsafe_allow_html=True)
        selected_upload = st.file_uploader(
            "Pilih satu gambar",
            type=["jpg", "jpeg", "png", "webp"],
            label_visibility="collapsed",
            key="pv_image_upload_widget",
            on_change=save_uploaded_image,
            help="Foto dan hasil analisis akan tetap tersimpan ketika kamu berpindah halaman selama sesi aplikasi masih aktif.",
        )

        # Jika file baru dipilih, simpan salinannya pada key aplikasi (bukan key widget).
        # Key aplikasi tidak ikut dihapus Streamlit ketika widget uploader tidak dirender
        # pada halaman lain.
        if selected_upload is not None:
            raw = selected_upload.getvalue()
            signature = hashlib.sha256(raw).hexdigest()
            if signature != st.session_state.get("pv_active_image"):
                st.session_state["pv_uploaded_image_bytes"] = raw
                st.session_state["pv_uploaded_image_name"] = selected_upload.name
                st.session_state["pv_active_image"] = signature
                st.session_state.pop("pv_last_result", None)

        image_bytes = st.session_state.get("pv_uploaded_image_bytes")
        image_name = st.session_state.get("pv_uploaded_image_name")
        if image_bytes:
            try:
                image = Image.open(BytesIO(image_bytes)).convert("RGB")
                st.image(image, use_container_width=True)
                st.caption(
                    f"Foto tersimpan: {html.escape(image_name or 'gambar')} · "
                    f"{len(image_bytes) / (1024 * 1024):.2f} MB · "
                    f"{image.width} × {image.height} px"
                )
                if selected_upload is None:
                    st.caption("Foto dipulihkan dari sesi sebelumnya. Pilih file baru di atas untuk menggantinya.")
            except Exception:
                st.error("File tersimpan tidak dapat dibaca sebagai gambar. Hapus lalu unggah ulang.")
                image = None
        else:
            st.markdown(
                '<div class="pv-note">Unggah foto yang menampilkan objek perahu dengan jelas. Foto dan hasil analisis akan tetap tersedia saat kamu berpindah tab dalam sesi yang sama.</div>',
                unsafe_allow_html=True,
            )

        analyze = st.button(
            "✦ Analisis gambar",
            type="primary",
            use_container_width=True,
            disabled=image is None,
            key="pv_analyze",
        )

    with config_col:
        st.markdown(
            """
            <div class="pv-card">
              <div class="pv-card-title">02 / Konfigurasi model</div>
              <div class="pv-eyebrow" style="margin-top:18px">Vision-language model</div>
              <div class="pv-card-title">ViT-L/14</div>
              <div class="pv-card-copy">OpenAI Contrastive Language–Image Pre-training. Model visual digunakan dalam skema zero-shot.</div>
              <div style="height:1px;background:var(--pv-line);margin:17px 0"></div>
              <div class="pv-eyebrow">Prompt strategy</div>
              <div class="pv-card-title" style="color:var(--pv-accent)">E7 · Visual description</div>
              <div class="pv-card-copy">Dua deskripsi teks untuk setiap kelas di-encode, dirata-ratakan, lalu dinormalisasi kembali.</div>
              <div style="height:1px;background:var(--pv-line);margin:17px 0"></div>
              <div class="pv-eyebrow">Decision method</div>
              <div class="pv-card-title">Cosine similarity → Argmax</div>
              <div class="pv-card-copy">Kelas dengan skor kemiripan tertinggi menjadi kandidat prediksi. Skor bukan probabilitas.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if analyze and image is not None:
        try:
            with st.spinner("Mengunduh dan memuat model jika ini penggunaan pertama, lalu menganalisis gambar..."):
                start_load = time.perf_counter()
                session, text_embeddings = load_model()
                load_seconds = time.perf_counter() - start_load
                start_inference = time.perf_counter()
                output = session.run(None, {"image": preprocess(image)})[0][0]
                inference_seconds = time.perf_counter() - start_inference

            embedding = np.asarray(output, dtype=np.float32).reshape(-1)
            norm = float(np.linalg.norm(embedding))
            if not np.isfinite(norm) or norm == 0:
                raise ValueError("Embedding gambar tidak valid sehingga skor tidak dapat dihitung.")

            scores = text_embeddings @ (embedding / norm)
            if scores.shape[0] != len(CLASSES) or not np.all(np.isfinite(scores)):
                raise ValueError("Skor keluaran model tidak sesuai dengan jumlah kelas.")

            result = get_prediction_state(scores)
            st.session_state["pv_last_result"] = {
                "scores": scores.astype(float).tolist(),
                "result": result,
                "inference_seconds": inference_seconds,
                "load_seconds": load_seconds,
                "resolution": image.size,
                "image_signature": st.session_state.get("pv_active_image"),
            }
        except Exception as exc:
            st.error(
                "Analisis belum berhasil. Periksa log aplikasi Streamlit. "
                f"Detail: {exc}"
            )

    saved = st.session_state.get("pv_last_result")
    if saved and image_bytes is not None and saved.get("image_signature") == st.session_state.get("pv_active_image"):
        scores = np.asarray(saved["scores"], dtype=np.float32)
        result = get_prediction_state(scores)
        state = result["state"]
        candidate = result["top_class"]
        top_score = result["top_score"]
        margin = result["margin"]
        inference_seconds = saved["inference_seconds"]
        width, height = saved["resolution"]

        st.markdown('<div class="pv-section-title">Hasil analisis</div>', unsafe_allow_html=True)
        st.markdown('<div class="pv-section-subtitle">Hasil model untuk gambar yang diunggah</div>', unsafe_allow_html=True)

        if state == "outside":
            st.markdown(
                f"""
                <div class="pv-status pv-status-danger">
                  <div class="pv-status-title">Gambar mungkin di luar kategori</div>
                  <div class="pv-status-copy">Skor cosine tertinggi berada di bawah ambang {MIN_SCORE:.2f}. Sistem tidak menetapkan kelas. Unggah foto yang jelas menampilkan satu jenis perahu.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            value_class = "bad"
            result_label = "Tidak ada prediksi kelas"
            result_title = "Di luar kategori"
            explanation = f"Kandidat skor tertinggi (bukan prediksi): {candidate}. Sistem tidak menetapkan kelas karena skor tertinggi berada di bawah ambang {MIN_SCORE:.2f}."
        elif state == "ambiguous":
            st.markdown(
                f"""
                <div class="pv-status pv-status-warning">
                  <div class="pv-status-title">Prediksi belum meyakinkan</div>
                  <div class="pv-status-copy">Kandidat tertinggi adalah {html.escape(candidate)}, tetapi skor dua kelas teratas berdekatan. Periksa hasil secara manual atau gunakan foto yang lebih jelas.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            value_class = "warn"
            result_label = "Kandidat tertinggi · perlu ditinjau"
            result_title = candidate
            explanation = "Skor dua kelas teratas berdekatan; hasil belum cukup meyakinkan untuk dianggap sebagai prediksi final."
        else:
            st.markdown(
                f"""
                <div class="pv-status pv-status-success">
                  <div class="pv-status-title">Klasifikasi berhasil</div>
                  <div class="pv-status-copy">Kandidat teratas adalah {html.escape(candidate)} dengan selisih skor yang melewati ambang pemeriksaan.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            value_class = "good"
            result_label = "Prediksi kelas"
            result_title = candidate
            explanation = "Kelas ini memiliki skor cosine similarity tertinggi dan selisihnya terhadap kelas kedua melewati ambang pemeriksaan."

        result_col, score_col = st.columns([0.92, 1.08], gap="large")
        with result_col:
            st.markdown(
                f"""
                <div class="pv-result">
                  <div class="pv-result-label">{result_label}</div>
                  <div class="pv-result-value {value_class}">{html.escape(result_title)}</div>
                  <div class="pv-card-copy">{explanation}</div>
                  <div style="height:16px"></div>
                  <div class="pv-card-copy">Perangkat: CPU · ONNX Runtime<br>Waktu inferensi: {inference_seconds:.3f} detik<br>Resolusi: {width} × {height} px</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with score_col:
            st.markdown("### Perbandingan skor cosine similarity")
            st.caption(
                "Angka menunjukkan cosine similarity mentah, bukan probabilitas atau confidence. "
                "Panjang bilah dinormalisasi hanya untuk membandingkan tiga kelas pada gambar ini."
            )
            low = float(np.min(scores))
            high = float(np.max(scores))
            span = max(high - low, 1e-9)
            for idx in result["order"]:
                idx = int(idx)
                label = CLASSES[idx]
                score = float(scores[idx])
                relative = (score - low) / span
                if idx == result["top_index"]:
                    suffix = " · Kandidat tertinggi" if state == "outside" else (" · Teratas" if state == "ambiguous" else " · Terpilih")
                else:
                    suffix = ""
                value_col, score_col_inner = st.columns([4, 1])
                with value_col:
                    st.markdown(f"**{label}{suffix}**")
                with score_col_inner:
                    st.markdown(f"`{score:.5f}`")
                st.progress(float(np.clip(relative, 0.0, 1.0)))
            st.caption(
                f"Skor tertinggi: {top_score:.5f} · Selisih dengan skor kedua: {margin:.5f}"
            )

        st.markdown(
            f"""
            <div class="pv-note"><b>Catatan interpretasi:</b> cosine similarity mengukur kedekatan representasi gambar dan teks di ruang embedding CLIP. Ambang luar kategori ({MIN_SCORE:.2f}) dan ambang hasil ambigu ({MIN_MARGIN:.2f}) merupakan heuristik awal yang lebih konservatif, bukan batas yang sudah tervalidasi. Kalibrasi lebih lanjut membutuhkan kumpulan foto tiga kelas dan foto non-perahu yang terpisah. Hasil perlu ditinjau secara manual, terutama pada gambar buram, objek jauh, atau banyak objek dalam satu foto.</div>
            """,
            unsafe_allow_html=True,
        )
    elif image_bytes is None:
        st.markdown(
            '<div class="pv-note">Hasil klasifikasi akan ditampilkan di sini setelah kamu mengunggah gambar dan menekan tombol <b>Analisis gambar</b>.</div>',
            unsafe_allow_html=True,
        )

# -----------------------------------------------------------------------------
# Jenis perahu
# -----------------------------------------------------------------------------
elif page == "Jenis perahu":
    st.markdown('<div class="pv-section-title">Mengenal tiga jenis perahu</div>', unsafe_allow_html=True)
    st.markdown('<div class="pv-section-subtitle">Ringkasan karakter visual yang digunakan sebagai acuan kelas pada PerahuVision.</div>', unsafe_allow_html=True)
    for icon, name, description in [
        ("🛶", "Katinting", INFO["Katinting"]),
        ("🎣", "Bagan Perahu", INFO["Bagan Perahu"]),
        ("🚣", "Koli-koli", INFO["Koli-koli"]),
    ]:
        st.markdown(
            f"""
            <div class="pv-card" style="margin-bottom:13px;display:flex;gap:17px;align-items:flex-start">
              <div class="pv-feature-icon">{icon}</div>
              <div><div class="pv-card-title">{name}</div><div class="pv-card-copy">{description}</div></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

# -----------------------------------------------------------------------------
# Metodologi
# -----------------------------------------------------------------------------
elif page == "Metodologi":
    st.markdown('<div class="pv-section-title">Metodologi klasifikasi</div>', unsafe_allow_html=True)
    st.markdown('<div class="pv-section-subtitle">Alur inferensi zero-shot PerahuVision dari citra masukan hingga keputusan kelas.</div>', unsafe_allow_html=True)
    steps = [
        ("01", "Input gambar", "Pengguna mengunggah satu gambar perahu dalam format JPG, JPEG, PNG, atau WEBP."),
        ("02", "Preprocessing", "Gambar diubah ke RGB, di-resize, di-center-crop ke 224 × 224 piksel, lalu dinormalisasi menggunakan statistik preprocessing CLIP."),
        ("03", "Image encoder CLIP", "CLIP ViT-L/14 image encoder dalam format ONNX menghasilkan representasi visual atau embedding gambar."),
        ("04", "Embedding teks E7", "Dua deskripsi teks untuk setiap kelas telah di-encode dan dirata-ratakan sebelumnya. Embedding yang tersimpan digunakan saat inferensi."),
        ("05", "Cosine similarity", "Embedding gambar dibandingkan dengan tiga embedding teks untuk memperoleh skor kemiripan masing-masing kelas."),
        ("06", "Keputusan", f"Kandidat ditentukan dengan argmax. Skor tertinggi di bawah {MIN_SCORE:.2f} ditandai di luar kategori, sedangkan selisih dua skor teratas di bawah {MIN_MARGIN:.2f} ditandai belum meyakinkan."),
    ]
    for number, title, description in steps:
        st.markdown(
            f"""
            <div class="pv-card" style="display:flex;gap:18px;align-items:flex-start;margin-bottom:12px">
              <div class="pv-feature-icon" style="color:var(--pv-accent);font-weight:900;font-size:1rem">{number}</div>
              <div><div class="pv-card-title">{title}</div><div class="pv-card-copy">{description}</div></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.markdown(
        '<div class="pv-note">Skor cosine similarity bukan probabilitas atau confidence. Ambang keputusan yang digunakan pada aplikasi merupakan heuristik awal dan perlu dikalibrasi menggunakan data validasi, termasuk contoh gambar non-perahu.</div>',
        unsafe_allow_html=True,
    )

# -----------------------------------------------------------------------------
# Tentang
# -----------------------------------------------------------------------------
elif page == "Tentang":
    st.markdown('<div class="pv-section-title">Tentang PerahuVision</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="pv-hero">
          <div class="pv-kicker">Computer vision · Sulawesi Tenggara</div>
          <h1>PerahuVision</h1>
          <p>Demonstrasi klasifikasi zero-shot untuk tiga jenis perahu tradisional: Katinting, Bagan Perahu, dan Koli-koli. Aplikasi menggunakan OpenAI CLIP ViT-L/14 dan strategi prompt E7.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="pv-note">Aplikasi ini merupakan demonstrasi penelitian. Keluaran model dapat dipengaruhi kualitas gambar, sudut pengambilan, pencahayaan, ukuran objek, dan kemiripan visual antarkelas. Hasil klasifikasi bukan pengganti pemeriksaan ahli.</div>',
        unsafe_allow_html=True,
    )

render_footer()
