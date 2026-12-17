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
# Konfigurasi aplikasi — PerahuVision UI v5 (field photography and minimal navigation)
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="PerahuVision | Klasifikasi Perahu Tradisional",
    page_icon="🛶",
    layout="wide",
    initial_sidebar_state="collapsed",
)

RELEASE_URL = "https://github.com/eanando/perahuvision/releases/download/v1.0/"
MODEL_FILE = "vision_fp32.onnx"  # Gunakan vision_int8.onnx jika RAM server tidak mencukupi.
TEXT_FILE = "text_e7.npy"
CLASSES = ["Katinting", "Bagan Perahu", "Koli-koli"]
# Ambang awal dibuat lebih konservatif setelah contoh poster mendapat skor 0.17615.
# Nilai ini tetap perlu divalidasi dengan kumpulan foto kelas dan non-kelas yang terpisah.
MIN_SCORE = 0.20
MIN_MARGIN = 0.01

BOAT_PHOTOS = {
    "Katinting": {
        "image": "https://muslimahwahdah.or.id/storage/1012/653e58ebd32e2_WhatsApp-Image-2023-10-29-at-19.50.01.jpeg",
        "source": "https://muslimahwahdah.or.id/sebrangi-lautan-dengan-katinting-ibu-ibu-majelis-taklim-desa-khogholifano-antusias-hadiri-gema-majelis-taklim-di-raha",
        "credit": "Muslimah Wahdah · dokumentasi kegiatan di Raha",
        "alt": "Perahu katinting bermotor di perairan Raha, Sulawesi Tenggara",
        "tag": "PERAHU BERMOTOR",
    },
    "Bagan Perahu": {
        "image": "https://assets-a1.kompasiana.com/items/album/2023/06/27/whatsapp-image-2023-06-25-at-14-58-32-6499cedfe1a1673787431142.jpg?t=o&v=1200",
        "source": "https://www.kompasiana.com/etika18528/6499da314addee4efe70da22/teknologi-penangkapan-bagan-perahu-untuk-desa-tonyaman-sulawesi-barat",
        "credit": "Kompasiana · dokumentasi bagan perahu di Desa Tonyaman, Sulawesi Barat",
        "alt": "Bagan perahu dengan rangka jaring angkat dan lampu penangkapan ikan",
        "tag": "BAGAN APUNG",
    },
    "Koli-koli": {
        "image": "https://sultrakini.com/2018/08/IMG20180824093822.jpg",
        "source": "https://sultrakini.com/warga-pasarwajo-meriahkan-lomba-pesona-koli-koli-tradisional/",
        "credit": "SultraKini · lomba koli-koli tradisional di Pasarwajo, Buton",
        "alt": "Perahu koli-koli tradisional dalam kegiatan lomba di perairan Buton",
        "tag": "KANO TRADISIONAL",
    },
}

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
# Visual system — PerahuVision / Maritime Computer Vision Research Interface
# -----------------------------------------------------------------------------
if "pv_theme" not in st.session_state:
    st.session_state["pv_theme"] = "light"
if "pv_navigation" not in st.session_state:
    st.session_state["pv_navigation"] = "Beranda"


def set_theme(value: str) -> None:
    if value in {"light", "dark"}:
        st.session_state["pv_theme"] = value


def set_page(value: str) -> None:
    if value in {"Beranda", "Klasifikasi", "Jenis perahu", "Metodologi", "Tentang"}:
        st.session_state["pv_navigation"] = value


def go_to_classification() -> None:
    set_page("Klasifikasi")


def save_uploaded_image() -> None:
    """Simpan unggahan di state aplikasi agar tetap ada saat halaman berganti."""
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


theme = st.session_state.get("pv_theme", "light")
if theme == "dark":
    palette = {
        "bg": "#0d171d", "bg2": "#111f26", "surface": "#172831", "surface2": "#1b3039",
        "ink": "#e8efed", "muted": "#9aabae", "line": "#2d4249", "accent": "#55b7a5",
        "accent_hover": "#6cc8b6", "accent_ink": "#09231f", "hero": "#14272f",
        "success": "#17372f", "warning": "#3b3222", "danger": "#3d292e",
        "shadow": "rgba(0,0,0,.20)", "scheme": "dark", "grid": "rgba(135,170,170,.055)",
    }
else:
    palette = {
        "bg": "#f4f6f2", "bg2": "#edf1ed", "surface": "#ffffff", "surface2": "#f8faf7",
        "ink": "#1c3038", "muted": "#687a7e", "line": "#d8e1dc", "accent": "#16796e",
        "accent_hover": "#0f6259", "accent_ink": "#ffffff", "hero": "#e8efeb",
        "success": "#e9f4ee", "warning": "#faf1df", "danger": "#f8e9e9",
        "shadow": "rgba(20,42,45,.045)", "scheme": "light", "grid": "rgba(66,105,101,.055)",
    }

css = r"""
<style>
:root, html, body, #root, .stApp, [data-testid="stApp"],
[data-testid="stAppViewContainer"], [data-testid="stMain"],
[data-testid="stMainBlockContainer"] {
  --pv-bg: @BG@; --pv-bg2: @BG2@; --pv-surface: @SURFACE@; --pv-surface2: @SURFACE2@;
  --pv-ink: @INK@; --pv-muted: @MUTED@; --pv-line: @LINE@; --pv-accent: @ACCENT@;
  --pv-accent-hover: @ACCENT_HOVER@; --pv-accent-ink: @ACCENT_INK@; --pv-hero: @HERO@;
  --pv-success: @SUCCESS@; --pv-warning: @WARNING@; --pv-danger: @DANGER@;
  --pv-shadow: @SHADOW@; --pv-grid: @GRID@;
  --background-color: @BG@ !important; --secondary-background-color: @SURFACE@ !important;
  --text-color: @INK@ !important; --primary-color: @ACCENT@ !important;
  --border-color: @LINE@ !important; color-scheme: @SCHEME@ !important;
}
html, body, #root, .stApp, [data-testid="stApp"], [data-testid="stAppViewContainer"],
[data-testid="stMain"], [data-testid="stMainBlockContainer"] {
  background-color:var(--pv-bg) !important; color:var(--pv-ink) !important;
  color-scheme:@SCHEME@ !important;
}
[data-testid="stAppViewContainer"] > .main, [data-testid="stMain"],
[data-testid="stMainBlockContainer"] { background:var(--pv-bg) !important; color:var(--pv-ink) !important; }
[data-testid="stMainBlockContainer"] { max-width:100% !important; }
[data-testid="stHeader"], [data-testid="stToolbar"] { background:transparent !important; }
[data-testid="stDecoration"] { display:none !important; }
.block-container {
  width:100% !important; max-width:100% !important; margin:0 auto !important;
  padding:1.15rem clamp(1rem,3.4vw,3.8rem) 3.2rem !important;
}
.stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp [data-testid="stMarkdownContainer"], .stApp [data-testid="stWidgetLabel"],
.stApp [data-testid="stText"] { color:var(--pv-ink) !important; }
.stApp [data-testid="stCaptionContainer"], .stApp [data-testid="stCaptionContainer"] p {
  color:var(--pv-muted) !important;
}

/* Header: product identity and compact utility controls. */
.pv-topbar { display:flex; align-items:center; gap:13px; min-height:58px; }
.pv-mark {
  display:flex; width:46px; height:46px; align-items:center; justify-content:center;
  background:var(--pv-ink); color:var(--pv-bg) !important; border-radius:8px;
  font:800 15px/1 ui-monospace,SFMono-Regular,Consolas,monospace; letter-spacing:-.08em;
  border-bottom:3px solid var(--pv-accent);
}
.pv-brand-name { color:var(--pv-ink); font-size:1.2rem; line-height:1.05; letter-spacing:-.045em; font-weight:850; }
.pv-brand-sub { color:var(--pv-muted); margin-top:5px; font:700 .58rem/1.4 ui-monospace,SFMono-Regular,Consolas,monospace; letter-spacing:.16em; text-transform:uppercase; }
.pv-build { color:var(--pv-muted); font:700 .62rem/1.4 ui-monospace,SFMono-Regular,Consolas,monospace; letter-spacing:.08em; text-align:right; padding-top:5px; }

/* Buttons and navigation: no default radio circles or decorative emoji. */
.stButton > button {
  min-height:40px !important; border-radius:7px !important; border:1px solid var(--pv-line) !important;
  background:var(--pv-surface) !important; color:var(--pv-ink) !important;
  font-size:.82rem !important; font-weight:750 !important; box-shadow:none !important;
  transition:background .14s ease,border-color .14s ease,color .14s ease;
}
.stButton > button:hover { border-color:var(--pv-accent) !important; color:var(--pv-accent) !important; }
.stButton > button[kind="primary"] { background:var(--pv-accent) !important; border-color:var(--pv-accent) !important; color:#fff !important; }
.stButton > button[kind="primary"] p, .stButton > button[kind="primary"] span { color:#fff !important; }
.st-key-pv_theme_light_button button, .st-key-pv_theme_dark_button button {
  width:42px !important; min-width:42px !important; height:40px !important; min-height:40px !important;
  padding:0 !important; border-radius:8px !important; font-size:1.12rem !important; line-height:1 !important;
}
/* Navigasi berada di alur dokumen biasa: ikut bergulir dan tidak sticky/fixed. */
.pv-nav-caption { position:static !important; }
.pv-hero-gallery { display:flex; flex-direction:column; gap:10px; min-width:0; }
.pv-hero-photo-main { position:relative; height:245px; overflow:hidden; border:1px solid var(--pv-line); border-radius:8px; background:var(--pv-surface2); }
.pv-hero-photo-main img, .pv-photo-card img { display:block; width:100%; height:100%; object-fit:cover; }
.pv-hero-photo-main img { object-position:center 55%; }
.pv-photo-overlay { position:absolute; inset:auto 0 0; padding:34px 15px 13px; color:#fff; background:linear-gradient(transparent,rgba(5,20,26,.82)); }
.pv-photo-overlay strong { display:block; font-size:1rem; letter-spacing:-.02em; }
.pv-photo-overlay span { display:block; margin-top:3px; color:rgba(255,255,255,.82); font:700 .58rem/1.4 ui-monospace,monospace; letter-spacing:.12em; }
.pv-hero-photo-pair { display:grid; grid-template-columns:1fr 1fr; gap:10px; }
.pv-mini-photo { position:relative; height:105px; border:1px solid var(--pv-line); border-radius:7px; overflow:hidden; background:var(--pv-surface2); }
.pv-mini-photo img { width:100%; height:100%; display:block; object-fit:cover; }
.pv-mini-photo span { position:absolute; left:0; right:0; bottom:0; padding:18px 9px 7px; color:#fff; font-size:.7rem; font-weight:800; background:linear-gradient(transparent,rgba(5,20,26,.8)); }
.pv-photo-credit { color:var(--pv-muted); font:600 .55rem/1.5 ui-monospace,monospace; letter-spacing:.025em; }
.pv-photo-credit a, .pv-photo-source a { color:var(--pv-accent) !important; text-decoration:none; }
.pv-photo-section { margin:1.8rem 0 .7rem; }
.pv-photo-card { height:100%; overflow:hidden; background:var(--pv-surface); border:1px solid var(--pv-line); border-radius:9px; }
.pv-photo-card .pv-photo-frame { height:205px; overflow:hidden; background:var(--pv-surface2); }
.pv-photo-card .pv-photo-content { padding:15px 16px 16px; }
.pv-photo-card .pv-photo-meta { margin-bottom:7px; color:var(--pv-accent); font:800 .57rem/1.5 ui-monospace,monospace; letter-spacing:.12em; text-transform:uppercase; }
.pv-photo-card .pv-photo-title { margin-bottom:6px; color:var(--pv-ink); font-size:1.02rem; font-weight:850; letter-spacing:-.025em; }
.pv-photo-card .pv-photo-copy { min-height:58px; color:var(--pv-muted); font-size:.78rem; line-height:1.6; }
.pv-photo-card .pv-photo-source { margin-top:12px; padding-top:10px; border-top:1px solid var(--pv-line); color:var(--pv-muted); font-size:.62rem; line-height:1.5; }
.pv-class-photo { display:grid; grid-template-columns: minmax(200px,.8fr) minmax(0,1.2fr); gap:18px; align-items:stretch; }
.pv-class-photo img { width:100%; height:100%; min-height:205px; display:block; object-fit:cover; border-radius:6px; }
@media (max-width: 780px) {
  .pv-hero-photo-main { height:210px; }
  .pv-photo-card .pv-photo-frame { height:175px; }
  .pv-class-photo { grid-template-columns:1fr; }
}
.pv-nav-caption { margin:1.0rem 0 .45rem; color:var(--pv-muted); font:700 .59rem/1.4 ui-monospace,SFMono-Regular,Consolas,monospace; letter-spacing:.14em; text-transform:uppercase; }

/* Page and layout primitives. */
.pv-page-heading { margin:1.35rem 0 1.05rem; }
.pv-eyebrow { color:var(--pv-accent); font:800 .62rem/1.5 ui-monospace,SFMono-Regular,Consolas,monospace; letter-spacing:.16em; text-transform:uppercase; margin-bottom:7px; }
.pv-section-title { color:var(--pv-ink); font-size:1.55rem; font-weight:850; letter-spacing:-.045em; line-height:1.16; margin:.2rem 0 .38rem; }
.pv-section-subtitle { color:var(--pv-muted); font-size:.89rem; line-height:1.7; margin:0 0 .95rem; max-width:900px; }
.pv-section-gap { height:14px; }
.pv-section-heading { margin-top:1.6rem; }
.pv-card { height:100%; padding:19px 20px; background:var(--pv-surface); border:1px solid var(--pv-line); border-radius:10px; box-shadow:0 3px 10px var(--pv-shadow); }
.pv-eyebrow-label { color:var(--pv-muted); font:750 .59rem/1.5 ui-monospace,SFMono-Regular,Consolas,monospace; letter-spacing:.14em; text-transform:uppercase; margin-bottom:8px; }
.pv-card-title { color:var(--pv-ink); font-size:1.07rem; font-weight:800; letter-spacing:-.025em; line-height:1.35; margin-bottom:6px; }
.pv-card-copy { color:var(--pv-muted); font-size:.82rem; line-height:1.68; }
.pv-metric { min-height:100px; padding:15px 16px; border-radius:8px; }
.pv-metric .pv-card-title { font-size:1.2rem; font-weight:850; }
.pv-feature { min-height:160px; border-radius:8px; }
.pv-feature-index { color:var(--pv-accent); font:800 .67rem/1.4 ui-monospace,SFMono-Regular,Consolas,monospace; margin-bottom:17px; }
.pv-note { margin-top:14px; padding:13px 16px; color:var(--pv-muted); background:var(--pv-bg2); border:1px solid var(--pv-line); border-left:3px solid var(--pv-accent); border-radius:2px 8px 8px 2px; font-size:.79rem; line-height:1.7; }
.pv-note b { color:var(--pv-ink); }
.pv-panel-heading { display:flex; align-items:center; gap:10px; margin:.15rem 0 .65rem; color:var(--pv-muted); font:750 .62rem/1.4 ui-monospace,SFMono-Regular,Consolas,monospace; letter-spacing:.14em; text-transform:uppercase; }
.pv-index { display:inline-flex; align-items:center; justify-content:center; width:25px; height:25px; border:1px solid var(--pv-line); border-radius:5px; color:var(--pv-accent); font-size:.67rem; }

/* Hero: restrained editorial layout with a technical specimen panel. */
.pv-hero {
  display:grid; grid-template-columns:minmax(0,1.55fr) minmax(270px,.75fr); gap:34px; align-items:stretch;
  padding:clamp(24px,3vw,42px); margin:1.55rem 0 1rem; border:1px solid var(--pv-line);
  border-radius:11px; background:var(--pv-hero); position:relative; overflow:hidden;
}
.pv-hero:before { content:""; position:absolute; top:0; left:0; width:4px; height:100%; background:var(--pv-accent); }
.pv-hero h1 { color:var(--pv-ink); font-size:clamp(2rem,4.3vw,3.7rem); line-height:1.02; letter-spacing:-.065em; font-weight:900; margin:0 0 18px; max-width:780px; }
.pv-hero p { color:var(--pv-muted); font-size:.96rem; line-height:1.8; margin:0; max-width:780px; }
.pv-hero-tags { display:flex; flex-wrap:wrap; gap:7px; margin-top:22px; }
.pv-tag { border:1px solid var(--pv-line); background:var(--pv-surface); color:var(--pv-muted); border-radius:5px; padding:6px 9px; font:700 .62rem/1.3 ui-monospace,SFMono-Regular,Consolas,monospace; letter-spacing:.035em; }
.pv-spec-panel { background:var(--pv-surface); border:1px solid var(--pv-line); border-radius:8px; padding:18px 19px; align-self:stretch; }
.pv-spec-head { display:flex; justify-content:space-between; gap:10px; padding-bottom:13px; margin-bottom:4px; border-bottom:1px solid var(--pv-line); color:var(--pv-muted); font:800 .59rem/1.4 ui-monospace,SFMono-Regular,Consolas,monospace; letter-spacing:.12em; }
.pv-spec-row { display:flex; justify-content:space-between; gap:14px; padding:11px 0; border-bottom:1px solid var(--pv-line); }
.pv-spec-row:last-child { border-bottom:0; padding-bottom:0; }
.pv-spec-row span { color:var(--pv-muted); font:700 .59rem/1.6 ui-monospace,SFMono-Regular,Consolas,monospace; letter-spacing:.08em; }
.pv-spec-row strong { color:var(--pv-ink); text-align:right; font-size:.79rem; font-weight:800; }

/* Inference result and score comparison. */
.pv-status { border:1px solid var(--pv-line); border-radius:8px; padding:14px 17px; margin:14px 0; }
.pv-status-title { color:var(--pv-ink); font-weight:850; font-size:.9rem; margin-bottom:4px; }
.pv-status-copy { color:var(--pv-muted); font-size:.8rem; line-height:1.65; }
.pv-status-danger { background:var(--pv-danger); border-color:#bd7a80; }
.pv-status-warning { background:var(--pv-warning); border-color:#b9975d; }
.pv-status-success { background:var(--pv-success); border-color:#6a9c87; }
.pv-result { min-height:220px; padding:21px; background:var(--pv-surface); border:1px solid var(--pv-line); border-top:3px solid var(--pv-accent); border-radius:8px; }
.pv-result-label { color:var(--pv-muted); font:750 .61rem/1.5 ui-monospace,SFMono-Regular,Consolas,monospace; letter-spacing:.13em; text-transform:uppercase; margin-bottom:10px; }
.pv-result-value { color:var(--pv-ink); font-size:1.8rem; line-height:1.15; font-weight:900; letter-spacing:-.045em; margin-bottom:10px; }
.pv-result-value.good { color:var(--pv-accent); }
.pv-result-value.warn { color:#b37d2b; }
.pv-result-value.bad { color:#c05e69; }
.pv-score-row { margin:13px 0 16px; }
.pv-score-head { display:flex; justify-content:space-between; gap:12px; color:var(--pv-ink); font-size:.8rem; font-weight:750; margin-bottom:6px; }
.pv-score-number { color:var(--pv-muted); font:700 .75rem/1.4 ui-monospace,SFMono-Regular,Consolas,monospace; }
.pv-track { height:7px; background:var(--pv-line); border-radius:2px; overflow:hidden; }
.pv-fill { height:100%; background:var(--pv-accent); border-radius:2px; }
.pv-footer { border-top:1px solid var(--pv-line); margin-top:32px; padding-top:14px; color:var(--pv-muted); font:650 .59rem/1.8 ui-monospace,SFMono-Regular,Consolas,monospace; letter-spacing:.08em; text-align:left; }

/* Streamlit components inherit the active palette. */
[data-testid="stFileUploader"] { background:var(--pv-surface2) !important; border:1px dashed var(--pv-line) !important; border-radius:8px !important; padding:10px !important; }
[data-testid="stFileUploaderDropzone"], [data-testid="stFileUploaderDropzone"] > div,
[data-testid="stFileUploader"] section { background:var(--pv-surface2) !important; color:var(--pv-ink) !important; border-color:var(--pv-line) !important; }
[data-testid="stFileUploader"] button { background:var(--pv-surface) !important; color:var(--pv-ink) !important; border:1px solid var(--pv-line) !important; }
[data-testid="stFileUploader"] small, [data-testid="stFileUploaderDropzoneInstructions"] { color:var(--pv-muted) !important; }
[data-testid="stImage"] img { border-radius:7px; border:1px solid var(--pv-line); }
[data-testid="stProgress"] > div { background:var(--pv-line) !important; }
[data-testid="stProgress"] [role="progressbar"] > div { background:var(--pv-accent) !important; }
[data-testid="stAlert"], [data-testid="stExpander"], [data-testid="stExpander"] details { background:var(--pv-surface) !important; color:var(--pv-ink) !important; border-color:var(--pv-line) !important; }
[data-testid="stAlert"] p, [data-testid="stAlert"] span { color:var(--pv-ink) !important; }
input, textarea, select, [data-baseweb="select"] > div, [data-baseweb="input"] > div,
[data-baseweb="textarea"] textarea, [data-testid="stTextInput"] input,
[data-testid="stNumberInput"] input { background:var(--pv-surface) !important; color:var(--pv-ink) !important; border-color:var(--pv-line) !important; }
[data-baseweb="popover"], [data-baseweb="menu"], [role="listbox"] { background:var(--pv-surface) !important; color:var(--pv-ink) !important; }
[data-baseweb="menu"] *, [role="option"] { color:var(--pv-ink) !important; }

@media (min-width:1500px) { .block-container { padding-left:3.3vw !important; padding-right:3.3vw !important; } }
@media (max-width:900px) {
  .pv-hero { grid-template-columns:1fr; gap:18px; }
  .pv-spec-panel { max-width:none; }
}
@media (max-width:640px) {
  .block-container { padding:.75rem .75rem 2rem !important; }
  .pv-brand-sub { font-size:.49rem; letter-spacing:.1em; }
  .pv-mark { width:40px; height:40px; }
  .pv-hero { padding:22px 18px; }
  .pv-hero h1 { font-size:2rem; }
  .pv-card { padding:15px; }
}
</style>
"""

repl = {
    "@BG@": palette["bg"], "@BG2@": palette["bg2"], "@SURFACE@": palette["surface"],
    "@SURFACE2@": palette["surface2"], "@INK@": palette["ink"], "@MUTED@": palette["muted"],
    "@LINE@": palette["line"], "@ACCENT@": palette["accent"],
    "@ACCENT_HOVER@": palette["accent_hover"], "@ACCENT_INK@": palette["accent_ink"],
    "@HERO@": palette["hero"], "@SUCCESS@": palette["success"],
    "@WARNING@": palette["warning"], "@DANGER@": palette["danger"],
    "@SHADOW@": palette["shadow"], "@SCHEME@": palette["scheme"], "@GRID@": palette["grid"],
}
for old_token, new_value in repl.items():
    css = css.replace(old_token, new_value)
st.markdown(css, unsafe_allow_html=True)

# Top bar and explicit theme buttons. The active palette is applied before rendering.
brand_col, spacer_col, theme_col = st.columns([5.3, 2.1, 2.6], vertical_alignment="center")
with brand_col:
    st.markdown(
        '<div class="pv-topbar"><div class="pv-mark">PV</div><div><div class="pv-brand-name">PerahuVision</div><div class="pv-brand-sub">TRADITIONAL MARITIME HERITAGE / COMPUTER VISION</div></div></div>',
        unsafe_allow_html=True,
    )
with spacer_col:
    st.markdown('<div class="pv-build">RESEARCH INTERFACE<br>BUILD 1.0 / SULTRA</div>', unsafe_allow_html=True)
with theme_col:
    theme_l, theme_d = st.columns(2, gap="small")
    with theme_l:
        st.button("☼", key="pv_theme_light_button", type="primary" if theme == "light" else "secondary", use_container_width=True, on_click=set_theme, args=("light",), help="Gunakan tema terang")
    with theme_d:
        st.button("☾", key="pv_theme_dark_button", type="primary" if theme == "dark" else "secondary", use_container_width=True, on_click=set_theme, args=("dark",), help="Gunakan tema gelap")

# Button navigation is intentional: it avoids radio-control artifacts and stale widget state.
page = st.session_state.get("pv_navigation", "Beranda")
st.markdown('<div class="pv-nav-caption">NAVIGATION / PERAHUVISION</div>', unsafe_allow_html=True)
nav_items = [
    ("Beranda", "Beranda", "pv_nav_home"),
    ("Klasifikasi", "Klasifikasi", "pv_nav_classification"),
    ("Jenis perahu", "Jenis perahu", "pv_nav_classes"),
    ("Metodologi", "Metodologi", "pv_nav_method"),
    ("Tentang", "Tentang", "pv_nav_about"),
]
nav_cols = st.columns([1.0, 1.25, 1.22, 1.18, .9], gap="small")
for col, (target, label, key) in zip(nav_cols, nav_items):
    with col:
        st.button(label, key=key, type="primary" if page == target else "secondary", use_container_width=True, on_click=set_page, args=(target,))
page = st.session_state.get("pv_navigation", "Beranda")


def render_card(eyebrow: str, title: str, copy: str = "", extra_class: str = "") -> None:
    st.markdown(
        f'<div class="pv-card {extra_class}"><div class="pv-eyebrow-label">{html.escape(eyebrow)}</div><div class="pv-card-title">{html.escape(title)}</div><div class="pv-card-copy">{html.escape(copy)}</div></div>',
        unsafe_allow_html=True,
    )


def render_footer() -> None:
    st.markdown(
        '<div class="pv-footer">PERAHUVISION / COMPUTER VISION RESEARCH / SOUTHEAST SULAWESI<br>CLIP ViT-L/14 · PROMPT E7 · ZERO-SHOT IMAGE CLASSIFICATION</div>',
        unsafe_allow_html=True,
    )


# -----------------------------------------------------------------------------
# Home
# -----------------------------------------------------------------------------
if page == "Beranda":
    katinting_url = html.escape(BOAT_PHOTOS["Katinting"]["image"], quote=True)
    bagan_url = html.escape(BOAT_PHOTOS["Bagan Perahu"]["image"], quote=True)
    koli_url = html.escape(BOAT_PHOTOS["Koli-koli"]["image"], quote=True)
    st.markdown(
        f"""
        <section class="pv-hero">
          <div>
            <div class="pv-eyebrow">FIELD STUDY / TRADITIONAL BOAT RECOGNITION</div>
            <h1>Pengenalan visual perahu tradisional Sulawesi Tenggara.</h1>
            <p>PerahuVision merupakan demonstrasi klasifikasi citra berbasis vision-language. Citra masukan dibandingkan dengan representasi teks dari tiga kategori perahu menggunakan CLIP ViT-L/14 dan strategi prompt E7.</p>
            <div class="pv-hero-tags"><span class="pv-tag">MODEL / CLIP ViT-L/14</span><span class="pv-tag">PROMPT / E7</span><span class="pv-tag">TASK / ZERO-SHOT</span></div>
          </div>
          <aside class="pv-hero-gallery">
            <div class="pv-hero-photo-main">
              <img src="{katinting_url}" alt="{html.escape(BOAT_PHOTOS['Katinting']['alt'], quote=True)}" loading="lazy">
              <div class="pv-photo-overlay"><strong>Katinting</strong><span>DOCUMENTED BOAT / RAHA, SOUTHEAST SULAWESI</span></div>
            </div>
            <div class="pv-hero-photo-pair">
              <div class="pv-mini-photo"><img src="{bagan_url}" alt="{html.escape(BOAT_PHOTOS['Bagan Perahu']['alt'], quote=True)}" loading="lazy"><span>Bagan Perahu</span></div>
              <div class="pv-mini-photo"><img src="{koli_url}" alt="{html.escape(BOAT_PHOTOS['Koli-koli']['alt'], quote=True)}" loading="lazy"><span>Koli-koli</span></div>
            </div>
            <div class="pv-photo-credit">FOTO REFERENSI · SUMBER ASLI DICANTUMKAN PADA KATALOG KATEGORI</div>
          </aside>
        </section>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="pv-eyebrow">MODEL OVERVIEW / CONFIGURATION</div>', unsafe_allow_html=True)
    stat_cols = st.columns(4, gap="small")
    stats = [
        ("Visual encoder", "ViT-L/14", "OpenAI CLIP"),
        ("Prompt strategy", "E7", "Dua deskripsi untuk setiap kelas"),
        ("Label space", "03 kelas", "Katinting · Bagan · Koli-koli"),
        ("Inference engine", "ONNX Runtime", "Eksekusi pada server aplikasi"),
    ]
    for col, item in zip(stat_cols, stats):
        with col:
            render_card(*item, extra_class="pv-metric")

    st.markdown(
        '<div class="pv-photo-section"><div class="pv-eyebrow">VISUAL FIELD REFERENCES / LABEL SPACE</div><div class="pv-section-title">Tiga kategori perahu</div><div class="pv-section-subtitle">Foto dokumentasi memperlihatkan karakter visual yang menjadi acuan tiga label pada sistem klasifikasi.</div></div>',
        unsafe_allow_html=True,
    )
    photo_cols = st.columns(3, gap="medium")
    photo_copy = {
        "Katinting": "Perahu kayu bermotor untuk mobilitas dan aktivitas nelayan di wilayah pesisir.",
        "Bagan Perahu": "Kapal bagan apung dengan rangka dan jaring angkat untuk penangkapan ikan.",
        "Koli-koli": "Perahu kayu kecil dan ramping yang dikenal dalam tradisi bahari masyarakat Buton.",
    }
    for photo_col, name in zip(photo_cols, CLASSES):
        photo = BOAT_PHOTOS[name]
        image_url = html.escape(photo["image"], quote=True)
        source_url = html.escape(photo["source"], quote=True)
        with photo_col:
            st.markdown(
                f'''<article class="pv-photo-card">
                    <div class="pv-photo-frame"><img src="{image_url}" alt="{html.escape(photo['alt'], quote=True)}" loading="lazy"></div>
                    <div class="pv-photo-content">
                      <div class="pv-photo-meta">{html.escape(photo['tag'])}</div>
                      <div class="pv-photo-title">{html.escape(name)}</div>
                      <div class="pv-photo-copy">{html.escape(photo_copy[name])}</div>
                      <div class="pv-photo-source">Foto: {html.escape(photo['credit'])}<br><a href="{source_url}" target="_blank" rel="noopener noreferrer">Buka sumber foto ↗</a></div>
                    </div>
                </article>''',
                unsafe_allow_html=True,
            )

    st.markdown('<div class="pv-note"><b>Catatan penggunaan.</b> Gunakan citra yang memperlihatkan bentuk perahu secara jelas. Skor cosine similarity menunjukkan kedekatan embedding gambar dan teks, bukan probabilitas atau akurasi.</div>', unsafe_allow_html=True)
    st.markdown('<div style="height:10px"></div>', unsafe_allow_html=True)
    st.button("Buka workspace klasifikasi  →", type="primary", use_container_width=False, key="go_classify", on_click=go_to_classification)

# -----------------------------------------------------------------------------
# Classification workspace — original inference logic retained
# -----------------------------------------------------------------------------
elif page == "Klasifikasi":
    st.markdown(
        '<div class="pv-page-heading"><div class="pv-eyebrow">WORKSPACE / IMAGE INFERENCE</div><div class="pv-section-title">Klasifikasi gambar</div><div class="pv-section-subtitle">Uji satu citra terhadap tiga deskripsi kelas menggunakan embedding CLIP dan cosine similarity.</div></div>',
        unsafe_allow_html=True,
    )

    metric_cols = st.columns(4, gap="small")
    metrics = [
        ("VISUAL ENCODER", "ViT-L/14", "OpenAI CLIP"),
        ("PROMPT SET", "E7", "2 deskripsi / kelas"),
        ("LABEL SPACE", "03 kelas", "Katinting · Bagan · Koli-koli"),
        ("RUNTIME", "ONNX", "CPU Execution Provider"),
    ]
    for col, metric in zip(metric_cols, metrics):
        with col:
            render_card(metric[0], metric[1], metric[2], "pv-metric")

    st.markdown("<div class='pv-section-gap'></div>", unsafe_allow_html=True)
    upload_col, config_col = st.columns([1.08, 0.92], gap="large")

    image = None
    image_bytes = None
    image_name = None
    with upload_col:
        st.markdown('<div class="pv-panel-heading"><span class="pv-index">01</span><span>INPUT IMAGE</span></div><div class="pv-card-title">Unggah foto perahu</div><div class="pv-card-copy">JPG, JPEG, PNG, atau WEBP · satu citra per analisis</div>', unsafe_allow_html=True)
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
            "Jalankan inferensi",
            type="primary",
            use_container_width=True,
            disabled=image is None,
            key="pv_analyze",
        )

    with config_col:
        st.markdown(
            """
            <div class="pv-card">
              <div class="pv-panel-heading"><span class="pv-index">02</span><span>MODEL CONFIGURATION</span></div><div class="pv-card-title">Konfigurasi model</div>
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

        st.markdown('<div class="pv-section-heading"><div class="pv-eyebrow">OUTPUT / MODEL RESPONSE</div><div class="pv-section-title">Hasil analisis</div></div>', unsafe_allow_html=True)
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
            st.markdown("#### Perbandingan cosine similarity")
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
    st.markdown('<div class="pv-page-heading"><div class="pv-eyebrow">REFERENCE / LABEL SPACE</div><div class="pv-section-title">Kategori perahu</div><div class="pv-section-subtitle">Tiga kategori visual yang digunakan sebagai label pada eksperimen PerahuVision. Foto ditampilkan sebagai referensi visual dan dilengkapi tautan sumber.</div></div>', unsafe_allow_html=True)
    descriptions = {
        "Katinting": "Perahu kayu yang menggunakan mesin penggerak, lazim dijumpai pada kegiatan transportasi dan perikanan skala kecil di kawasan pesisir.",
        "Bagan Perahu": "Unit penangkapan ikan dengan bagan apung, rangka penyangga, lampu, dan jaring angkat yang dioperasikan dari perahu.",
        "Koli-koli": "Perahu tradisional berukuran kecil dan ramping yang digunakan masyarakat pesisir Buton, termasuk dalam kegiatan lomba perahu tradisional.",
    }
    for name in CLASSES:
        photo = BOAT_PHOTOS[name]
        image_url = html.escape(photo["image"], quote=True)
        source_url = html.escape(photo["source"], quote=True)
        st.markdown(
            f'''<article class="pv-card pv-class-photo" style="margin-bottom:14px;padding:12px;">
                <img src="{image_url}" alt="{html.escape(photo['alt'], quote=True)}" loading="lazy">
                <div style="padding:8px 10px;align-self:center;">
                  <div class="pv-eyebrow-label">{html.escape(photo['tag'])}</div>
                  <div class="pv-card-title" style="font-size:1.25rem">{html.escape(name)}</div>
                  <div class="pv-card-copy">{html.escape(descriptions[name])}</div>
                  <div class="pv-photo-source">Foto: {html.escape(photo['credit'])}<br><a href="{source_url}" target="_blank" rel="noopener noreferrer">Lihat sumber dokumentasi ↗</a></div>
                </div>
            </article>''',
            unsafe_allow_html=True,
        )

# -----------------------------------------------------------------------------
# Metodologi
# -----------------------------------------------------------------------------
elif page == "Metodologi":
    st.markdown('<div class="pv-page-heading"><div class="pv-eyebrow">PIPELINE / MODEL INFERENCE</div><div class="pv-section-title">Metodologi klasifikasi</div><div class="pv-section-subtitle">Alur pemrosesan dari citra masukan sampai keputusan kelas pada skema zero-shot.</div></div>', unsafe_allow_html=True)
    steps = [
        ("01", "Input image", "Pengguna mengunggah satu citra dalam format JPG, JPEG, PNG, atau WEBP."),
        ("02", "Preprocessing", "Citra dikoreksi orientasinya, dikonversi ke RGB, di-resize, di-center-crop menjadi 224 × 224 piksel, lalu dinormalisasi menggunakan statistik CLIP."),
        ("03", "Visual encoder", "CLIP ViT-L/14 image encoder dalam format ONNX menghasilkan embedding visual citra."),
        ("04", "Text representation", "Dua prompt E7 untuk setiap kategori di-encode, dirata-ratakan, dinormalisasi, dan disimpan dalam text_e7.npy."),
        ("05", "Similarity scoring", "Embedding gambar dibandingkan dengan embedding teks setiap kategori menggunakan cosine similarity."),
        ("06", "Decision layer", f"Argmax menentukan kandidat tertinggi. Skor di bawah {MIN_SCORE:.2f} ditandai di luar kategori; margin di bawah {MIN_MARGIN:.2f} ditandai belum meyakinkan."),
    ]
    step_cols = st.columns(2, gap="small")
    for index, (number, title, description) in enumerate(steps):
        with step_cols[index % 2]:
            st.markdown(f'<div class="pv-card" style="min-height:145px;margin-bottom:10px"><div class="pv-eyebrow-label">PIPELINE / {number}</div><div class="pv-card-title">{title}</div><div class="pv-card-copy">{description}</div></div>', unsafe_allow_html=True)
    st.markdown('<div class="pv-note"><b>Interpretasi.</b> Cosine similarity bukan probabilitas. Ambang luar kategori dan ambang hasil ambigu merupakan heuristik awal yang perlu dikalibrasi dengan kumpulan citra validasi, termasuk contoh non-perahu yang terpisah.</div>', unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Tentang
# -----------------------------------------------------------------------------
elif page == "Tentang":
    st.markdown('<div class="pv-page-heading"><div class="pv-eyebrow">PROJECT / ABOUT</div><div class="pv-section-title">Tentang PerahuVision</div><div class="pv-section-subtitle">Demonstrasi penelitian computer vision untuk pengenalan tiga kategori perahu tradisional di Sulawesi Tenggara.</div></div>', unsafe_allow_html=True)
    left, right = st.columns([1.35, .65], gap="large")
    with left:
        st.markdown('<div class="pv-card"><div class="pv-eyebrow-label">PROJECT SUMMARY</div><div class="pv-card-title">Vision-language zero-shot classification</div><div class="pv-card-copy">PerahuVision menggunakan OpenAI CLIP ViT-L/14 sebagai visual encoder. Representasi citra dibandingkan dengan embedding teks E7 yang telah disiapkan untuk Katinting, Bagan Perahu, dan Koli-koli. Model visual dijalankan melalui ONNX Runtime, sedangkan embedding teks disimpan secara terpisah.</div></div>', unsafe_allow_html=True)
    with right:
        st.markdown('<div class="pv-card"><div class="pv-eyebrow-label">SYSTEM STACK</div><div class="pv-spec-row"><span>MODEL</span><strong>CLIP ViT-L/14</strong></div><div class="pv-spec-row"><span>PROMPT</span><strong>E7</strong></div><div class="pv-spec-row"><span>FORMAT</span><strong>ONNX / NPY</strong></div><div class="pv-spec-row"><span>RUNTIME</span><strong>Streamlit</strong></div></div>', unsafe_allow_html=True)
    st.markdown('<div class="pv-note"><b>Research note.</b> Keluaran sistem dipengaruhi kualitas citra, sudut pengambilan, pencahayaan, ukuran objek, dan kemiripan visual antarkategori. Semua hasil perlu ditinjau secara kritis, khususnya ketika skor berada dekat ambang keputusan.</div>', unsafe_allow_html=True)

render_footer()
