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
# Konfigurasi aplikasi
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
# Tampilan
# -----------------------------------------------------------------------------
# Inisialisasi state tema sebelum widget dibuat. Nilai toggle akan tersimpan
# di session_state dan CSS akan dibangun ulang pada setiap rerun.
if "pv_dark_mode" not in st.session_state:
    st.session_state["pv_dark_mode"] = False

# Header brand dan kontrol tema
brand_col, theme_col = st.columns([5.8, 1.4], vertical_alignment="center")
with brand_col:
    st.markdown(
        """
        <div class="pv-brand">
          <div class="pv-logo">🛶</div>
          <div>
            <div class="pv-brand-name">PerahuVision</div>
            <div class="pv-brand-caption">SULAWESI TENGGARA · COMPUTER VISION</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with theme_col:
    dark_mode = st.toggle("🌙 Mode gelap", key="pv_dark_mode", help="Aktifkan atau nonaktifkan tema gelap.")

# Warna dibuat menggunakan CSS variables agar satu desain mendukung dua tema.
if dark_mode:
    palette = {
        "bg": "#0c1b24",
        "bg2": "#102630",
        "card": "#142b35",
        "card2": "#193541",
        "ink": "#e9f3f4",
        "muted": "#a9bdc4",
        "line": "#2b4651",
        "accent": "#31c3a2",
        "accent_dark": "#168e78",
        "hero1": "#173f43",
        "hero2": "#183a50",
        "success_bg": "#123a32",
        "warning_bg": "#473a20",
        "danger_bg": "#48262e",
    }
else:
    palette = {
        "bg": "#f1f8f8",
        "bg2": "#eaf4f4",
        "card": "#ffffff",
        "card2": "#f8fcfc",
        "ink": "#173342",
        "muted": "#718590",
        "line": "#dce8e9",
        "accent": "#119b80",
        "accent_dark": "#087e6b",
        "hero1": "#e0f4ef",
        "hero2": "#e4eff8",
        "success_bg": "#e7f6f0",
        "warning_bg": "#fff5e3",
        "danger_bg": "#fff0f1",
    }

st.markdown(
    f"""
    <style>
      :root {{
        --pv-bg: {palette['bg']};
        --pv-bg2: {palette['bg2']};
        --pv-card: {palette['card']};
        --pv-card2: {palette['card2']};
        --pv-ink: {palette['ink']};
        --pv-muted: {palette['muted']};
        --pv-line: {palette['line']};
        --pv-accent: {palette['accent']};
        --pv-accent-dark: {palette['accent_dark']};
        --pv-hero1: {palette['hero1']};
        --pv-hero2: {palette['hero2']};
        --pv-success-bg: {palette['success_bg']};
        --pv-warning-bg: {palette['warning_bg']};
        --pv-danger-bg: {palette['danger_bg']};
      }}
      html, body, [data-testid="stAppViewContainer"] {{
        background: var(--pv-bg) !important;
        color: var(--pv-ink) !important;
      }}
      [data-testid="stAppViewContainer"] > .main {{
        background:
          radial-gradient(circle at 92% 7%, rgba(37, 164, 160, .09), transparent 26rem),
          linear-gradient(145deg, var(--pv-bg), var(--pv-bg2));
      }}
      [data-testid="stHeader"] {{ background: transparent !important; }}
      .block-container {{
        max-width: 1180px !important;
        padding: 1.4rem 2rem 3rem !important;
      }}
      h1, h2, h3, h4, p, li, label {{ color: var(--pv-ink); }}
      [data-testid="stMarkdownContainer"] p {{ color: var(--pv-muted); }}
      .pv-brand {{ display:flex; align-items:center; gap:13px; min-height:58px; }}
      .pv-logo {{
        width:48px; height:48px; border-radius:15px; display:flex; align-items:center;
        justify-content:center; font-size:25px; background:linear-gradient(145deg,#20b79c,#54a9bd);
        box-shadow:0 7px 18px rgba(17,155,128,.18);
      }}
      .pv-brand-name {{ color:var(--pv-ink); font-size:1.18rem; font-weight:850; line-height:1.2; }}
      .pv-brand-caption {{ color:var(--pv-muted); font-size:.64rem; letter-spacing:.16em; margin-top:4px; font-weight:700; }}
      .pv-nav-caption {{ color:var(--pv-muted); font-size:.68rem; font-weight:800; letter-spacing:.14em; margin:1.1rem 0 .35rem; }}
      div[data-testid="stRadio"] > label {{ display:none; }}
      div[data-testid="stRadio"] div[role="radiogroup"] {{
        display:flex; flex-wrap:wrap; gap:5px; width:100%;
        background:var(--pv-card); border:1px solid var(--pv-line); border-radius:17px;
        padding:6px; box-shadow:0 5px 18px rgba(17,55,65,.045);
      }}
      div[data-testid="stRadio"] div[role="radiogroup"] label {{
        border-radius:12px; padding:9px 15px; margin:0; border:1px solid transparent;
        color:var(--pv-muted); font-weight:750; transition:all .15s ease;
      }}
      div[data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) {{
        background:var(--pv-accent); color:#fff; border-color:var(--pv-accent);
      }}
      div[data-testid="stRadio"] div[role="radiogroup"] label p {{ color:inherit !important; font-size:.87rem; }}
      .pv-hero {{
        border:1px solid var(--pv-line); border-radius:27px; padding:42px 46px;
        background:linear-gradient(118deg,var(--pv-hero1),var(--pv-hero2));
        position:relative; overflow:hidden; margin:1.15rem 0 1.25rem;
      }}
      .pv-hero:after {{
        content:""; position:absolute; width:330px; height:330px; right:-100px; bottom:-210px;
        border:1px solid rgba(26,154,139,.2); border-radius:50%;
        box-shadow:0 0 0 28px rgba(26,154,139,.035),0 0 0 58px rgba(26,154,139,.025);
      }}
      .pv-kicker {{ color:var(--pv-accent-dark); font-size:.72rem; font-weight:900; letter-spacing:.17em; text-transform:uppercase; margin-bottom:13px; }}
      .pv-hero h1 {{ color:var(--pv-ink); font-size:clamp(2rem,4vw,3.25rem); line-height:1.09; letter-spacing:-.045em; margin:0 0 16px; font-weight:900; }}
      .pv-hero p {{ color:var(--pv-muted); font-size:1.03rem; line-height:1.75; max-width:850px; margin:0; }}
      .pv-section-title {{ color:var(--pv-ink); font-size:1.35rem; font-weight:850; letter-spacing:-.025em; margin:1.35rem 0 .2rem; }}
      .pv-section-subtitle {{ color:var(--pv-muted); font-size:.93rem; line-height:1.65; margin:0 0 1rem; }}
      .pv-card {{
        background:var(--pv-card); border:1px solid var(--pv-line); border-radius:20px;
        padding:21px 23px; height:100%; box-shadow:0 7px 22px rgba(25,63,75,.045);
      }}
      .pv-card + .pv-card {{ margin-top:12px; }}
      .pv-eyebrow {{ color:var(--pv-muted); font-size:.66rem; font-weight:900; letter-spacing:.16em; text-transform:uppercase; margin-bottom:8px; }}
      .pv-card-title {{ color:var(--pv-ink); font-size:1.2rem; font-weight:850; margin-bottom:6px; line-height:1.35; }}
      .pv-card-copy {{ color:var(--pv-muted); font-size:.88rem; line-height:1.7; }}
      .pv-stat {{ min-height:112px; }}
      .pv-stat .pv-card-title {{ font-size:1.38rem; }}
      .pv-feature {{ min-height:178px; }}
      .pv-feature-icon {{ width:44px; height:44px; display:flex; align-items:center; justify-content:center; border-radius:14px; background:var(--pv-bg2); font-size:1.25rem; margin-bottom:13px; }}
      .pv-cta {{ background:var(--pv-card2); border:1px solid var(--pv-line); border-radius:19px; padding:20px 24px; margin-top:18px; }}
      .pv-note {{ background:var(--pv-bg2); border-left:4px solid var(--pv-accent); color:var(--pv-muted); border-radius:0 12px 12px 0; padding:14px 17px; font-size:.82rem; line-height:1.65; margin-top:15px; }}
      .pv-status {{ border-radius:16px; padding:16px 19px; border:1px solid var(--pv-line); margin:15px 0; }}
      .pv-status-title {{ color:var(--pv-ink); font-weight:850; font-size:.98rem; margin-bottom:4px; }}
      .pv-status-copy {{ color:var(--pv-muted); font-size:.85rem; line-height:1.65; }}
      .pv-status-danger {{ background:var(--pv-danger-bg); border-color:#e9aeb5; }}
      .pv-status-warning {{ background:var(--pv-warning-bg); border-color:#e7cc8e; }}
      .pv-status-success {{ background:var(--pv-success-bg); border-color:#a6dacb; }}
      .pv-result {{ min-height:225px; background:var(--pv-bg2); border:1px solid var(--pv-line); border-radius:19px; padding:22px; }}
      .pv-result-label {{ color:var(--pv-muted); font-size:.66rem; letter-spacing:.15em; font-weight:900; text-transform:uppercase; margin-bottom:10px; }}
      .pv-result-value {{ font-size:1.85rem; line-height:1.2; font-weight:950; margin-bottom:10px; letter-spacing:-.035em; }}
      .pv-result-value.good {{ color:var(--pv-accent-dark); }}
      .pv-result-value.warn {{ color:#bd8527; }}
      .pv-result-value.bad {{ color:#b63e4a; }}
      .pv-score-row {{ margin:15px 0 17px; }}
      .pv-score-head {{ display:flex; align-items:center; justify-content:space-between; gap:12px; color:var(--pv-ink); font-weight:750; font-size:.86rem; margin-bottom:7px; }}
      .pv-score-number {{ color:var(--pv-muted); font-variant-numeric:tabular-nums; font-family:ui-monospace,monospace; }}
      .pv-track {{ height:9px; background:var(--pv-line); border-radius:99px; overflow:hidden; }}
      .pv-fill {{ height:100%; background:linear-gradient(90deg,#139a80,#2d91aa); border-radius:99px; }}
      .pv-footer {{ text-align:center; color:var(--pv-muted); font-size:.68rem; letter-spacing:.12em; line-height:1.9; padding-top:26px; }}
      [data-testid="stFileUploader"] {{ background:var(--pv-card2); border:1px dashed var(--pv-line); border-radius:15px; padding:10px; }}
      [data-testid="stFileUploaderDropzone"] {{ background:var(--pv-card2) !important; border:0 !important; }}
      [data-testid="stFileUploader"] section {{ background:transparent; }}
      [data-testid="stImage"] img {{ border-radius:14px; }}
      .stButton > button {{ border-radius:13px; border:1px solid var(--pv-line); font-weight:800; min-height:44px; }}
      .stButton > button[kind="primary"] {{ background:var(--pv-accent); color:#fff; border-color:var(--pv-accent); }}
      .stButton > button[kind="primary"] p {{ color:#fff !important; }}
      [data-testid="stToggle"] label p {{ color:var(--pv-muted) !important; font-weight:700; font-size:.8rem; }}
      [data-testid="stAlert"] {{ border-radius:14px; }}
      @media (max-width: 760px) {{
        .block-container {{ padding:1rem 1rem 2rem !important; }}
        .pv-hero {{ padding:28px 24px; }}
        .pv-card {{ padding:18px; }}
        .pv-brand-caption {{ letter-spacing:.1em; }}
      }}
    </style>
    """,
    unsafe_allow_html=True,
)

# Navigasi antarhalaman
if "pv_navigation" not in st.session_state:
    st.session_state["pv_navigation"] = "Beranda"

def go_to_classification() -> None:
    """Ubah navigasi melalui callback, sebelum widget radio dirender ulang."""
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

nav_col, _ = st.columns([5.7, 1.3])
with nav_col:
    page = st.radio(
        "Navigasi PerahuVision",
        ["Beranda", "Klasifikasi", "Jenis perahu", "Metodologi", "Tentang"],
        horizontal=True,
        label_visibility="collapsed",
        key="pv_navigation",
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
          <div class="pv-kicker">Vision-language · Zero-shot image classification</div>
          <h1>Mengenali perahu.<br>Memahami karakter visualnya.</h1>
          <p>PerahuVision membantu mengenali tiga jenis perahu tradisional Sulawesi Tenggara melalui citra.
          Sistem menggunakan OpenAI CLIP ViT-L/14 dengan strategi prompt E7, tanpa pelatihan ulang pada dataset aplikasi.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    a, b = st.columns(2)
    with a:
        render_card("Model", "ViT-L/14", "OpenAI CLIP", "pv-stat")
    with b:
        render_card("Prompt", "E7", "Dua deskripsi teks untuk setiap kelas", "pv-stat")
    c, d = st.columns(2)
    with c:
        render_card("Kelas", "3 kategori", "Katinting · Bagan Perahu · Koli-koli", "pv-stat")
    with d:
        render_card("Perangkat inferensi", "CPU · ONNX Runtime", "Model visual dijalankan pada server aplikasi", "pv-stat")

    st.markdown('<div class="pv-section-title">Yang dapat dilakukan</div>', unsafe_allow_html=True)
    st.markdown('<div class="pv-section-subtitle">Kenali fitur utama PerahuVision</div>', unsafe_allow_html=True)
    f1, f2, f3 = st.columns(3)
    with f1:
        render_card("📷", "Klasifikasi foto", "Unggah citra perahu dan dapatkan kandidat kelas berdasarkan skor cosine similarity tertinggi.", "pv-feature")
    with f2:
        render_card("🧭", "Mengenal tiga kelas", "Pelajari karakter visual Katinting, Bagan Perahu, dan Koli-koli sebagai acuan.", "pv-feature")
    with f3:
        render_card("🔬", "Metode transparan", "Lihat ringkasan model, prompt E7, preprocessing, dan mekanisme pengambilan keputusan.", "pv-feature")

    st.markdown(
        """
        <div class="pv-cta">
          <div class="pv-card-title">Siap mencoba?</div>
          <div class="pv-card-copy">Gunakan foto yang menampilkan bentuk perahu dengan cukup jelas.</div>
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
