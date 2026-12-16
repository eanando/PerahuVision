import time
import urllib.request
from pathlib import Path
import numpy as np
import onnxruntime as ort
import streamlit as st
from PIL import Image
from preprocess import preprocess

# Ganti dengan username dan nama repo GitHub Anda (repo harus public)
RELEASE = "https://github.com/eanando/perahuvision/releases/download/v1.0/"

def ambil(nama):
    """Pakai file lokal di model/; jika tidak ada, unduh dari GitHub Releases."""
    path = Path("model") / nama
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        sementara = path.with_name(nama + ".part")
        urllib.request.urlretrieve(RELEASE + nama, sementara)
        sementara.replace(path)
    return str(path)
CLASSES = ["Katinting", "Bagan Perahu", "Koli-koli"]
MODEL_FILE = "vision_fp32.onnx"   # tanpa kompresi; ganti ke vision_int8.onnx jika server putus
MIN_SCORE, MIN_MARGIN = 0.15, 0.01
INFO = {
    "Katinting": "Perahu kayu panjang bermotor tempel, dengan poros baling-baling dan tempat duduk di buritan.",
    "Bagan Perahu": "Perahu penangkap ikan dengan rangka angkat jaring yang lebar dan tiang-tiang tinggi.",
    "Koli-koli": "Sampan kayu kecil dan ramping yang umumnya digerakkan dengan dayung.",
}

st.set_page_config(page_title="PerahuVision", page_icon="🛶", layout="centered")
head, sw = st.columns([3, 1])
head.markdown("## 🛶 PerahuVision\nSulawesi Tenggara, computer vision")
dark = sw.toggle("🌙 Mode gelap")
bg, card, ink, line = ("#0f1c22", "#172a32", "#e8f1f3", "#2b434d") if dark else ("#f3f7f8", "#ffffff", "#163040", "#dbe5e8")
st.markdown(f"""<style>
.stApp, header[data-testid="stHeader"] {{background:{bg}}}
.stApp :is(h1,h2,h3,p,li,label,span), .card {{color:{ink}}}
.card {{background:{card};border:1px solid {line};border-radius:16px;padding:18px;margin-bottom:12px}}
.card small {{opacity:.7}} .card b {{font-size:1.25rem}}
.hero {{background:linear-gradient(120deg,rgba(22,158,130,.14),rgba(40,120,170,.10))}}
.bar {{height:10px;border-radius:9px;background:{line};margin:4px 0 12px}}
.bar i {{display:block;height:100%;border-radius:9px;background:linear-gradient(90deg,#0d8a70,#2a7da6)}}
[data-testid="stFileUploaderDropzone"] {{background:{card}}}
.stApp button[kind="primary"] {{background:#139c80;border-color:#139c80}}
.stApp button[kind="primary"] p {{color:#fff}}
.stApp [data-testid="stFileUploaderDropzone"] button :is(p,span) {{color:#163040}}
</style>""", unsafe_allow_html=True)

def card(html, extra=""):
    st.markdown(f'<div class="card {extra}">{html}</div>', unsafe_allow_html=True)

@st.cache_resource(show_spinner="Mengunduh dan memuat model (hanya pertama kali)...")
def load_model():
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 2
    opt.enable_cpu_mem_arena = False   # hemat RAM
    path = ambil(MODEL_FILE)
    text = np.load(ambil("text_e7.npy"))
    return ort.InferenceSession(path, opt, providers=["CPUExecutionProvider"]), text

home, clf, kinds, method, about = st.tabs(["Beranda", "Klasifikasi", "Jenis perahu", "Metodologi", "Tentang"])

with home:
    card("<h2>Mengenali perahu.<br>Memahami karakter visualnya.</h2>PerahuVision mengenali tiga jenis perahu "
         "tradisional Sulawesi Tenggara dengan CLIP ViT-L/14 dan prompt E7, tanpa pelatihan ulang.", "hero")
    for col, (t, v) in zip(st.columns(3), [("Model", "ViT-L/14"), ("Prompt", "E7"), ("Kelas", "3 kategori")]):
        with col: card(f"<small>{t}</small><br><b>{v}</b>")
    st.info("Buka tab Klasifikasi untuk mengunggah foto.")

with clf:
    st.subheader("Klasifikasi gambar")
    file = st.file_uploader("Unggah satu foto perahu", type=["jpg", "jpeg", "png", "webp"])
    if file:
        img = Image.open(file)
        st.image(img, width=360)
    if file and st.button("✦ Analisis gambar", type="primary", use_container_width=True):
        session, text = load_model()
        t0 = time.time()
        emb = session.run(None, {"image": preprocess(img)})[0][0]
        scores = text @ (emb / np.linalg.norm(emb))
        secs = time.time() - t0
        order = scores.argsort()[::-1]
        top, gap, name = scores[order[0]], scores[order[0]] - scores[order[1]], CLASSES[order[0]]
        if top < MIN_SCORE:
            st.error(f"Gambar mungkin di luar kategori. Skor tertinggi di bawah ambang (kandidat: {name}, bukan prediksi).")
            title = "Di luar kategori"
        elif gap < MIN_MARGIN:
            st.warning("Prediksi belum meyakinkan: skor dua kelas teratas berdekatan. Tinjau secara manual.")
            title = name
        else:
            title = name
        card(f"<small>Hasil</small><br><b>{title}</b><br><small>Waktu inferensi: {secs:.2f} detik (CPU)</small>")
        hi, lo = scores.max(), scores.min()
        rows = "".join(f'{CLASSES[i]}: {scores[i]:.5f}<div class="bar"><i style="width:{15 + 85 * (scores[i] - lo) / (hi - lo + 1e-9):.0f}%"></i></div>' for i in order)
        card(f"<b>Skor cosine similarity</b><br><br>{rows}<small>Selisih dua teratas: {gap:.5f}. "
             "Skor bukan probabilitas; panjang batang bersifat relatif.</small>")

with kinds:
    for k, v in INFO.items():
        card(f"<b>{k}</b><br>{v}")

with method:
    st.markdown("""1. Gambar di-resize dan di-crop ke 224×224 px.
2. Image encoder CLIP ViT-L/14 (format ONNX) menghasilkan embedding.
3. Embedding teks E7 (dua deskripsi per kelas, dirata-ratakan) sudah dihitung sebelumnya.
4. Cosine similarity dihitung, lalu kelas dengan skor tertinggi dipilih (argmax).

Ambang 0,15 (luar kategori) dan 0,01 (ambigu) masih heuristik dan belum tervalidasi.""")

with about:
    st.write("Demonstrasi penelitian Computer Vision tentang klasifikasi zero-shot perahu tradisional Sulawesi Tenggara.")
