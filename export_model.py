# Jalankan SEKALI di Google Colab (bukan di Streamlit).
# !pip -q install ftfy regex onnx onnxruntime huggingface_hub git+https://github.com/openai/CLIP.git
from pathlib import Path
import numpy as np, torch, clip, onnxruntime as ort
from PIL import Image, ImageOps
from onnxruntime.quantization import quantize_dynamic, QuantType

DATASET = Path("dataset perahu comvis")
assert all((DATASET / c).is_dir() for c in ["katinting", "bagan perahu", "koli-koli"]), "Folder dataset belum lengkap"
CLASSES = ["katinting", "bagan perahu", "koli-koli"]
# Disalin persis dari notebook
E7 = [
 [
  "A photo of a long wooden motorboat with an outboard engine and a seat at the stern.",
  "A photo of a long painted wooden boat with a motor and a propeller shaft at the back."
 ],
 [
  "A traditional bagan lift-net fishing boat with a large raised rectangular frame supported by tall poles above the hull.",
  "A photo of a fishing vessel with a broad elevated net-support platform and several tall upright poles forming a clear framework."
 ],
 [
  "A photo of a koli-koli, a small wooden canoe moved by a paddle.",
  "A small narrow wooden canoe propelled by a paddle."
 ]
]
out = Path("model"); out.mkdir(exist_ok=True)
model, _ = clip.load("ViT-L/14", device="cpu", jit=False); model.eval()

with torch.no_grad():
    vecs = []
    for prompts in E7:  # sama dengan build_class_text_embedding di notebook
        f = model.encode_text(clip.tokenize(prompts))
        f = f / f.norm(dim=-1, keepdim=True)
        m = f.mean(0)
        vecs.append(m / m.norm())
np.save(out / "text_e7.npy", torch.stack(vecs).numpy())

# Hanya image encoder yang diekspor; text encoder tidak dibutuhkan lagi
torch.onnx.export(model.visual, torch.randn(1, 3, 224, 224), str(out / "vision_fp32.onnx"),
    input_names=["image"], output_names=["emb"], opset_version=17, dynamo=False)
quantize_dynamic(str(out / "vision_fp32.onnx"), str(out / "vision_int8.onnx"),
    weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm"], per_channel=True)
print("Ukuran int8 (MB):", (out / "vision_int8.onnx").stat().st_size / 1e6)

# Evaluasi ulang model terkompresi memakai preprocessing milik aplikasi
from preprocess import preprocess
text = np.load(out / "text_e7.npy")
for nama in ["vision_fp32.onnx", "vision_int8.onnx"]:
    sess = ort.InferenceSession(str(out / nama), providers=["CPUExecutionProvider"])
    ok = n = 0; tops = []; margins = []
    for i, cls in enumerate(CLASSES):
        for p in sorted((DATASET / cls).rglob("*")):
            if p.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}: continue
            e = sess.run(None, {"image": preprocess(Image.open(p))})[0][0]
            s = text @ (e / np.linalg.norm(e))
            ok += int(s.argmax() == i); n += 1
            a = np.sort(s); tops.append(a[-1]); margins.append(a[-1] - a[-2])
    print(f"{nama} akurasi: {ok}/{n} = {ok/n:.4f}  (notebook fp32: 136/148 = 0.9189)")
    print("Skor teratas terendah:", min(tops), "| median selisih:", np.median(margins))
print("Selesai. Upload vision_fp32.onnx dan text_e7.npy dari folder model/ ke GitHub Releases tag v1.0")
