import numpy as np
from PIL import Image, ImageOps

MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)

def preprocess(img, size=224):
    """Setara preprocessing CLIP: resize sisi pendek, center crop, normalisasi."""
    img = ImageOps.exif_transpose(img).convert("RGB")
    w, h = img.size
    nw, nh = (size, int(size * h / w)) if w <= h else (int(size * w / h), size)
    img = img.resize((nw, nh), Image.BICUBIC)
    left, top = int(round((nw - size) / 2)), int(round((nh - size) / 2))
    x = np.asarray(img.crop((left, top, left + size, top + size)), np.float32) / 255
    return ((x - MEAN) / STD).transpose(2, 0, 1)[None]
