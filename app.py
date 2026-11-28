"""Klasifikasi 4 jenis Monstera (MobileNetV2) - aplikasi Streamlit.

Logika inferensi disalin dari notebook UASPOLA.ipynb:
  - preprocessing : RGB -> resize 224x224 (INTER_AREA) -> preprocess_input MobileNetV2
  - validasi      : confidence >= thr_conf DAN similarity prototipe >= thr_sim
  - multi-crop    : 19 potongan, voting berbobot confidence, minimal MIN_VALID lolos
"""
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import numpy as np
import streamlit as st
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# ----------------------------------------------------------------------------
# Konfigurasi
# ----------------------------------------------------------------------------
MODEL_DIR = Path(__file__).parent / "model"
MODEL_FILE = MODEL_DIR / "monstera_mobilenetv2.keras"
PROTO_FILE = MODEL_DIR / "prototypes.npy"
THR_FILE = MODEL_DIR / "threshold.json"
IMG_SIZE = (224, 224)

st.set_page_config(page_title="Klasifikasi Monstera", page_icon="🌿", layout="centered")


# ----------------------------------------------------------------------------
# Memuat model (sekali saja, di-cache)
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Memuat model...")
def load_artifacts():
    for f in (MODEL_FILE, PROTO_FILE, THR_FILE):
        if not f.exists():
            raise FileNotFoundError(f"File tidak ditemukan: {f}")

    model = tf.keras.models.load_model(MODEL_FILE, compile=False)
    # satu model dengan dua keluaran: probabilitas kelas + embedding (layer "gap")
    dual = tf.keras.Model(model.input, [model.output, model.get_layer("gap").output])

    prototypes = np.load(PROTO_FILE)
    with open(THR_FILE) as f:
        cfg = json.load(f)
    return dual, prototypes, cfg


def l2n(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-9)


def nama_cantik(n):
    return n.replace("_", " ").title()


# ----------------------------------------------------------------------------
# Inferensi
# ----------------------------------------------------------------------------
def baca_gambar(file_bytes):
    arr = np.frombuffer(file_bytes, np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Gambar tidak dapat dibaca.")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def buat_crops(img):
    h, w = img.shape[:2]
    crops = [img]
    for scale in (0.6, 0.4):
        side = max(int(min(h, w) * scale), 1)
        ys = np.linspace(0, h - side, 3).astype(int)
        xs = np.linspace(0, w - side, 3).astype(int)
        for y in ys:
            for x in xs:
                crops.append(img[y:y + side, x:x + side])
    return crops


def jalankan_model(dual, prototypes, crops):
    X = np.stack([
        cv2.resize(c, IMG_SIZE, interpolation=cv2.INTER_AREA).astype("float32")
        for c in crops
    ])
    X = preprocess_input(X)
    probs, emb = dual(X, training=False)
    probs = probs.numpy()
    sims_all = l2n(emb.numpy()) @ prototypes.T
    return probs, sims_all


def analisis(img, mode, min_valid, dual, prototypes, cfg):
    class_names = cfg["class_names"]
    thr_conf, thr_sim = cfg["thr_conf"], cfg["thr_sim"]

    crops = buat_crops(img) if mode == "Multi-crop (voting)" else [img]
    probs, sims_all = jalankan_model(dual, prototypes, crops)

    conf = probs.max(1)
    pred = probs.argmax(1)
    sims = sims_all.max(1)
    valid = (conf >= thr_conf) & (sims >= thr_sim)

    if mode == "Multi-crop (voting)":
        kelas_final = None
        if valid.sum() >= min_valid:
            skor = {k: conf[(pred == k) & valid].sum() for k in range(len(class_names))}
            kelas_final = class_names[max(skor, key=skor.get)]
        ringkas = f"{int(valid.sum())}/{len(crops)} potongan lolos ambang"
    else:
        kelas_final = class_names[int(pred[0])] if valid[0] else None
        ringkas = f"confidence {conf[0]:.1%} | similarity {sims[0]:.2f}"

    return {
        "kelas": kelas_final,
        "ringkas": ringkas,
        "probs_utuh": probs[0],       # indeks 0 = gambar utuh
        "sims_utuh": sims_all[0],
        "conf_utuh": float(conf[0]),
        "sim_utuh": float(sims[0]),
        "jumlah_valid": int(valid.sum()),
        "jumlah_crop": len(crops),
    }


# ----------------------------------------------------------------------------
# Antarmuka
# ----------------------------------------------------------------------------
st.title("🌿 Klasifikasi Jenis Monstera")
st.caption("Mengenali 4 jenis: Albo, Aurea, Burle Marx Flame, dan Thai Constellation "
           "(MobileNetV2, transfer learning).")

try:
    dual, prototypes, cfg = load_artifacts()
except Exception as e:
    st.error(f"Model gagal dimuat: {e}")
    st.info("Pastikan folder `model/` berisi `monstera_mobilenetv2.keras`, "
            "`prototypes.npy`, dan `threshold.json`.")
    st.stop()

with st.sidebar:
    st.header("Pengaturan")
    mode = st.radio("Metode prediksi", ["Gambar utuh", "Multi-crop (voting)"],
                    help="Multi-crop memotong gambar menjadi 19 bagian lalu melakukan voting.")
    min_valid = 2
    if mode == "Multi-crop (voting)":
        min_valid = st.slider("Minimal potongan yang lolos", 1, 6, 2)
    detail = st.checkbox("Tampilkan detail teknis", value=True)
    st.divider()
    st.caption(f"Ambang confidence: **{cfg['thr_conf']:.3f}**  \n"
               f"Ambang similarity: **{cfg['thr_sim']:.3f}**")

sumber = st.radio("Sumber gambar", ["Unggah file", "Kamera"], horizontal=True)
if sumber == "Unggah file":
    file = st.file_uploader("Pilih foto daun/tanaman monstera",
                            type=["jpg", "jpeg", "png", "webp", "bmp"])
else:
    file = st.camera_input("Ambil foto")

if file is not None:
    try:
        img = baca_gambar(file.getvalue())
    except Exception as e:
        st.error(str(e))
        st.stop()

    st.image(img, caption="Gambar masukan", use_container_width=True)

    with st.spinner("Menganalisis..."):
        hasil = analisis(img, mode, min_valid, dual, prototypes, cfg)

    if hasil["kelas"]:
        st.success(f"### Monstera {nama_cantik(hasil['kelas'])}\n{hasil['ringkas']}")
    else:
        st.error(f"### Bukan salah satu dari 4 jenis monstera\n{hasil['ringkas']}")
        st.caption("Gambar ditolak karena confidence atau kemiripan dengan kelas terlatih "
                   "terlalu rendah. Coba foto yang lebih jelas dan fokus pada daun.")

    st.subheader("Probabilitas per kelas (gambar utuh)")
    for nama, p in zip(cfg["class_names"], hasil["probs_utuh"]):
        st.write(f"{nama_cantik(nama)} — {p:.1%}")
        st.progress(float(p))

    if detail:
        with st.expander("Detail teknis"):
            st.table({
                "Kelas": [nama_cantik(n) for n in cfg["class_names"]],
                "Probabilitas": [f"{p:.1%}" for p in hasil["probs_utuh"]],
                "Similarity": [f"{s:.2f}" for s in hasil["sims_utuh"]],
            })
            st.write(f"Confidence maks: **{hasil['conf_utuh']:.3f}** "
                     f"(ambang {cfg['thr_conf']:.3f})")
            st.write(f"Similarity maks: **{hasil['sim_utuh']:.3f}** "
                     f"(ambang {cfg['thr_sim']:.3f})")
            if mode == "Multi-crop (voting)":
                st.write(f"Potongan lolos: **{hasil['jumlah_valid']}/{hasil['jumlah_crop']}** "
                         f"(minimal {min_valid})")

st.divider()
st.caption("Catatan: Albo dan Thai Constellation sama-sama variegata putih sehingga "
           "kadang tertukar. Hasil bersifat perkiraan.")
