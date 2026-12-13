"""Klasifikasi 4 jenis Monstera - Streamlit.

Alur deteksi disamakan dengan fungsi prediksi_final() pada notebook Colab:
1. CLIP menyaring objek tanaman/bukan tanaman.
2. MobileNetV2 memproses 19 crop (gambar utuh + 18 crop).
3. Setiap crop diuji dengan threshold confidence dan similarity.
4. Voting berbobot confidence menentukan kelas akhir.
5. Hasil ditampilkan dengan komposisi gambar, judul, warna, dan keterangan
   seperti visualisasi prediksi_final() di Colab.
"""
import contextlib
import io
import json
import os
import textwrap
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import cv2
import numpy as np
import streamlit as st
import tensorflow as tf
import torch
import matplotlib.pyplot as plt
from PIL import Image
from transformers import CLIPModel, CLIPProcessor
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


# ---------------------------------------------------------------------------
# Konfigurasi
# ---------------------------------------------------------------------------
MODEL_DIR = Path(__file__).parent / "model"
MODEL_FILE = MODEL_DIR / "monstera_mobilenetv2.keras"
PROTO_FILE = MODEL_DIR / "prototypes.npy"
THR_FILE = MODEL_DIR / "threshold.json"

IMG_SIZE = (224, 224)
MIN_VALID = 2

PROMPT_TANAMAN = [
    "a photo of a plant",
    "a photo of a houseplant",
    "a photo of a monstera plant",
    "a close-up photo of green leaves",
    "a photo of a potted plant",
]
PROMPT_BUKAN = [
    "a photo of a cat",
    "a photo of a dog",
    "a photo of a person",
    "a photo of a human face",
    "a photo of a car",
    "a photo of a building",
    "a photo of food",
    "a photo of furniture",
    "a photo of an animal",
    "a photo of a phone or electronic device",
    "a screenshot or document",
    "a photo of a street or room",
]
PROMPTS = PROMPT_TANAMAN + PROMPT_BUKAN
THR_PLANT = 0.5

st.set_page_config(
    page_title="Klasifikasi Jenis Monstera",
    page_icon="🌿",
    layout="centered",
)


# ---------------------------------------------------------------------------
# Memuat model
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Memuat model MobileNetV2...")
def load_mobilenet_artifacts():
    for file_path in (MODEL_FILE, PROTO_FILE, THR_FILE):
        if not file_path.exists():
            raise FileNotFoundError(f"File tidak ditemukan: {file_path}")

    model = tf.keras.models.load_model(MODEL_FILE, compile=False)
    embed_model = tf.keras.Model(
        model.input, model.get_layer("gap").output
    )

    prototypes = np.load(PROTO_FILE)
    with open(THR_FILE, "r", encoding="utf-8") as file:
        config = json.load(file)

    return model, embed_model, prototypes, config


@st.cache_resource(show_spinner="Memuat CLIP (pertama kali mungkin perlu waktu)...")
def load_clip_artifacts():
    clip_model = CLIPModel.from_pretrained(
        "openai/clip-vit-base-patch32"
    ).eval()
    clip_processor = CLIPProcessor.from_pretrained(
        "openai/clip-vit-base-patch32"
    )
    return clip_model, clip_processor


# ---------------------------------------------------------------------------
# Fungsi pendukung - mengikuti notebook Colab
# ---------------------------------------------------------------------------
def l2n(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-9)


def nama_rapi(kelas):
    return kelas.replace("_", " ").title()


def baca_gambar(file_bytes):
    array = np.frombuffer(file_bytes, np.uint8)
    img_bgr = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ValueError("Gambar tidak dapat dibaca.")
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def skor_tanaman(img_rgb, clip_model, clip_processor):
    # Sama dengan Image.open(path_gambar).convert("RGB") pada Colab.
    pil_image = Image.fromarray(img_rgb).convert("RGB")
    inputs = clip_processor(
        text=PROMPTS,
        images=pil_image,
        return_tensors="pt",
        padding=True,
    )
    with torch.no_grad():
        scores = clip_model(**inputs).logits_per_image[0].softmax(0).cpu().numpy()

    return float(scores[:len(PROMPT_TANAMAN)].sum()), PROMPTS[int(scores.argmax())]


def buat_crops(img):
    # Disamakan dengan fungsi buat_crops() pada notebook.
    height, width = img.shape[:2]
    crops = [img]

    for scale in (0.6, 0.4):
        side = int(min(height, width) * scale)
        ys = np.linspace(0, height - side, 3).astype(int)
        xs = np.linspace(0, width - side, 3).astype(int)

        for y in ys:
            for x in xs:
                crops.append(img[y:y + side, x:x + side])

    return crops


def prediksi_multicrop(img, model, embed_model, prototypes, config):
    crops = buat_crops(img)

    batch = np.stack([
        preprocess_input(
            cv2.resize(
                crop, IMG_SIZE, interpolation=cv2.INTER_AREA
            ).astype("float32")
        )
        for crop in crops
    ])

    probabilities = model.predict(batch, verbose=0)
    embeddings = l2n(embed_model.predict(batch, verbose=0))
    similarities = (embeddings @ prototypes.T).max(1)

    confidence = probabilities.max(1)
    predicted_classes = probabilities.argmax(1)

    valid = (
        (confidence >= float(config["thr_conf"]))
        & (similarities >= float(config["thr_sim"]))
    )

    final_class = None
    if valid.sum() >= MIN_VALID:
        scores = {
            class_index: confidence[
                (predicted_classes == class_index) & valid
            ].sum()
            for class_index in range(len(config["class_names"]))
        }
        final_class = config["class_names"][
            max(scores, key=scores.get)
        ]

    return final_class, int(valid.sum()), len(crops)


def prediksi_final(img, model, embed_model, prototypes, config,
                   clip_model, clip_processor):
    # Mengikuti urutan prediksi_final() pada Colab.
    plant_score, _ = skor_tanaman(
        img, clip_model, clip_processor
    )

    if plant_score < THR_PLANT:
        status = "OBJEK TIDAK DIKENALI"
        color = "#C62828"
        description = (
            "Gambar yang diunggah tidak terdeteksi sebagai tanaman. "
            "Mohon unggah gambar tanaman Monstera yang sesuai."
        )
        final_class = None
        valid_crops, total_crops = 0, 0

    else:
        final_class, valid_crops, total_crops = prediksi_multicrop(
            img, model, embed_model, prototypes, config
        )

        if final_class:
            status = f"MONSTERA {nama_rapi(final_class).upper()}"
            color = "#2E7D32"
            description = (
                f"Tanaman teridentifikasi sebagai "
                f"Monstera {nama_rapi(final_class)}."
            )
        else:
            class_list = ", ".join(
                nama_rapi(class_name)
                for class_name in config["class_names"]
            )
            status = "JENIS TIDAK TERDAFTAR"
            color = "#EF6C00"
            description = (
                "Gambar terdeteksi sebagai tanaman, namun tidak termasuk "
                "dalam empat jenis Monstera yang dikenali sistem "
                f"({class_list})."
            )

    return {
        "kelas": final_class,
        "status": status,
        "warna": color,
        "keterangan": description,
        "skor_tanaman": plant_score,
        "crop_valid": valid_crops,
        "crop_total": total_crops,
    }


def tampilkan_hasil_colab(img, hasil):
    # Meniru susunan visualisasi matplotlib pada prediksi_final() Colab.
    fig, ax = plt.subplots(figsize=(6, 6.6))
    ax.imshow(img)
    ax.axis("off")
    ax.set_title(
        hasil["status"],
        fontsize=14,
        fontweight="bold",
        color=hasil["warna"],
        pad=12,
    )
    fig.text(
        0.5,
        0.04,
        "\n".join(textwrap.wrap(hasil["keterangan"], 60)),
        ha="center",
        va="bottom",
        fontsize=10,
    )
    plt.subplots_adjust(bottom=0.14)
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Antarmuka Streamlit
# ---------------------------------------------------------------------------
st.title("🌿 Klasifikasi Jenis Monstera")
st.caption(
    "Deteksi 4 jenis Monstera menggunakan CLIP dan MobileNetV2: "
    "Albo, Aurea, Burle Marx Flame, dan Thai Constellation."
)

try:
    model, embed_model, prototypes, config = load_mobilenet_artifacts()
    clip_model, clip_processor = load_clip_artifacts()
except Exception as error:
    st.error(f"Model gagal dimuat: {error}")
    st.info(
        "Pastikan folder `model/` berisi tiga file model terbaru dan "
        "`requirements.txt` sudah diperbarui."
    )
    st.stop()

with st.sidebar:
    st.header("Informasi Model")
    st.write("**Arsitektur:** MobileNetV2")
    st.write("**Penyaring objek:** CLIP ViT-B/32")
    st.write("**Metode klasifikasi:** Multi-crop voting")
    st.write(f"**Minimal crop valid:** {MIN_VALID} dari 19")
    st.divider()
    st.caption(
        f"Threshold confidence: **{float(config['thr_conf']):.3f}**"
    )
    st.caption(
        f"Threshold similarity: **{float(config['thr_sim']):.3f}**"
    )
    st.caption(f"Threshold CLIP tanaman: **{THR_PLANT:.2f}**")

source = st.radio(
    "Sumber gambar",
    ["Unggah file", "Kamera"],
    horizontal=True,
)

if source == "Unggah file":
    uploaded_file = st.file_uploader(
        "Pilih gambar tanaman Monstera",
        type=["jpg", "jpeg", "png", "webp", "bmp"],
    )
else:
    uploaded_file = st.camera_input("Ambil foto tanaman Monstera")

if uploaded_file is not None:
    try:
        image_rgb = baca_gambar(uploaded_file.getvalue())
    except Exception as error:
        st.error(str(error))
        st.stop()

    with st.spinner("Mendeteksi objek dan mengklasifikasikan Monstera..."):
        result = prediksi_final(
            image_rgb,
            model,
            embed_model,
            prototypes,
            config,
            clip_model,
            clip_processor,
        )

    st.subheader("Hasil Deteksi")
    tampilkan_hasil_colab(image_rgb, result)

    with st.expander("Detail teknis prediksi"):
        st.write(f"**Skor CLIP tanaman:** {result['skor_tanaman']:.4f}")
        st.write(f"**Ambang CLIP:** {THR_PLANT:.2f}")
        st.write(
            f"**Potongan lolos threshold:** "
            f"{result['crop_valid']}/{result['crop_total']}"
        )
        st.write(
            f"**Threshold confidence:** {float(config['thr_conf']):.4f}"
        )
        st.write(
            f"**Threshold similarity:** {float(config['thr_sim']):.4f}"
        )

st.divider()
st.caption(
    "Alur deteksi mengikuti fungsi prediksi_final() pada notebook Google Colab."
)
