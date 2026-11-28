# Klasifikasi Jenis Monstera (Streamlit)

Struktur folder:

```
monstera-app/
├── app.py
├── requirements.txt
├── README.md
└── model/
    ├── monstera_mobilenetv2.keras
    ├── prototypes.npy
    └── threshold.json
```

## 1. Ambil file model dari Google Drive

Salin dari `MyDrive/monstera_hasil/model/` ke folder `model/`:

- `monstera_mobilenetv2.keras`
- `prototypes.npy`
- `threshold.json`

## 2. Samakan versi TensorFlow dengan Colab

Jalankan di Colab:

```python
import tensorflow as tf; print(tf.__version__)
```

Lalu ubah baris di `requirements.txt` agar sama, misalnya `tensorflow-cpu==2.19.0`.
Ini mencegah error saat memuat file `.keras`.

## 3. Jalankan lokal

```bash
pip install -r requirements.txt
streamlit run app.py
```

## 4. Deploy ke Streamlit Community Cloud

1. Unggah folder ini ke repositori GitHub (file model sekitar 25 MB, aman untuk GitHub biasa).
2. Buka https://share.streamlit.io, pilih **New app**, arahkan ke repositori dan `app.py`.
3. Di **Advanced settings**, pilih Python **3.11** (TensorFlow belum mendukung versi terbaru).
4. Klik **Deploy**.
