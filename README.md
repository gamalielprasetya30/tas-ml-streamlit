# Dashboard Machine Learning - Tes Akhir Semester

Aplikasi web Machine Learning interaktif berbasis **Python** dan **Streamlit** yang terintegrasi dengan **MongoDB Atlas** (`pymongo`).

- **Nama:** Gamaliel Prasetya Adi
- **NIM:** 682021055
- **Mata Kuliah:** Data Science / Machine Learning
- **Dosen Pengampu:** Dr. Suryasatriya Trihandaru, M.Sc.nat - UKSW

---

## Fitur Utama

1. **Menu 1 — Regresi Linear (`LinearRegression`)**
   - Dataset bawaan `load_diabetes` dari `scikit-learn`.
   - Preview data, statistik deskriptif, pemilihan fitur `X`, dan slider `train_test_split`.
   - Metrik evaluasi **R² Score**, **MSE**, **RMSE**, scatter plot **Aktual vs Prediksi** beserta garis regresi, dan form prediksi langsung.
2. **Menu 2 — Klasifikasi (`Classification`)**
   - Pilihan dataset (`Iris`, `Wine`, `Breast Cancer`) dan pilihan algoritma (`Random Forest Classifier`, `Decision Tree Classifier`, `Logistic Regression`).
   - Metrik **Accuracy**, **Precision**, **Recall**, **F1-Score**, **Confusion Matrix**, dan slider prediksi kelas real-time beserta probabilitasnya.
3. **Menu 3 — Clustering (`KMeans` + `PCA`)**
   - Slider interaktif jumlah cluster ($k = 2$ sampai $8$).
   - Metrik **Silhouette Score**, **Inertia**, grafik Elbow Method, dan visualisasi **PCA 2D scatter plot** lengkap dengan titik centroid.
4. **Menu 4 — Tambah Dataset ke MongoDB & Retraining Model**
   - Studi kasus Klasifikasi Bunga Iris.
   - Menyimpan data baru ke collection `datasets_custom` pada database `tas_ml_682021055`, menggabungkannya dengan dataset awal (`pandas.concat`), melakukan *retraining* otomatis, serta membandingkan metrik sebelum dan sesudah retraining.
5. **Menu 5 — Komentar Publik (Guestbook / Feedback)**
   - Form komentar pengunjung (Nama, Asal/Instansi, Rating 1–5 bintang, Isi Komentar) yang disimpan ke collection `public_comments` dan ditampilkan secara real-time dari yang terbaru.

---

## Struktur Direktori

```text
tas-ml-682021055/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── .streamlit/
│   ├── config.toml
│   └── secrets.toml.example
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── database.py
│   ├── ml_models.py
│   └── views/
│       ├── __init__.py
│       ├── components.py
│       ├── regression.py
│       ├── classification.py
│       ├── clustering.py
│       ├── retraining.py
│       └── guestbook.py
└── tests/
    └── test_ml_and_db.py
```

---

## Cara Menjalankan Secara Lokal

1. **Buat dan aktifkan virtual environment (disarankan):**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate   # macOS / Linux
   # .venv\Scripts\activate    # Windows
   ```

2. **Install dependensi:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Konfigurasi MongoDB Atlas:**
   Salin `.streamlit/secrets.toml.example` menjadi `.streamlit/secrets.toml`:
   ```bash
   cp .streamlit/secrets.toml.example .streamlit/secrets.toml
   ```
   Lalu isi `MONGO_URI` dengan connection string MongoDB Atlas Anda.
   *(Catatan: Jika `secrets.toml` belum diset, Anda tetap bisa memasukkan `MONGO_URI` secara manual di sidebar aplikasi.)*
   Pastikan pada **Network Access** di MongoDB Atlas sudah mengizinkan IP Anda (atau `0.0.0.0/0` untuk akses publik Streamlit Cloud).

4. **Jalankan aplikasi Streamlit:**
   ```bash
   streamlit run app.py
   ```

---

## Cara Deploy ke Streamlit Community Cloud

1. Push seluruh kode project ini ke repositori GitHub (pastikan `.streamlit/secrets.toml` tidak ikut ter-push karena sudah ada di `.gitignore`).
2. Buka [Streamlit Community Cloud](https://share.streamlit.io/) dan login dengan akun GitHub Anda.
3. Klik **New app**, pilih repositori, branch (`main`), dan set **Main file path** ke `app.py`.
4. Buka menu **Advanced settings...** -> **Secrets**, lalu tempel konfigurasi berikut:
   ```toml
   MONGO_URI = "mongodb+srv://<username>:<password>@<cluster-url>/?retryWrites=true&w=majority"
   ```
5. Pastikan di dashboard MongoDB Atlas bagian **Network Access**, IP `0.0.0.0/0` sudah diizinkan agar server Streamlit Community Cloud dapat terhubung ke database.
6. Klik **Deploy!** dan tunggu proses instalasi paket selesai.
