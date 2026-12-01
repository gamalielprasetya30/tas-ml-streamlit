"""Konfigurasi dan konstanta aplikasi Dashboard Machine Learning."""

APP_TITLE = "Dashboard Machine Learning - Tes Akhir Semester"
APP_SUBTITLE = "Integrasi Scikit-Learn & MongoDB Atlas dengan Streamlit"

STUDENT_INFO = {
    "nama": "Gamaliel Prasetya Adi",
    "nim": "682021055",
    "mata_kuliah": "Data Science / Machine Learning",
    "dosen": "Dr. Suryasatriya Trihandaru, M.Sc.nat - UKSW",
}

MONGO_DB_NAME = "tas_ml_682021055"
COLLECTION_CUSTOM_DATASETS = "datasets_custom"
COLLECTION_PUBLIC_COMMENTS = "public_comments"

MENU_OPTIONS = [
    "1. Regresi Linear (Linear Regression)",
    "2. Klasifikasi (Classification)",
    "3. Clustering",
    "4. Tambah Dataset & Retraining Model",
    "5. Komentar Publik (Guestbook)",
]

DIABETES_FEATURE_DESCRIPTIONS = {
    "age": "Usia pasien (ternormalisasi)",
    "sex": "Jenis kelamin (ternormalisasi)",
    "bmi": "Indeks Massa Tubuh / BMI (ternormalisasi)",
    "bp": "Tekanan darah rata-rata (ternormalisasi)",
    "s1": "Total serum kolesterol / tc (ternormalisasi)",
    "s2": "Low-density lipoproteins / ldl (ternormalisasi)",
    "s3": "High-density lipoproteins / hdl (ternormalisasi)",
    "s4": "Total kolesterol / HDL (ternormalisasi)",
    "s5": "Log serum trigliserida / ltg (ternormalisasi)",
    "s6": "Kadar gula darah / glu (ternormalisasi)",
}

IRIS_FEATURE_COLUMNS = [
    "sepal length (cm)",
    "sepal width (cm)",
    "petal length (cm)",
    "petal width (cm)",
]

IRIS_TARGET_NAMES = ["setosa", "versicolor", "virginica"]
