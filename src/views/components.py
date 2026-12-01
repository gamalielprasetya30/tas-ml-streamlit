"""Komponen UI bersama untuk Dashboard Machine Learning."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from src.config import APP_SUBTITLE, APP_TITLE, STUDENT_INFO

WIB_TZ = timezone(timedelta(hours=7))


def render_app_header() -> None:
    """Menampilkan judul utama aplikasi dan ringkasan identitas pembuat."""
    st.title(APP_TITLE)
    st.caption(
        f"{APP_SUBTITLE} • **{STUDENT_INFO['nama']}** (`{STUDENT_INFO['nim']}`) "
        f"• {STUDENT_INFO['mata_kuliah']} — {STUDENT_INFO['dosen']}"
    )
    st.divider()


def render_dataset_overview(df: pd.DataFrame, title: str = "Eksplorasi Data") -> None:
    """Menampilkan dimensi dataset, 5 baris pertama, dan statistik deskriptif."""
    with st.expander(f"{title} ({df.shape[0]} baris × {df.shape[1]} kolom)", expanded=True):
        tab_preview, tab_stats = st.tabs(["Preview Data (5 Baris Pertama)", "Statistik Deskriptif"])
        with tab_preview:
            st.dataframe(df.head(5), use_container_width=True)
        with tab_stats:
            st.dataframe(df.describe().round(4), use_container_width=True)


def render_confusion_matrix_figure(
    conf_matrix: np.ndarray,
    target_names: list[str],
    title: str = "Confusion Matrix",
) -> plt.Figure:
    """Membuat figure heatmap Confusion Matrix dengan Seaborn."""
    fig, ax = plt.subplots(figsize=(6, 4.5))
    sns.heatmap(
        conf_matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=target_names,
        yticklabels=target_names,
        ax=ax,
    )
    ax.set_xlabel("Prediksi Model")
    ax.set_ylabel("Label Aktual")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def format_wib_timestamp(dt_value: datetime | None) -> str:
    """Memformat datetime UTC menjadi string waktu lokal WIB."""
    if dt_value is None:
        return "-"
    if dt_value.tzinfo is None:
        dt_value = dt_value.replace(tzinfo=timezone.utc)
    local_dt = dt_value.astimezone(WIB_TZ)
    return local_dt.strftime("%d %b %Y, %H:%M WIB")


def render_mongo_warning() -> None:
    """Menampilkan pesan panduan jika koneksi MongoDB belum aktif."""
    st.warning(
        "Koneksi MongoDB belum aktif. Silakan konfigurasi `MONGO_URI` pada "
        "`.streamlit/secrets.toml` atau masukkan connection string MongoDB Atlas "
        "secara manual pada panel **Pengaturan MongoDB** di sidebar."
    )
