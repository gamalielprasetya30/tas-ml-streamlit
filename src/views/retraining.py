"""Halaman Menu 4: Tambah Dataset ke MongoDB & Retraining Model."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
from pymongo import MongoClient
from pymongo.errors import PyMongoError
import streamlit as st

from src.config import IRIS_FEATURE_COLUMNS, IRIS_TARGET_NAMES
from src.database import fetch_custom_iris_records, insert_custom_iris_record
from src.ml_models import CLASSIFICATION_ALGORITHMS, compare_iris_retraining
from src.views.components import (
    format_wib_timestamp,
    render_confusion_matrix_figure,
    render_mongo_warning,
)


def _render_comparison_section(
    custom_records: list[dict],
    algorithm_name: str,
    test_size: float,
) -> None:
    """Melatih model sebelum vs sesudah retraining dan menampilkan perbandingannya."""
    comparison = compare_iris_retraining(
        custom_records=custom_records,
        algorithm_name=algorithm_name,
        test_size=test_size,
    )

    st.subheader("Perbandingan Performa Model (Sebelum vs Sesudah Retraining)")
    c_info1, c_info2, c_info3 = st.columns(3)
    c_info1.metric("Data Awal (Iris Bawaan)", f"{comparison.base_count} baris")
    c_info2.metric("Data Tambahan (MongoDB)", f"{comparison.custom_count} baris")
    c_info3.metric("Total Dataset Gabungan", f"{comparison.total_count} baris")

    base = comparison.baseline
    ret = comparison.retrained

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Accuracy (Sesudah)",
        f"{ret.accuracy * 100:.2f}%",
        delta=f"{(ret.accuracy - base.accuracy) * 100:+.2f}%",
    )
    m2.metric(
        "Precision (Sesudah)",
        f"{ret.precision * 100:.2f}%",
        delta=f"{(ret.precision - base.precision) * 100:+.2f}%",
    )
    m3.metric(
        "Recall (Sesudah)",
        f"{ret.recall * 100:.2f}%",
        delta=f"{(ret.recall - base.recall) * 100:+.2f}%",
    )
    m4.metric(
        "F1-Score (Sesudah)",
        f"{ret.f1 * 100:.2f}%",
        delta=f"{(ret.f1 - base.f1) * 100:+.2f}%",
    )

    comp_df = pd.DataFrame(
        [
            {
                "Tahap Model": "Sebelum Retraining (Dataset Awal)",
                "Jumlah Data": comparison.base_count,
                "Data Latih / Uji": f"{len(base.X_train)} / {len(base.X_test)}",
                "Accuracy (%)": round(base.accuracy * 100, 2),
                "Precision (%)": round(base.precision * 100, 2),
                "Recall (%)": round(base.recall * 100, 2),
                "F1-Score (%)": round(base.f1 * 100, 2),
            },
            {
                "Tahap Model": "Sesudah Retraining (Dataset Gabungan)",
                "Jumlah Data": comparison.total_count,
                "Data Latih / Uji": f"{len(ret.X_train)} / {len(ret.X_test)}",
                "Accuracy (%)": round(ret.accuracy * 100, 2),
                "Precision (%)": round(ret.precision * 100, 2),
                "Recall (%)": round(ret.recall * 100, 2),
                "F1-Score (%)": round(ret.f1 * 100, 2),
            },
        ]
    )
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    col_cm1, col_cm2 = st.columns(2)
    with col_cm1:
        fig_base = render_confusion_matrix_figure(
            base.conf_matrix,
            IRIS_TARGET_NAMES,
            title="Confusion Matrix Sebelum Retraining",
        )
        st.pyplot(fig_base)
        plt.close(fig_base)

    with col_cm2:
        fig_ret = render_confusion_matrix_figure(
            ret.conf_matrix,
            IRIS_TARGET_NAMES,
            title="Confusion Matrix Sesudah Retraining",
        )
        st.pyplot(fig_ret)
        plt.close(fig_ret)


def render_retraining_page(mongo_client: MongoClient | None) -> None:
    """Merender halaman tambah data ke MongoDB dan retraining model Iris."""
    st.header("Menu 4: Tambah Dataset ke MongoDB & Retraining Model")
    st.write(
        "Studi kasus **Klasifikasi Bunga Iris (`load_iris`)**. Data baru yang Anda tambahkan "
        "akan disimpan ke collection `datasets_custom` di MongoDB, lalu digabungkan dengan "
        "dataset awal (`pandas.concat`) untuk melatih ulang model secara otomatis."
    )

    if mongo_client is None:
        render_mongo_warning()
        return

    col_alg, col_split = st.columns([1.3, 1])
    with col_alg:
        algorithm_name = st.selectbox(
            "Algoritma Retraining",
            options=CLASSIFICATION_ALGORITHMS,
            index=0,
            key="retrain_alg",
        )
    with col_split:
        test_size = st.slider(
            "Proporsi Data Uji",
            min_value=0.10,
            max_value=0.40,
            value=0.20,
            step=0.05,
            key="retrain_test_size",
        )

    st.subheader("Tambah Data Baru (Studi Kasus Iris)")
    with st.form("add_iris_data_form", clear_on_submit=True):
        c1, c2 = st.columns(2)
        with c1:
            sepal_length = st.number_input(
                "sepal length (cm)", min_value=0.1, max_value=15.0, value=5.8, step=0.1
            )
            sepal_width = st.number_input(
                "sepal width (cm)", min_value=0.1, max_value=10.0, value=3.0, step=0.1
            )
        with c2:
            petal_length = st.number_input(
                "petal length (cm)", min_value=0.1, max_value=15.0, value=4.3, step=0.1
            )
            petal_width = st.number_input(
                "petal width (cm)", min_value=0.1, max_value=10.0, value=1.3, step=0.1
            )

        c3, c4 = st.columns(2)
        with c3:
            target_label = st.selectbox(
                "Label Kelas Target",
                options=IRIS_TARGET_NAMES,
                index=1,
            )
        with c4:
            contributor = st.text_input(
                "Nama Penginput (Opsional)",
                placeholder="Misal: Gamaliel / Asisten Lab",
            )

        submitted = st.form_submit_button("Simpan ke MongoDB & Retrain", type="primary")

    if submitted:
        features = {
            IRIS_FEATURE_COLUMNS[0]: sepal_length,
            IRIS_FEATURE_COLUMNS[1]: sepal_width,
            IRIS_FEATURE_COLUMNS[2]: petal_length,
            IRIS_FEATURE_COLUMNS[3]: petal_width,
        }
        target_index = IRIS_TARGET_NAMES.index(target_label)
        try:
            inserted_id = insert_custom_iris_record(
                client=mongo_client,
                features=features,
                target_index=target_index,
                contributor=contributor,
            )
            st.success(
                f"Data kelas **{target_label}** berhasil disimpan ke MongoDB "
                f"(ID: `{inserted_id}`) dan model telah dilatih ulang!"
            )
        except PyMongoError as exc:
            st.error(f"Gagal menyimpan data ke MongoDB: {exc}")
        except ValueError as exc:
            st.error(str(exc))

    try:
        custom_records = fetch_custom_iris_records(mongo_client)
    except PyMongoError as exc:
        st.error(f"Gagal mengambil riwayat dataset dari MongoDB: {exc}")
        return

    _render_comparison_section(
        custom_records=custom_records,
        algorithm_name=algorithm_name,
        test_size=test_size,
    )

    st.subheader("Riwayat Data Tambahan di MongoDB (`datasets_custom`)")
    if not custom_records:
        st.info(
            "Belum ada data tambahan di collection `datasets_custom`. "
            "Silakan tambahkan data baru melalui form di atas."
        )
        return

    history_rows = []
    for idx, rec in enumerate(custom_records, start=1):
        history_rows.append(
            {
                "No": idx,
                "sepal length (cm)": rec["sepal length (cm)"],
                "sepal width (cm)": rec["sepal width (cm)"],
                "petal length (cm)": rec["petal length (cm)"],
                "petal width (cm)": rec["petal width (cm)"],
                "Target Kelas": rec["target_name"],
                "Penginput": rec["contributor"],
                "Waktu Simpan": format_wib_timestamp(rec["created_at"]),
            }
        )
    st.dataframe(pd.DataFrame(history_rows), use_container_width=True, hide_index=True)
