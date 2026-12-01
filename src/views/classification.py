"""Halaman Menu 2: Klasifikasi (Classification)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.ml_models import (
    CLASSIFICATION_ALGORITHMS,
    CLASSIFICATION_DATASETS,
    load_classification_dataset,
    train_classification_model,
)
from src.views.components import (
    render_confusion_matrix_figure,
    render_dataset_overview,
)


def render_classification_page() -> None:
    """Merender halaman Klasifikasi lengkap dengan pilihan algoritma, metrik, dan prediksi."""
    st.header("Menu 2: Klasifikasi (Classification)")
    st.write(
        "Bandingkan performa algoritma klasifikasi pada dataset standar `scikit-learn` "
        "beserta metrik evaluasi dan prediksi probabilitas kelas secara real-time."
    )

    col_ds, col_alg, col_split = st.columns([1.2, 1.3, 1])
    with col_ds:
        dataset_name = st.selectbox(
            "Pilih Dataset Klasifikasi",
            options=list(CLASSIFICATION_DATASETS.keys()),
            index=0,
        )
    with col_alg:
        algorithm_name = st.selectbox(
            "Pilih Algoritma Klasifikasi",
            options=CLASSIFICATION_ALGORITHMS,
            index=0,
        )
    with col_split:
        test_size = st.slider(
            "Proporsi Data Uji",
            min_value=0.10,
            max_value=0.50,
            value=0.20,
            step=0.05,
            key="clf_test_size",
        )

    df, feature_cols, target_names = load_classification_dataset(dataset_name)
    render_dataset_overview(df, title=f"Dataset {dataset_name}")

    result = train_classification_model(
        df=df,
        feature_cols=feature_cols,
        target_names=target_names,
        algorithm_name=algorithm_name,
        test_size=test_size,
    )

    st.subheader(f"Evaluasi Model: {algorithm_name}")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", f"{result.accuracy * 100:.2f}%")
    m2.metric("Precision (Weighted)", f"{result.precision * 100:.2f}%")
    m3.metric("Recall (Weighted)", f"{result.recall * 100:.2f}%")
    m4.metric("F1-Score (Weighted)", f"{result.f1 * 100:.2f}%")

    col_cm, col_rep = st.columns([1, 1.1])
    with col_cm:
        fig = render_confusion_matrix_figure(
            result.conf_matrix,
            result.target_names,
            title=f"Confusion Matrix ({algorithm_name})",
        )
        st.pyplot(fig)
        plt.close(fig)

    with col_rep:
        st.markdown("**Classification Report**")
        st.dataframe(result.report_df.round(4), use_container_width=True)

    st.subheader("Simulasi Prediksi Kelas Real-Time")
    with st.form("classification_predict_form"):
        st.write("Atur nilai fitur menggunakan slider di bawah untuk memprediksi kelas dan probabilitasnya:")
        input_values: dict[str, float] = {}
        cols = st.columns(min(3, len(feature_cols)))
        for idx, feat in enumerate(feature_cols):
            min_v = float(df[feat].min())
            max_v = float(df[feat].max())
            mean_v = float(df[feat].mean())
            step_v = round((max_v - min_v) / 100.0, 4) or 0.01
            with cols[idx % len(cols)]:
                input_values[feat] = st.slider(
                    label=feat,
                    min_value=round(min_v, 3),
                    max_value=round(max_v, 3),
                    value=round(mean_v, 3),
                    step=step_v,
                )

        submitted = st.form_submit_button("Prediksi Kelas", type="primary")
        if submitted:
            sample_df = pd.DataFrame([input_values])[feature_cols]
            pred_idx = int(result.model.predict(sample_df)[0])
            pred_label = target_names[pred_idx]
            probabilities = result.model.predict_proba(sample_df)[0]

            st.success(f"Hasil Prediksi Kelas: **{pred_label}**")

            prob_df = pd.DataFrame(
                {
                    "Kelas": target_names,
                    "Probabilitas (%)": [round(float(p) * 100, 2) for p in probabilities],
                }
            )
            c_prob_tbl, c_prob_chart = st.columns([1, 1.2])
            with c_prob_tbl:
                st.dataframe(prob_df, use_container_width=True, hide_index=True)
            with c_prob_chart:
                st.bar_chart(prob_df.set_index("Kelas"))
