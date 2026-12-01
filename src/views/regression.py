"""Halaman Menu 1: Regresi Linear (Linear Regression)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from src.config import DIABETES_FEATURE_DESCRIPTIONS
from src.ml_models import load_regression_dataset, train_linear_regression
from src.views.components import render_dataset_overview


def render_regression_page() -> None:
    """Merender halaman Regresi Linear lengkap dengan evaluasi dan form prediksi."""
    st.header("Menu 1: Regresi Linear (Linear Regression)")
    st.write(
        "Studi kasus prediksi progresi penyakit diabetes menggunakan dataset bawaan "
        "`scikit-learn` (`load_diabetes`, 442 sampel, 10 fitur numerik ternormalisasi)."
    )

    df, all_features, target_col = load_regression_dataset()
    render_dataset_overview(df, title="Dataset Diabetes (Regresi)")

    with st.expander("Keterangan Fitur Dataset Diabetes"):
        desc_df = pd.DataFrame(
            [
                {"Fitur": k, "Keterangan": v}
                for k, v in DIABETES_FEATURE_DESCRIPTIONS.items()
            ]
        )
        st.dataframe(desc_df, use_container_width=True, hide_index=True)

    st.subheader("Konfigurasi Model & Pembagian Data")
    col_cfg1, col_cfg2 = st.columns([2, 1])
    with col_cfg1:
        selected_features = st.multiselect(
            "Pilih Fitur Independen (X)",
            options=all_features,
            default=all_features,
            help="Pilih satu atau lebih fitur numerik sebagai input model regresi.",
        )
    with col_cfg2:
        test_size = st.slider(
            "Proporsi Data Uji (Test Split)",
            min_value=0.10,
            max_value=0.50,
            value=0.20,
            step=0.05,
        )

    if not selected_features:
        st.error("Silakan pilih minimal satu fitur (X) untuk melatih model Linear Regression.")
        return

    result = train_linear_regression(
        df=df,
        feature_cols=selected_features,
        target_col=target_col,
        test_size=test_size,
    )

    st.subheader("Evaluasi Performa Model")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("R² Score", f"{result.r2:.4f}")
    m2.metric("Mean Squared Error (MSE)", f"{result.mse:.2f}")
    m3.metric("Root MSE (RMSE)", f"{result.rmse:.2f}")
    m4.metric("Data Latih / Uji", f"{len(result.X_train)} / {len(result.X_test)}")

    col_plot, col_coef = st.columns([1.4, 1])
    with col_plot:
        fig, ax = plt.subplots(figsize=(7, 5))
        sns.scatterplot(
            x=result.y_test,
            y=result.y_pred,
            alpha=0.75,
            color="#1f77b4",
            edgecolor="white",
            s=65,
            label="Data Uji (Aktual vs Prediksi)",
            ax=ax,
        )

        min_val = float(min(result.y_test.min(), result.y_pred.min()))
        max_val = float(max(result.y_test.max(), result.y_pred.max()))
        ax.plot(
            [min_val, max_val],
            [min_val, max_val],
            linestyle="--",
            color="#d62728",
            linewidth=2,
            label="Garis Ideal (Aktual = Prediksi)",
        )

        # Garis tren regresi linear antara nilai aktual dan prediksi
        slope, intercept = np.polyfit(result.y_test, result.y_pred, 1)
        x_line = np.linspace(min_val, max_val, 100)
        ax.plot(
            x_line,
            slope * x_line + intercept,
            color="#2ca02c",
            linewidth=2,
            label=f"Garis Regresi Tren (y={slope:.2f}x+{intercept:.1f})",
        )

        ax.set_xlabel("Nilai Aktual (target)")
        ax.set_ylabel("Nilai Prediksi Model")
        ax.set_title("Scatter Plot Nilai Aktual vs Prediksi")
        ax.legend()
        ax.grid(alpha=0.25)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col_coef:
        st.markdown(f"**Intercept Model:** `{result.intercept:.4f}`")
        st.dataframe(
            result.coef_df[["Fitur", "Koefisien"]].round(4),
            use_container_width=True,
            hide_index=True,
        )

    st.subheader("Prediksi Langsung (Input Fitur)")
    with st.form("regression_prediction_form"):
        st.write("Masukkan nilai fitur numerik berikut untuk memprediksi skor progresi diabetes:")
        input_values: dict[str, float] = {}
        cols = st.columns(min(3, len(selected_features)))
        for idx, feat in enumerate(selected_features):
            col_min = float(df[feat].min())
            col_max = float(df[feat].max())
            col_mean = float(df[feat].mean())
            with cols[idx % len(cols)]:
                input_values[feat] = st.number_input(
                    label=feat,
                    min_value=round(col_min - 0.1, 4),
                    max_value=round(col_max + 0.1, 4),
                    value=round(col_mean, 4),
                    step=0.01,
                    format="%.4f",
                    help=DIABETES_FEATURE_DESCRIPTIONS.get(feat, ""),
                )

        submitted = st.form_submit_button("Prediksi Nilai Target", type="primary")
        if submitted:
            input_df = pd.DataFrame([input_values])[selected_features]
            predicted_value = float(result.model.predict(input_df)[0])
            st.success(
                f"Hasil Prediksi Progresi Diabetes (`target`): **{predicted_value:.2f}**"
            )
