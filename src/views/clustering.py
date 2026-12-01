"""Halaman Menu 3: Clustering (KMeans + PCA 2D)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

from src.ml_models import (
    CLUSTERING_DATASETS,
    compute_elbow_curve,
    load_clustering_dataset,
    run_kmeans_clustering,
)
from src.views.components import render_dataset_overview


def render_clustering_page() -> None:
    """Merender halaman Clustering KMeans dengan evaluasi dan visualisasi PCA 2D."""
    st.header("Menu 3: Clustering (KMeans & PCA)")
    st.write(
        "Pengelompokan data numerik tanpa label menggunakan **K-Means Clustering** "
        "(didahului standarisasi `StandardScaler`) dan reduksi dimensi **PCA 2D**."
    )

    col_ds, col_k = st.columns([1.2, 1.5])
    with col_ds:
        dataset_name = st.selectbox(
            "Pilih Dataset Numerik",
            options=list(CLUSTERING_DATASETS.keys()),
            index=0,
        )
    with col_k:
        n_clusters = st.slider(
            "Jumlah Cluster (k)",
            min_value=2,
            max_value=8,
            value=3,
            step=1,
        )

    df, feature_cols = load_clustering_dataset(dataset_name)
    render_dataset_overview(df, title=f"Dataset Clustering: {dataset_name}")

    result = run_kmeans_clustering(
        df=df,
        feature_cols=feature_cols,
        n_clusters=n_clusters,
    )

    st.subheader("Metrik Evaluasi Clustering")
    m1, m2, m3 = st.columns(3)
    m1.metric("Silhouette Score", f"{result.silhouette:.4f}")
    m2.metric("Inertia (SSE)", f"{result.inertia:.2f}")
    var_total = float(result.explained_variance.sum() * 100)
    m3.metric("Total Variansi PCA (2D)", f"{var_total:.2f}%")

    col_pca, col_elbow = st.columns([1.3, 1])
    with col_pca:
        fig_pca, ax_pca = plt.subplots(figsize=(7.2, 5.2))
        pca_df = pd.DataFrame(
            {
                "PC1": result.pca_points[:, 0],
                "PC2": result.pca_points[:, 1],
                "Cluster": [f"Cluster {c}" for c in result.labels],
            }
        )
        palette = sns.color_palette("tab10", n_colors=n_clusters)
        sns.scatterplot(
            data=pca_df,
            x="PC1",
            y="PC2",
            hue="Cluster",
            palette=palette,
            s=70,
            alpha=0.85,
            edgecolor="white",
            ax=ax_pca,
        )

        # Plot titik centroid hasil proyeksi PCA
        ax_pca.scatter(
            result.pca_centroids[:, 0],
            result.pca_centroids[:, 1],
            s=260,
            c="black",
            marker="*",
            label="Centroid Cluster",
            zorder=5,
        )
        for idx, (cx, cy) in enumerate(result.pca_centroids):
            ax_pca.annotate(
                f"C{idx}",
                (cx, cy),
                textcoords="offset points",
                xytext=(8, 6),
                fontsize=9,
                fontweight="bold",
                color="black",
            )

        pc1_pct = result.explained_variance[0] * 100
        pc2_pct = result.explained_variance[1] * 100
        ax_pca.set_xlabel(f"Principal Component 1 ({pc1_pct:.1f}% variansi)")
        ax_pca.set_ylabel(f"Principal Component 2 ({pc2_pct:.1f}% variansi)")
        ax_pca.set_title(f"Visualisasi Cluster KMeans (k={n_clusters}) dalam Ruang PCA 2D")
        ax_pca.legend(loc="best", frameon=True)
        ax_pca.grid(alpha=0.25)
        fig_pca.tight_layout()
        st.pyplot(fig_pca)
        plt.close(fig_pca)

    with col_elbow:
        elbow_df = compute_elbow_curve(df=df, feature_cols=feature_cols, k_min=2, k_max=8)
        fig_el, ax_el = plt.subplots(figsize=(5.8, 5.2))
        ax_el2 = ax_el.twinx()

        line1 = ax_el.plot(
            elbow_df["k"],
            elbow_df["Inertia"],
            marker="o",
            color="#1f77b4",
            linewidth=2,
            label="Inertia",
        )
        line2 = ax_el2.plot(
            elbow_df["k"],
            elbow_df["Silhouette Score"],
            marker="s",
            linestyle="--",
            color="#ff7f0e",
            linewidth=2,
            label="Silhouette Score",
        )
        ax_el.axvline(n_clusters, color="#d62728", linestyle=":", linewidth=1.8, label=f"k dipilih = {n_clusters}")

        ax_el.set_xlabel("Jumlah Cluster (k)")
        ax_el.set_ylabel("Inertia", color="#1f77b4")
        ax_el2.set_ylabel("Silhouette Score", color="#ff7f0e")
        ax_el.set_title("Evaluasi Elbow & Silhouette (k = 2..8)")
        ax_el.grid(alpha=0.25)

        lines = line1 + line2
        labels_legend = [l.get_label() for l in lines]
        ax_el.legend(lines, labels_legend, loc="upper right")
        fig_el.tight_layout()
        st.pyplot(fig_el)
        plt.close(fig_el)

    st.subheader("Profil & Rata-Rata Fitur Tiap Cluster")
    st.dataframe(result.cluster_summary_df, use_container_width=True)
