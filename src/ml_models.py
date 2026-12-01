"""Modul pelatihan, evaluasi, dan retraining model Machine Learning."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.datasets import load_breast_cancer, load_diabetes, load_iris, load_wine
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.config import IRIS_FEATURE_COLUMNS, IRIS_TARGET_NAMES

CLASSIFICATION_DATASETS = {
    "Iris (3 Kelas)": load_iris,
    "Wine (3 Kelas)": load_wine,
    "Breast Cancer (2 Kelas)": load_breast_cancer,
}

CLASSIFICATION_ALGORITHMS = [
    "Random Forest Classifier",
    "Decision Tree Classifier",
    "Logistic Regression",
]

CLUSTERING_DATASETS = {
    "Wine (13 Fitur Numerik)": load_wine,
    "Iris (4 Fitur Numerik)": load_iris,
}


@dataclass
class RegressionResult:
    """Hasil pelatihan dan evaluasi model Regresi Linear."""

    model: LinearRegression
    feature_cols: list[str]
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    y_pred: np.ndarray
    r2: float
    mse: float
    rmse: float
    coef_df: pd.DataFrame
    intercept: float


@dataclass
class ClassificationResult:
    """Hasil pelatihan dan evaluasi model Klasifikasi."""

    model: Any
    algorithm_name: str
    feature_cols: list[str]
    target_names: list[str]
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    y_pred: np.ndarray
    accuracy: float
    precision: float
    recall: float
    f1: float
    conf_matrix: np.ndarray
    report_df: pd.DataFrame


@dataclass
class ClusteringResult:
    """Hasil clustering KMeans dan proyeksi PCA 2D."""

    kmeans: KMeans
    scaler: StandardScaler
    pca: PCA
    feature_cols: list[str]
    labels: np.ndarray
    pca_points: np.ndarray
    pca_centroids: np.ndarray
    silhouette: float
    inertia: float
    explained_variance: np.ndarray
    cluster_summary_df: pd.DataFrame


@dataclass
class RetrainingComparison:
    """Perbandingan performa model sebelum dan sesudah retraining dengan data MongoDB."""

    algorithm_name: str
    baseline: ClassificationResult
    retrained: ClassificationResult
    base_count: int
    custom_count: int
    total_count: int
    combined_df: pd.DataFrame


def load_regression_dataset() -> tuple[pd.DataFrame, list[str], str]:
    """Memuat dataset regresi Diabetes bawaan scikit-learn."""
    bunch = load_diabetes(as_frame=True)
    df = bunch.frame.copy()
    feature_cols = list(bunch.feature_names)
    return df, feature_cols, "target"


def train_linear_regression(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str = "target",
    test_size: float = 0.2,
    random_state: int = 42,
) -> RegressionResult:
    """Melatih model LinearRegression dan menghitung R², MSE, dan RMSE."""
    if not feature_cols:
        raise ValueError("Pilih minimal satu fitur (X) untuk melatih model.")

    X = df[feature_cols]
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    r2 = float(r2_score(y_test, y_pred))
    mse = float(mean_squared_error(y_test, y_pred))
    rmse = float(np.sqrt(mse))

    coef_df = pd.DataFrame(
        {
            "Fitur": feature_cols,
            "Koefisien": model.coef_,
            "Absolut Koefisien": np.abs(model.coef_),
        }
    ).sort_values("Absolut Koefisien", ascending=False)

    return RegressionResult(
        model=model,
        feature_cols=feature_cols,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        y_pred=y_pred,
        r2=r2,
        mse=mse,
        rmse=rmse,
        coef_df=coef_df,
        intercept=float(model.intercept_),
    )


def load_classification_dataset(
    dataset_name: str,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Memuat dataset klasifikasi dari scikit-learn."""
    loader = CLASSIFICATION_DATASETS.get(dataset_name)
    if loader is None:
        raise ValueError(f"Dataset '{dataset_name}' tidak dikenal.")

    bunch = loader(as_frame=True)
    df = bunch.frame.copy()
    feature_cols = list(bunch.feature_names)
    target_names = [str(name) for name in bunch.target_names]
    df["target_name"] = df["target"].map(lambda idx: target_names[int(idx)])
    return df, feature_cols, target_names


def _build_classifier(algorithm_name: str, random_state: int = 42) -> Any:
    """Membangun estimator klasifikasi sesuai pilihan pengguna."""
    if algorithm_name == "Random Forest Classifier":
        return RandomForestClassifier(n_estimators=100, random_state=random_state)
    if algorithm_name == "Decision Tree Classifier":
        return DecisionTreeClassifier(random_state=random_state)
    if algorithm_name == "Logistic Regression":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("classifier", LogisticRegression(max_iter=1000, random_state=random_state)),
            ]
        )
    raise ValueError(f"Algoritma '{algorithm_name}' tidak didukung.")


def train_classification_model(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_names: list[str],
    algorithm_name: str,
    test_size: float = 0.2,
    random_state: int = 42,
) -> ClassificationResult:
    """Melatih model klasifikasi dan menghitung metrik serta confusion matrix."""
    X = df[feature_cols]
    y = df["target"].astype(int)

    stratify_y = y if y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify_y
    )

    model = _build_classifier(algorithm_name, random_state=random_state)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    labels = list(range(len(target_names)))
    accuracy = float(accuracy_score(y_test, y_pred))
    precision = float(
        precision_score(y_test, y_pred, average="weighted", zero_division=0)
    )
    recall = float(recall_score(y_test, y_pred, average="weighted", zero_division=0))
    f1 = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
    conf_mat = confusion_matrix(y_test, y_pred, labels=labels)

    report_dict = classification_report(
        y_test,
        y_pred,
        labels=labels,
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )
    report_df = pd.DataFrame(report_dict).transpose()

    return ClassificationResult(
        model=model,
        algorithm_name=algorithm_name,
        feature_cols=feature_cols,
        target_names=target_names,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        y_pred=y_pred,
        accuracy=accuracy,
        precision=precision,
        recall=recall,
        f1=f1,
        conf_matrix=conf_mat,
        report_df=report_df,
    )


def load_clustering_dataset(dataset_name: str) -> tuple[pd.DataFrame, list[str]]:
    """Memuat fitur numerik dataset untuk clustering."""
    loader = CLUSTERING_DATASETS.get(dataset_name)
    if loader is None:
        raise ValueError(f"Dataset clustering '{dataset_name}' tidak dikenal.")
    bunch = loader(as_frame=True)
    feature_cols = list(bunch.feature_names)
    df = bunch.frame[feature_cols].copy()
    return df, feature_cols


def run_kmeans_clustering(
    df: pd.DataFrame,
    feature_cols: list[str],
    n_clusters: int,
    random_state: int = 42,
) -> ClusteringResult:
    """Menjalankan KMeans pada data terstandarisasi dan mereduksi ke 2D dengan PCA."""
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(df[feature_cols])

    kmeans = KMeans(n_clusters=n_clusters, n_init=10, random_state=random_state)
    labels = kmeans.fit_predict(scaled_data)

    pca = PCA(n_components=2, random_state=random_state)
    pca_points = pca.fit_transform(scaled_data)
    pca_centroids = pca.transform(kmeans.cluster_centers_)

    sil_score = float(silhouette_score(scaled_data, labels))
    inertia = float(kmeans.inertia_)

    clustered_df = df[feature_cols].copy()
    clustered_df["Cluster"] = labels
    cluster_counts = (
        clustered_df["Cluster"].value_counts().sort_index().rename("Jumlah Data")
    )
    cluster_means = clustered_df.groupby("Cluster")[feature_cols].mean().round(3)
    cluster_summary_df = pd.concat([cluster_counts, cluster_means], axis=1)

    return ClusteringResult(
        kmeans=kmeans,
        scaler=scaler,
        pca=pca,
        feature_cols=feature_cols,
        labels=labels,
        pca_points=pca_points,
        pca_centroids=pca_centroids,
        silhouette=sil_score,
        inertia=inertia,
        explained_variance=pca.explained_variance_ratio_,
        cluster_summary_df=cluster_summary_df,
    )


def compute_elbow_curve(
    df: pd.DataFrame,
    feature_cols: list[str],
    k_min: int = 2,
    k_max: int = 8,
    random_state: int = 42,
) -> pd.DataFrame:
    """Menghitung Inertia dan Silhouette Score untuk rentang k (Elbow Method)."""
    scaled_data = StandardScaler().fit_transform(df[feature_cols])
    rows = []
    for k in range(k_min, k_max + 1):
        model = KMeans(n_clusters=k, n_init=10, random_state=random_state)
        labels = model.fit_predict(scaled_data)
        rows.append(
            {
                "k": k,
                "Inertia": float(model.inertia_),
                "Silhouette Score": float(silhouette_score(scaled_data, labels)),
            }
        )
    return pd.DataFrame(rows)


def get_iris_base_dataframe() -> pd.DataFrame:
    """Mengembalikan dataset awal Iris untuk studi kasus retraining."""
    df, _, _ = load_classification_dataset("Iris (3 Kelas)")
    df["sumber"] = "Dataset Bawaan (Scikit-Learn)"
    return df


def merge_base_and_custom_iris(
    base_df: pd.DataFrame,
    custom_records: list[dict[str, Any]],
) -> pd.DataFrame:
    """Menggabungkan dataset Iris awal dengan data tambahan dari MongoDB."""
    if not custom_records:
        return base_df.copy()

    custom_rows = []
    for rec in custom_records:
        target_idx = int(rec["target"])
        row = {col: float(rec[col]) for col in IRIS_FEATURE_COLUMNS}
        row["target"] = target_idx
        row["target_name"] = rec.get("target_name", IRIS_TARGET_NAMES[target_idx])
        row["sumber"] = "MongoDB (datasets_custom)"
        custom_rows.append(row)

    custom_df = pd.DataFrame(custom_rows)
    combined_df = pd.concat([base_df, custom_df], ignore_index=True)
    return combined_df


def compare_iris_retraining(
    custom_records: list[dict[str, Any]],
    algorithm_name: str = "Random Forest Classifier",
    test_size: float = 0.2,
    random_state: int = 42,
) -> RetrainingComparison:
    """Melatih model baseline dan model retrained lalu mengembalikan perbandingannya."""
    base_df = get_iris_base_dataframe()
    combined_df = merge_base_and_custom_iris(base_df, custom_records)

    baseline_result = train_classification_model(
        df=base_df,
        feature_cols=IRIS_FEATURE_COLUMNS,
        target_names=IRIS_TARGET_NAMES,
        algorithm_name=algorithm_name,
        test_size=test_size,
        random_state=random_state,
    )

    retrained_result = train_classification_model(
        df=combined_df,
        feature_cols=IRIS_FEATURE_COLUMNS,
        target_names=IRIS_TARGET_NAMES,
        algorithm_name=algorithm_name,
        test_size=test_size,
        random_state=random_state,
    )

    return RetrainingComparison(
        algorithm_name=algorithm_name,
        baseline=baseline_result,
        retrained=retrained_result,
        base_count=len(base_df),
        custom_count=len(custom_records),
        total_count=len(combined_df),
        combined_df=combined_df,
    )
