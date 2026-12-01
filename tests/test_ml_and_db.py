"""Unit test untuk modul ML dan logika database MongoDB."""

from __future__ import annotations

from datetime import datetime, timezone
import sys
import types
import unittest


def _install_fake_pymongo() -> None:
    """Memasang modul pymongo tiruan jika pymongo belum terpasang di environment uji."""
    if "pymongo" in sys.modules:
        return

    pymongo_mod = types.ModuleType("pymongo")
    pymongo_mod.DESCENDING = -1

    class FakePyMongoError(Exception):
        pass

    class FakeInsertResult:
        def __init__(self, inserted_id: str) -> None:
            self.inserted_id = inserted_id

    class FakeDeleteResult:
        def __init__(self, deleted_count: int) -> None:
            self.deleted_count = deleted_count

    class FakeCursor:
        def __init__(self, docs: list[dict]) -> None:
            self._docs = list(docs)

        def sort(self, field: str, direction: int) -> "FakeCursor":
            reverse = direction == -1
            self._docs.sort(
                key=lambda d: d.get(field) or datetime.min.replace(tzinfo=timezone.utc),
                reverse=reverse,
            )
            return self

        def __iter__(self):
            return iter(self._docs)

    class FakeCollection:
        def __init__(self) -> None:
            self.docs: list[dict] = []

        def insert_one(self, doc: dict) -> FakeInsertResult:
            stored = dict(doc)
            stored.setdefault("_id", f"fake-id-{len(self.docs) + 1}")
            self.docs.append(stored)
            return FakeInsertResult(stored["_id"])

        def find(self, query: dict | None = None) -> FakeCursor:
            if not query:
                return FakeCursor(self.docs)
            filtered = [
                d for d in self.docs if all(d.get(k) == v for k, v in query.items())
            ]
            return FakeCursor(filtered)

        def delete_one(self, query: dict) -> FakeDeleteResult:
            for idx, doc in enumerate(self.docs):
                if str(doc.get("_id")) == str(query.get("_id")):
                    self.docs.pop(idx)
                    return FakeDeleteResult(1)
            return FakeDeleteResult(0)

    class FakeDatabase:
        def __init__(self) -> None:
            self._collections: dict[str, FakeCollection] = {}

        def __getitem__(self, name: str) -> FakeCollection:
            if name not in self._collections:
                self._collections[name] = FakeCollection()
            return self._collections[name]

    class FakeAdmin:
        @staticmethod
        def command(cmd: str) -> dict:
            return {"ok": 1.0, "cmd": cmd}

    class FakeMongoClient:
        def __init__(self, uri: str, serverSelectionTimeoutMS: int = 5000) -> None:
            self.uri = uri
            self.timeout = serverSelectionTimeoutMS
            self.admin = FakeAdmin()
            self._dbs: dict[str, FakeDatabase] = {}

        def __getitem__(self, name: str) -> FakeDatabase:
            if name not in self._dbs:
                self._dbs[name] = FakeDatabase()
            return self._dbs[name]

        def close(self) -> None:
            pass

    errors_mod = types.ModuleType("pymongo.errors")
    errors_mod.PyMongoError = FakePyMongoError

    pymongo_mod.MongoClient = FakeMongoClient
    pymongo_mod.errors = errors_mod

    sys.modules["pymongo"] = pymongo_mod
    sys.modules["pymongo.errors"] = errors_mod
    sys.modules["pymongo.database"] = types.ModuleType("pymongo.database")
    sys.modules["pymongo.database"].Database = FakeDatabase


_install_fake_pymongo()

from src.config import (  # noqa: E402
    COLLECTION_CUSTOM_DATASETS,
    COLLECTION_PUBLIC_COMMENTS,
    IRIS_FEATURE_COLUMNS,
    MONGO_DB_NAME,
)
from src.database import (  # noqa: E402
    create_mongo_client,
    fetch_custom_iris_records,
    fetch_public_comments,
    insert_custom_iris_record,
    insert_public_comment,
)
from src.ml_models import (  # noqa: E402
    CLASSIFICATION_ALGORITHMS,
    compare_iris_retraining,
    compute_elbow_curve,
    load_classification_dataset,
    load_clustering_dataset,
    load_regression_dataset,
    run_kmeans_clustering,
    train_classification_model,
    train_linear_regression,
)


class TestMachineLearningModels(unittest.TestCase):
    """Pengujian pipeline Regresi, Klasifikasi, Clustering, dan Retraining."""

    def test_linear_regression_pipeline(self) -> None:
        df, feature_cols, target_col = load_regression_dataset()
        result = train_linear_regression(df, feature_cols, target_col, test_size=0.2)
        self.assertGreater(result.r2, 0.0)
        self.assertGreater(result.mse, 0.0)
        self.assertAlmostEqual(result.rmse, result.mse ** 0.5, places=6)
        self.assertEqual(len(result.coef_df), len(feature_cols))

    def test_classification_algorithms(self) -> None:
        df, feature_cols, target_names = load_classification_dataset("Iris (3 Kelas)")
        for alg in CLASSIFICATION_ALGORITHMS:
            res = train_classification_model(df, feature_cols, target_names, alg)
            self.assertGreaterEqual(res.accuracy, 0.85)
            self.assertEqual(res.conf_matrix.shape, (3, 3))
            probs = res.model.predict_proba(res.X_test.iloc[:2])
            self.assertEqual(probs.shape, (2, 3))

    def test_clustering_kmeans_and_pca(self) -> None:
        df, feature_cols = load_clustering_dataset("Iris (4 Fitur Numerik)")
        res = run_kmeans_clustering(df, feature_cols, n_clusters=3)
        self.assertEqual(res.pca_points.shape, (len(df), 2))
        self.assertEqual(res.pca_centroids.shape, (3, 2))
        self.assertGreater(res.silhouette, 0.3)
        self.assertGreater(res.inertia, 0.0)

        elbow_df = compute_elbow_curve(df, feature_cols, k_min=2, k_max=8)
        self.assertEqual(len(elbow_df), 7)

    def test_retraining_merges_custom_records(self) -> None:
        custom_records = [
            {
                "sepal length (cm)": 5.1,
                "sepal width (cm)": 3.5,
                "petal length (cm)": 1.4,
                "petal width (cm)": 0.2,
                "target": 0,
                "target_name": "setosa",
            },
            {
                "sepal length (cm)": 6.5,
                "sepal width (cm)": 3.0,
                "petal length (cm)": 5.5,
                "petal width (cm)": 2.0,
                "target": 2,
                "target_name": "virginica",
            },
        ]
        comp = compare_iris_retraining(custom_records=custom_records)
        self.assertEqual(comp.base_count, 150)
        self.assertEqual(comp.custom_count, 2)
        self.assertEqual(comp.total_count, 152)
        self.assertEqual(len(comp.combined_df), 152)


class TestDatabaseOperations(unittest.TestCase):
    """Pengujian logika penyimpanan dan pembacaan MongoDB untuk 2 collection."""

    def setUp(self) -> None:
        self.client = create_mongo_client("mongodb+srv://test:test@example.mongodb.net/")

    def test_custom_iris_insert_and_fetch(self) -> None:
        features = {col: idx + 1.0 for idx, col in enumerate(IRIS_FEATURE_COLUMNS)}
        inserted_id = insert_custom_iris_record(
            self.client, features=features, target_index=1, contributor="Gamaliel"
        )
        self.assertTrue(inserted_id)

        records = fetch_custom_iris_records(self.client)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["target"], 1)
        self.assertEqual(records[0]["target_name"], "versicolor")
        self.assertEqual(records[0]["contributor"], "Gamaliel")
        self.assertEqual(
            len(self.client[MONGO_DB_NAME][COLLECTION_CUSTOM_DATASETS].docs), 1
        )

    def test_public_comments_validation_and_sorting(self) -> None:
        with self.assertRaises(ValueError):
            insert_public_comment(self.client, name="  ", comment="Bagus", rating=5)
        with self.assertRaises(ValueError):
            insert_public_comment(self.client, name="Budi", comment="   ", rating=5)

        insert_public_comment(
            self.client, name="Andi", comment="Komentar pertama", rating=4, affiliation="UKSW"
        )
        insert_public_comment(
            self.client, name="Siti", comment="Komentar kedua", rating=5, affiliation=""
        )

        comments = fetch_public_comments(self.client)
        self.assertEqual(len(comments), 2)
        self.assertEqual(comments[0]["name"], "Siti")
        self.assertEqual(comments[0]["affiliation"], "-")
        self.assertEqual(comments[1]["name"], "Andi")
        self.assertEqual(
            len(self.client[MONGO_DB_NAME][COLLECTION_PUBLIC_COMMENTS].docs), 2
        )


if __name__ == "__main__":
    unittest.main()
