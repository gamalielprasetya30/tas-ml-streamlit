"""Modul koneksi dan operasi CRUD MongoDB Atlas menggunakan pymongo."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from pymongo import DESCENDING, MongoClient
from pymongo.database import Database
from pymongo.errors import PyMongoError

from src.config import (
    COLLECTION_CUSTOM_DATASETS,
    COLLECTION_PUBLIC_COMMENTS,
    IRIS_FEATURE_COLUMNS,
    IRIS_TARGET_NAMES,
    MONGO_DB_NAME,
)


def create_mongo_client(uri: str, timeout_ms: int = 5000) -> MongoClient:
    """Membuat instance MongoClient dengan timeout koneksi yang aman."""
    cleaned_uri = uri.strip()
    if not cleaned_uri:
        raise ValueError("MONGO_URI tidak boleh kosong.")
    return MongoClient(cleaned_uri, serverSelectionTimeoutMS=timeout_ms)


def test_connection(uri: str, timeout_ms: int = 5000) -> tuple[bool, str]:
    """Menguji koneksi ke MongoDB Atlas dengan perintah ping."""
    if not uri or not uri.strip():
        return False, "MONGO_URI belum dikonfigurasi."
    client: MongoClient | None = None
    try:
        client = create_mongo_client(uri, timeout_ms=timeout_ms)
        client.admin.command("ping")
        return True, f"Terhubung ke database `{MONGO_DB_NAME}`."
    except PyMongoError as exc:
        return False, f"Gagal terhubung ke MongoDB: {exc}"
    except Exception as exc:
        return False, f"Konfigurasi URI tidak valid: {exc}"
    finally:
        if client is not None:
            client.close()


def _get_database(client: MongoClient) -> Database:
    """Mengembalikan objek database utama aplikasi."""
    return client[MONGO_DB_NAME]


def insert_custom_iris_record(
    client: MongoClient,
    features: dict[str, float],
    target_index: int,
    contributor: str = "",
) -> str:
    """Menyimpan satu baris data Iris baru ke collection `datasets_custom`."""
    if target_index not in (0, 1, 2):
        raise ValueError("Target kelas Iris harus bernilai 0, 1, atau 2.")

    for col in IRIS_FEATURE_COLUMNS:
        if col not in features:
            raise ValueError(f"Fitur wajib '{col}' tidak ditemukan.")

    document: dict[str, Any] = {
        "dataset": "iris",
        "features": {col: float(features[col]) for col in IRIS_FEATURE_COLUMNS},
        "target": int(target_index),
        "target_name": IRIS_TARGET_NAMES[target_index],
        "contributor": contributor.strip() or "Anonim",
        "created_at": datetime.now(timezone.utc),
    }

    db = _get_database(client)
    result = db[COLLECTION_CUSTOM_DATASETS].insert_one(document)
    return str(result.inserted_id)


def fetch_custom_iris_records(client: MongoClient) -> list[dict[str, Any]]:
    """Mengambil seluruh data Iris tambahan dari collection `datasets_custom`."""
    db = _get_database(client)
    cursor = (
        db[COLLECTION_CUSTOM_DATASETS]
        .find({"dataset": "iris"})
        .sort("created_at", DESCENDING)
    )
    records: list[dict[str, Any]] = []
    for doc in cursor:
        features = doc.get("features", {})
        row: dict[str, Any] = {
            "_id": str(doc.get("_id", "")),
            "contributor": doc.get("contributor", "Anonim"),
            "created_at": doc.get("created_at"),
            "target": int(doc.get("target", 0)),
            "target_name": doc.get("target_name", IRIS_TARGET_NAMES[0]),
        }
        for col in IRIS_FEATURE_COLUMNS:
            row[col] = float(features.get(col, 0.0))
        records.append(row)
    return records


def delete_custom_iris_record(client: MongoClient, record_id: str) -> bool:
    """Menghapus satu data custom berdasarkan ObjectId string (opsional untuk manajemen)."""
    from bson import ObjectId

    db = _get_database(client)
    result = db[COLLECTION_CUSTOM_DATASETS].delete_one({"_id": ObjectId(record_id)})
    return result.deleted_count > 0


def insert_public_comment(
    client: MongoClient,
    name: str,
    comment: str,
    rating: int,
    affiliation: str = "",
) -> str:
    """Memvalidasi dan menyimpan komentar pengunjung ke collection `public_comments`."""
    clean_name = name.strip()
    clean_comment = comment.strip()
    clean_affiliation = affiliation.strip()

    if not clean_name:
        raise ValueError("Nama pengunjung tidak boleh kosong.")
    if not clean_comment:
        raise ValueError("Isi komentar tidak boleh kosong.")
    if not 1 <= int(rating) <= 5:
        raise ValueError("Rating harus berada pada rentang 1 sampai 5.")

    document = {
        "name": clean_name,
        "affiliation": clean_affiliation or "-",
        "rating": int(rating),
        "comment": clean_comment,
        "created_at": datetime.now(timezone.utc),
    }

    db = _get_database(client)
    result = db[COLLECTION_PUBLIC_COMMENTS].insert_one(document)
    return str(result.inserted_id)


def fetch_public_comments(client: MongoClient) -> list[dict[str, Any]]:
    """Mengambil seluruh komentar publik dari MongoDB, diurutkan dari yang terbaru."""
    db = _get_database(client)
    cursor = db[COLLECTION_PUBLIC_COMMENTS].find().sort("created_at", DESCENDING)
    comments: list[dict[str, Any]] = []
    for doc in cursor:
        comments.append(
            {
                "_id": str(doc.get("_id", "")),
                "name": doc.get("name", "Anonim"),
                "affiliation": doc.get("affiliation", "-"),
                "rating": int(doc.get("rating", 5)),
                "comment": doc.get("comment", ""),
                "created_at": doc.get("created_at"),
            }
        )
    return comments
