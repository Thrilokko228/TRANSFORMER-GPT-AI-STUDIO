"""Small persistent, user-scoped cosine vector index backed by SQLite.

This educational store avoids native extensions and large model downloads. It is
appropriate for small learning collections, not high-volume production search.
"""
import json
import sqlite3
from pathlib import Path
from typing import Sequence

import numpy as np


def _validated_vector(vector: Sequence[float]) -> np.ndarray:
    values = np.asarray(vector, dtype=np.float64)
    if values.ndim != 1 or not 2 <= values.size <= 768:
        raise ValueError("Embedding vectors must contain 2-768 numeric values.")
    if not np.all(np.isfinite(values)):
        raise ValueError("Embedding vectors must contain only finite values.")
    if float(np.linalg.norm(values)) == 0.0:
        raise ValueError("Embedding vectors cannot be all zeros.")
    return values


def _connect(database_path: str | Path):
    connection = sqlite3.connect(str(database_path), timeout=5)
    connection.execute("""
        CREATE TABLE IF NOT EXISTS vector_documents (
            user_id TEXT NOT NULL,
            document_id TEXT NOT NULL,
            text TEXT NOT NULL,
            vector_json TEXT NOT NULL,
            metadata_json TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (user_id, document_id)
        )
    """)
    connection.commit()
    return connection


def upsert_document(database_path: str | Path, user_id: str, document_id: str,
                    text: str, vector: Sequence[float], metadata: dict | None = None) -> dict:
    if not isinstance(user_id, str) or not user_id or len(user_id) > 128:
        raise ValueError("A valid owner ID is required.")
    if not isinstance(document_id, str) or not document_id.strip() or len(document_id) > 120:
        raise ValueError("Document ID must contain 1-120 characters.")
    if not isinstance(text, str) or not text.strip() or len(text) > 12000:
        raise ValueError("Document text must contain 1-12000 characters.")
    values = _validated_vector(vector)
    if metadata is None:
        metadata = {}
    if not isinstance(metadata, dict) or len(json.dumps(metadata, ensure_ascii=False)) > 4000:
        raise ValueError("Metadata must be an object no larger than 4000 characters.")
    connection = _connect(database_path)
    try:
        connection.execute("""
            INSERT INTO vector_documents (user_id, document_id, text, vector_json, metadata_json)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(user_id, document_id) DO UPDATE SET
                text=excluded.text, vector_json=excluded.vector_json,
                metadata_json=excluded.metadata_json, updated_at=CURRENT_TIMESTAMP
        """, (user_id, document_id, text, json.dumps(values.tolist()), json.dumps(metadata, ensure_ascii=False)))
        connection.commit()
        count = connection.execute(
            "SELECT COUNT(*) FROM vector_documents WHERE user_id = ?", (user_id,)
        ).fetchone()[0]
        return {"document_id": document_id, "stored": True, "user_document_count": count}
    finally:
        connection.close()


def search_documents(database_path: str | Path, user_id: str,
                     query_vector: Sequence[float], top_k: int = 5) -> dict:
    if not isinstance(user_id, str) or not user_id:
        raise ValueError("A valid owner ID is required.")
    if not 1 <= top_k <= 10:
        raise ValueError("top_k must be between 1 and 10.")
    query = _validated_vector(query_vector)
    connection = _connect(database_path)
    try:
        rows = connection.execute(
            "SELECT document_id, text, vector_json, metadata_json FROM vector_documents WHERE user_id = ?",
            (user_id,),
        ).fetchall()
    finally:
        connection.close()
    ranked = []
    for document_id, text, vector_json, metadata_json in rows:
        vector = _validated_vector(json.loads(vector_json))
        if vector.size != query.size:
            continue
        score = float(np.dot(query, vector) / (np.linalg.norm(query) * np.linalg.norm(vector)))
        ranked.append({
            "document_id": document_id,
            "text": text,
            "metadata": json.loads(metadata_json),
            "score": round(score, 6),
        })
    ranked.sort(key=lambda item: (-item["score"], item["document_id"]))
    return {
        "results": ranked[:top_k],
        "matched_count": len(ranked),
        "stored_count": len(rows),
        "metric": "cosine_similarity",
        "note": "SQLite exact scan for small educational collections; not FAISS/Chroma and not optimized for large datasets.",
    }


def delete_document(database_path: str | Path, user_id: str, document_id: str) -> dict:
    connection = _connect(database_path)
    try:
        cursor = connection.execute(
            "DELETE FROM vector_documents WHERE user_id = ? AND document_id = ?",
            (user_id, document_id),
        )
        connection.commit()
        return {"document_id": document_id, "deleted": cursor.rowcount > 0}
    finally:
        connection.close()
