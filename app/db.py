"""SQLite persistence layer for DocuMind documents and chunks."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from .retriever import IndexedChunk


class DocumentStore:
    """Stores ingested documents and text chunks in SQLite."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    collection TEXT NOT NULL DEFAULT 'general',
                    char_count INTEGER NOT NULL,
                    created_at TEXT NOT NULL DEFAULT (datetime('now'))
                );

                CREATE TABLE IF NOT EXISTS chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    document_id INTEGER NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    char_start INTEGER NOT NULL,
                    char_end INTEGER NOT NULL,
                    FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
                );
                """
            )

    def add_document(
        self,
        title: str,
        source_type: str,
        collection: str,
        char_count: int,
        chunks: list[tuple[int, str, int, int]],
    ) -> dict[str, Any]:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO documents (title, source_type, collection, char_count)
                VALUES (?, ?, ?, ?)
                """,
                (title, source_type, collection, char_count),
            )
            doc_id = int(cur.lastrowid)
            conn.executemany(
                """
                INSERT INTO chunks (document_id, chunk_index, content, char_start, char_end)
                VALUES (?, ?, ?, ?, ?)
                """,
                [(doc_id, idx, content, start, end) for idx, content, start, end in chunks],
            )
            row = conn.execute(
                """
                SELECT d.*, COUNT(c.id) AS chunk_count
                FROM documents d
                LEFT JOIN chunks c ON c.document_id = d.id
                WHERE d.id = ?
                GROUP BY d.id
                """,
                (doc_id,),
            ).fetchone()
            return dict(row)

    def list_documents(self, collection: str | None = None) -> list[dict[str, Any]]:
        query = """
            SELECT d.*, COUNT(c.id) AS chunk_count
            FROM documents d
            LEFT JOIN chunks c ON c.document_id = d.id
        """
        params: list[Any] = []
        if collection and collection.lower() != "all":
            query += " WHERE LOWER(d.collection) = LOWER(?)"
            params.append(collection)
        query += " GROUP BY d.id ORDER BY d.id DESC"
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
            return [dict(r) for r in rows]

    def get_document(self, doc_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT d.*, COUNT(c.id) AS chunk_count
                FROM documents d
                LEFT JOIN chunks c ON c.document_id = d.id
                WHERE d.id = ?
                GROUP BY d.id
                """,
                (doc_id,),
            ).fetchone()
            if not row:
                return None
            chunks = conn.execute(
                "SELECT id, chunk_index, content, char_start, char_end FROM chunks WHERE document_id = ? ORDER BY chunk_index",
                (doc_id,),
            ).fetchall()
            doc = dict(row)
            doc["chunks"] = [dict(c) for c in chunks]
            return doc

    def delete_document(self, doc_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
            return cur.rowcount > 0

    def load_indexed_chunks(self, collection: str | None = None) -> list[IndexedChunk]:
        query = """
            SELECT c.id AS chunk_id, d.id AS document_id, d.title AS document_title,
                   c.chunk_index, c.content
            FROM chunks c
            JOIN documents d ON d.id = c.document_id
        """
        params: list[Any] = []
        if collection and collection.lower() != "all":
            query += " WHERE LOWER(d.collection) = LOWER(?)"
            params.append(collection)
        query += " ORDER BY d.id, c.chunk_index"
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
            return [
                IndexedChunk(
                    chunk_id=r["chunk_id"],
                    document_id=r["document_id"],
                    document_title=r["document_title"],
                    chunk_index=r["chunk_index"],
                    content=r["content"],
                )
                for r in rows
            ]

    def list_collections(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT collection, COUNT(*) AS document_count
                FROM documents
                GROUP BY collection
                ORDER BY document_count DESC, collection ASC
                """
            ).fetchall()
            return [dict(r) for r in rows]
