"""End-to-end tests for DocuMind chunker, retriever, and FastAPI endpoints."""

from __future__ import annotations

from pathlib import Path
from fastapi.testclient import TestClient

from app.chunker import split_into_chunks
from app.main import create_app


def test_chunker_creates_overlapping_chunks() -> None:
    text = (
        "FastAPI handles validation using Pydantic models. "
        "SQLite stores document chunks persistently on disk. "
        "Hybrid retrieval blends BM25 lexical scoring with TF-IDF cosine vectors. "
        "Citations trace every answer back to the exact source chunk."
    )
    chunks = split_into_chunks(text, chunk_size=120, chunk_overlap=30)
    assert len(chunks) >= 2
    assert all(len(c.content) <= 130 for c in chunks)
    assert chunks[0].index == 0
    assert chunks[1].index == 1


def test_rag_ingest_query_and_unanswerable_flow(tmp_path: Path) -> None:
    app = create_app(db_path=tmp_path / "test_documind.db")
    client = TestClient(app)

    # Health check initially empty
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["documents"] == 0

    # Index text document
    create_res = client.post(
        "/api/documents",
        json={
            "title": "PostgreSQL Tuning Guide",
            "collection": "databases",
            "content": (
                "Connection pooling with PgBouncer reduces handshake overhead under heavy load. "
                "Vector similarity queries benefit from HNSW indexes in pgvector for low-latency retrieval. "
                "Always run EXPLAIN ANALYZE before adding composite B-tree indexes."
            ),
        },
    )
    assert create_res.status_code == 201
    doc_id = create_res.json()["document"]["id"]

    # Upload markdown file
    upload_res = client.post(
        "/api/documents/upload",
        data={"collection": "security"},
        files={"file": ("auth.md", b"# Auth Policy\nJWT tokens expire in 15 minutes and use HS256 signatures.", "text/markdown")},
    )
    assert upload_res.status_code == 201

    # Grounded query matches PgBouncer & pgvector
    query_res = client.post(
        "/api/query",
        json={"question": "How do we speed up vector similarity queries in PostgreSQL?", "collection": "databases"},
    )
    assert query_res.status_code == 200
    body = query_res.json()
    assert body["grounded"] is True
    assert body["confidence"] > 0.1
    assert "HNSW" in body["answer"]
    assert body["citations"][0]["document_title"] == "PostgreSQL Tuning Guide"

    # Unrelated query returns ungrounded fallback instead of hallucinating
    miss_res = client.post(
        "/api/query",
        json={"question": "What is the recipe for sourdough bread hydration?"},
    )
    assert miss_res.status_code == 200
    assert miss_res.json()["grounded"] is False
    assert miss_res.json()["citations"] == []

    # Delete document
    del_res = client.delete(f"/api/documents/{doc_id}")
    assert del_res.status_code == 200
    assert del_res.json()["deleted"] is True
