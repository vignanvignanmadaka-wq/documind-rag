"""FastAPI application for DocuMind RAG Document Q&A."""

from __future__ import annotations

import io
import json
import os
import urllib.request
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .chunker import split_into_chunks
from .db import DocumentStore
from .retriever import HybridRetriever, RetrievalHit, synthesize_grounded_answer

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"


class DocumentCreateRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)
    content: str = Field(..., min_length=10, max_length=500_000)
    collection: str = Field(default="general", min_length=1, max_length=60)
    source_type: str = Field(default="text", max_length=32)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=1000)
    top_k: int = Field(default=4, ge=1, le=10)
    collection: str | None = Field(default=None, max_length=60)


def extract_text_from_upload(filename: str, raw_bytes: bytes) -> tuple[str, str]:
    """Extract readable text from TXT, MD, CSV, JSON, or PDF uploads."""
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise HTTPException(
                status_code=500,
                detail="pypdf is not installed to parse PDF files.",
            ) from exc
        try:
            reader = PdfReader(io.BytesIO(raw_bytes))
            pages = [page.extract_text() or "" for page in reader.pages]
            return "\n\n".join(pages).strip(), "pdf"
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to parse PDF: {exc}") from exc

    try:
        decoded = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        decoded = raw_bytes.decode("latin-1")

    if ext == ".json":
        try:
            parsed = json.loads(decoded)
            return json.dumps(parsed, indent=2), "json"
        except json.JSONDecodeError:
            return decoded, "json"

    source_type = ext.lstrip(".") or "txt"
    return decoded, source_type


def maybe_synthesize_with_openai(question: str, hits: list[RetrievalHit]) -> str | None:
    """Optionally call OpenAI Chat Completions when OPENAI_API_KEY is configured."""
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key or not hits:
        return None

    context_blocks = "\n\n".join(
        f"[{h.document_title} #{h.chunk_index + 1}] (score={h.score}):\n{h.content}"
        for h in hits
    )
    payload = {
        "model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        "temperature": 0.1,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Answer strictly using the provided document excerpts. "
                    "Cite sources inline as [Document Title #Chunk]. "
                    "If the context does not answer the question, state that clearly."
                ),
            },
            {
                "role": "user",
                "content": f"Context:\n{context_blocks}\n\nQuestion: {question}",
            },
        ],
    }
    req = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            return body["choices"][0]["message"]["content"].strip()
    except Exception:
        return None


def create_app(db_path: str | Path | None = None) -> FastAPI:
    resolved_db = Path(db_path or os.getenv("DOCUMIND_DB_PATH", BASE_DIR / "data" / "documind.db"))
    chunk_size = int(os.getenv("CHUNK_SIZE", "450"))
    chunk_overlap = int(os.getenv("CHUNK_OVERLAP", "80"))

    store = DocumentStore(resolved_db)
    app = FastAPI(
        title="DocuMind — Grounded RAG Document Q&A",
        description="Index technical docs, notes, and PDFs into overlapping chunks for cited, hallucination-resistant Q&A.",
        version="1.0.0",
    )
    app.state.store = store

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/", include_in_schema=False)
    def serve_ui() -> FileResponse:
        index_file = STATIC_DIR / "index.html"
        if not index_file.exists():
            raise HTTPException(status_code=404, detail="UI bundle not found")
        return FileResponse(index_file)

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        docs = store.list_documents()
        chunks = store.load_indexed_chunks()
        return {
            "status": "ok",
            "documents": len(docs),
            "chunks": len(chunks),
            "synthesisMode": "openai" if os.getenv("OPENAI_API_KEY", "").strip() else "extractive-local",
        }

    @app.get("/api/collections")
    def list_collections() -> dict[str, Any]:
        return {"collections": store.list_collections()}

    @app.get("/api/documents")
    def list_documents(collection: str | None = Query(default=None)) -> dict[str, Any]:
        return {"documents": store.list_documents(collection=collection)}

    @app.get("/api/documents/{doc_id}")
    def get_document(doc_id: int) -> dict[str, Any]:
        doc = store.get_document(doc_id)
        if not doc:
            raise HTTPException(status_code=404, detail="Document not found")
        return {"document": doc}

    @app.post("/api/documents", status_code=201)
    def create_document(payload: DocumentCreateRequest) -> dict[str, Any]:
        chunks = split_into_chunks(payload.content, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        if not chunks:
            raise HTTPException(status_code=400, detail="Document content produced no indexable text")
        doc = store.add_document(
            title=payload.title.strip(),
            source_type=payload.source_type.strip(),
            collection=payload.collection.strip(),
            char_count=len(payload.content),
            chunks=[(c.index, c.content, c.char_start, c.char_end) for c in chunks],
        )
        return {"document": doc}

    @app.post("/api/documents/upload", status_code=201)
    async def upload_document(
        file: UploadFile = File(...),
        title: str | None = Form(default=None),
        collection: str = Form(default="general"),
    ) -> dict[str, Any]:
        if not file.filename:
            raise HTTPException(status_code=400, detail="Missing filename")
        allowed = {".txt", ".md", ".markdown", ".csv", ".json", ".pdf"}
        ext = Path(file.filename).suffix.lower()
        if ext not in allowed:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type '{ext}'. Supported: {', '.join(sorted(allowed))}",
            )
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Uploaded file is empty")
        text, source_type = extract_text_from_upload(file.filename, raw)
        chunks = split_into_chunks(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        if not chunks:
            raise HTTPException(status_code=400, detail="File contained no extractable text")
        doc = store.add_document(
            title=(title or file.filename).strip(),
            source_type=source_type,
            collection=collection.strip() or "general",
            char_count=len(text),
            chunks=[(c.index, c.content, c.char_start, c.char_end) for c in chunks],
        )
        return {"document": doc}

    @app.delete("/api/documents/{doc_id}")
    def delete_document(doc_id: int) -> dict[str, bool]:
        if not store.delete_document(doc_id):
            raise HTTPException(status_code=404, detail="Document not found")
        return {"deleted": True}

    @app.post("/api/query")
    def query_documents(payload: QueryRequest) -> dict[str, Any]:
        chunks = store.load_indexed_chunks(collection=payload.collection)
        retriever = HybridRetriever(chunks)
        hits = retriever.search(payload.question, top_k=payload.top_k)

        llm_answer = maybe_synthesize_with_openai(payload.question, hits)
        local_answer, confidence = synthesize_grounded_answer(payload.question, hits)
        answer = llm_answer if llm_answer else local_answer

        return {
            "question": payload.question,
            "answer": answer,
            "grounded": len(hits) > 0,
            "confidence": confidence,
            "mode": "openai" if llm_answer else "extractive-local",
            "citations": [
                {
                    "chunk_id": h.chunk_id,
                    "document_id": h.document_id,
                    "document_title": h.document_title,
                    "chunk_index": h.chunk_index,
                    "score": h.score,
                    "matched_terms": h.matched_terms,
                    "excerpt": h.content,
                }
                for h in hits
            ],
        }

    return app


app = create_app()
