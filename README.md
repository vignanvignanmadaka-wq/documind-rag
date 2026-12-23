# DocuMind — Grounded RAG Document Q&A App

A Retrieval-Augmented Generation (RAG) web application and REST API built with **Python + FastAPI + SQLite** that ingests text, Markdown, JSON, CSV, and PDF documents into overlapping chunks and answers questions with **cited, hallucination-resistant sources**.

## Key Features

- **Sentence-Aware Overlapping Chunker** (`app/chunker.py`): Splits documents cleanly on sentence boundaries with configurable `CHUNK_SIZE` and `CHUNK_OVERLAP` so context isn't severed mid-claim.
- **Hybrid Retrieval Engine** (`app/retriever.py`): Combines **BM25** lexical scoring, **TF-IDF cosine similarity**, and query-term coverage without requiring external API keys.
- **Hallucination-Resistant Synthesis**: Returns grounded answers with inline `[Document #Chunk]` citations and confidence scores, and explicitly refuses when no indexed chunk meets the relevance threshold. Optional OpenAI synthesis activates automatically if `OPENAI_API_KEY` is configured.
- **Document Ingestion & Collections** (`app/db.py`, `app/main.py`): Paste text or upload `.txt`, `.md`, `.csv`, `.json`, or `.pdf` files organized by collection.
- **Built-In Web UI & OpenAPI Docs**: Served at `/` alongside interactive Swagger docs at `/docs`.

## Project Structure

```text
documind-rag/
├── app/
│   ├── __init__.py
│   ├── chunker.py      # Overlapping sentence-aware chunker
│   ├── db.py           # SQLite storage for documents and chunks
│   ├── main.py         # FastAPI endpoints & upload extraction
│   └── retriever.py    # BM25 + TF-IDF cosine hybrid search & citation synthesizer
├── static/
│   └── index.html      # Single-page RAG web UI
├── tests/
│   └── test_rag.py     # Pytest end-to-end tests
├── .env.example
├── requirements.txt
└── README.md
```

## Quick Start

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
pytest
uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000` for the web UI or `http://127.0.0.1:8000/docs` for OpenAPI documentation.
