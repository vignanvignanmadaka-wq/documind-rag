<div align="center">

<img src="assets/banner.svg" alt="DocuMind — Grounded RAG Document Q&A Engine" width="100%" />

<br /><br />

[![CI](https://github.com/vignanvignanmadaka-wq/documind-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/vignanvignanmadaka-wq/documind-rag/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-10b981?style=flat-square)](LICENSE)

</div>

---

A Retrieval-Augmented Generation (RAG) web application and REST API built with **Python + FastAPI + SQLite** that ingests text, Markdown, JSON, CSV, and PDF documents into overlapping chunks and answers questions with **cited, hallucination-resistant sources**.

## Architecture

```mermaid
flowchart LR
  Input["Upload (.txt, .md, .csv, .json, .pdf) or Text"] --> Chunker["Sentence-Aware Overlapping Chunker"]
  Chunker --> Store["SQLite Store (documents + chunks)"]
  Query["User Question + Collection Filter"] --> Hybrid["Hybrid Retriever (BM25 + TF-IDF Cosine)"]
  Store --> Hybrid
  Hybrid -->|Top-K Chunks >= Threshold| Synth["Extractive / Optional OpenAI Synthesizer"]
  Hybrid -->|No Grounded Match| Refusal["Explicit Unanswered Fallback"]
  Synth --> Citations["Cited Answer + Confidence Score"]
```

## Key Features

- **Sentence-Aware Overlapping Chunker** (`app/chunker.py`): Splits documents along sentence boundaries with configurable `CHUNK_SIZE` (`450`) and `CHUNK_OVERLAP` (`80`) so multi-sentence claims remain intact.
- **Hybrid Retrieval Engine** (`app/retriever.py`): Combines normalized **BM25** lexical scoring (`0.35`), **TF-IDF cosine similarity** (`0.50`), and query-term coverage (`0.15`) without requiring external API keys.
- **Hallucination-Resistant Synthesis**: Returns grounded answers with inline `[Document #Chunk]` citations and confidence scores, and explicitly refuses when no indexed chunk passes the relevance threshold (`0.08`). Optional OpenAI synthesis activates automatically when `OPENAI_API_KEY` is configured.
- **Built-In Web UI & OpenAPI Docs**: Served at `/` alongside interactive Swagger docs at `/docs`.

## API Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | Service health, document/chunk counts, synthesis mode |
| `GET` | `/api/collections` | List document collections with counts |
| `GET` | `/api/documents` | List indexed documents (`?collection=...`) |
| `GET` | `/api/documents/{doc_id}` | Retrieve document metadata and chunks |
| `POST` | `/api/documents` | Index raw text/Markdown document |
| `POST` | `/api/documents/upload` | Upload and parse `.txt`, `.md`, `.csv`, `.json`, `.pdf` |
| `DELETE` | `/api/documents/{doc_id}` | Remove document and cascade chunks |
| `POST` | `/api/query` | Run hybrid retrieval and cited answer synthesis |

## Project Structure

```text
documind-rag/
├── app/
│   ├── __init__.py
│   ├── chunker.py      # Overlapping sentence-aware chunker
│   ├── db.py           # SQLite storage for documents and chunks
│   ├── main.py         # FastAPI endpoints & upload extraction
│   └── retriever.py    # BM25 + TF-IDF cosine hybrid search & citation synthesizer
├── assets/
│   └── banner.svg
├── static/
│   └── index.html      # Single-page RAG web UI
├── tests/
│   └── test_rag.py     # Pytest end-to-end tests
├── .env.example
├── LICENSE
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
pytest -v
uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000` for the web UI or `http://127.0.0.1:8000/docs` for OpenAPI documentation.
