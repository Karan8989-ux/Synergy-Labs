# Cost-Efficient RAG Application (FastAPI + ChromaDB + Claude)

This project is a complete Retrieval-Augmented Generation (RAG) system focused on cost efficiency for low-query-volume workloads.

## Why ChromaDB (Cost-Efficiency Rationale)

For low-volume RAG use cases, embedded ChromaDB is the most cost-efficient option because it runs locally in-process with **zero hosting cost**, no separate cluster, and no per-query database bill. You pay only for your own machine resources. Managed alternatives (for example Pinecone) add recurring platform costs and minimum monthly commitments that are often unnecessary for take-home projects, prototypes, and single-node internal tools.

## Architecture Overview

- Ingestion accepts PDF, HTML, Markdown.
- PDF ingestion uses a 3-tier waterfall: pypdf → PyMuPDF → OCR fallback (pytesseract + Tesseract) for scanned/image-only PDFs.
- Token-aware chunking with `tiktoken` (configurable `CHUNK_SIZE`, `CHUNK_OVERLAP`).
- Local embeddings with `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions).
- ChromaDB persistent local vector store.
- Retrieval via top-k similarity + optional metadata filter (`source_filename`).
- Claude generation constrained to retrieved context with citation requirement.
- FastAPI endpoints for ingest/query/health plus a built-in browser UI at `/`.
- Evaluation harness with retrieval metrics, answer quality metrics, latency, and cost analysis.

## Project Layout

- `app/main.py` FastAPI application and endpoints
- `app/config.py` environment variable configuration
- `app/ingestion.py` parsing, chunking, deterministic IDs, embedding, upsert
- `app/retrieval.py` top-k retrieval with similarity threshold filtering
- `app/generation.py` Claude answer generation with citations
- `evaluate.py` evaluation harness and reporting
- `test_questions.json` fixed test set (18 questions)
- `sample_corpus/` sample docs (Markdown, HTML, PDF)

## Setup (Copy/Paste)

```powershell
cd "c:\Users\karan\OneDrive\Desktop\problem-1\rag-app"

# Optional but recommended: create a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install dependencies
python -m pip install -r requirements.txt

# Create environment file
Copy-Item .env.example .env

# Edit .env and set ANTHROPIC_API_KEY
# (required for live generation + LLM-as-judge)
```

## Run API

```powershell
cd "c:\Users\karan\OneDrive\Desktop\problem-1\rag-app"
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Shortcut:

```powershell
.\scripts\run_api.ps1
```

Health check (also reports OCR status):

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/health" -Method GET
```

Example response fields: `status`, `collection`, `collection_count`, `ocr_enabled`, `ocr_ready`, `ocr_message`.

Browser UI (upload files + ask questions without curl):

```
http://127.0.0.1:8000/
```

Ingest sample corpus from API (PowerShell example):

```powershell
curl -X POST "http://127.0.0.1:8000/ingest" `
  -F "files=@sample_corpus/solar_basics.md" `
  -F "files=@sample_corpus/wind_energy.html" `
  -F "files=@sample_corpus/battery_storage.md" `
  -F "files=@sample_corpus/policy_incentives.pdf"
```

Query API:

```powershell
$body = @{
  question = "What is the typical cut-in wind speed?"
  k = 5
} | ConvertTo-Json

Invoke-RestMethod -Uri "http://127.0.0.1:8000/query" -Method POST -ContentType "application/json" -Body $body
```

## Run Evaluation Harness

```powershell
cd "c:\Users\karan\OneDrive\Desktop\problem-1\rag-app"
python evaluate.py
```

Shortcut:

```powershell
.\scripts\run_eval.ps1
```

One-command setup:

```powershell
.\scripts\setup.ps1
```

Produces:

- `evaluation_results.json` with full metrics and per-question details
- Console summary table

## Design Decisions

### Chunking strategy

Chunking is token-aware (not char-based) using `tiktoken` so chunk boundaries align with model context usage and are predictable across documents. Default `CHUNK_SIZE=500` and `CHUNK_OVERLAP=50` preserve local context continuity while avoiding unnecessary duplication.

### Embedding model choice (cost vs quality)

`all-MiniLM-L6-v2` gives a strong quality/performance balance for semantic retrieval with zero API usage cost. It is lightweight, runs locally, and is suitable for small to medium corpora while keeping latency low.

### No-relevant-context handling

A similarity threshold (`SIMILARITY_THRESHOLD`) is applied after retrieval. If no chunks meet this threshold, generation returns the exact safe fallback:

`I don't have enough information to answer this`

This prevents unsupported answers and reduces hallucination risk.

### OCR for scanned PDFs

If a PDF is image-based (scanned), normal text extraction returns no text. The ingestion pipeline applies a 3-tier waterfall:

1. **pypdf** — fast pure-Python extraction
2. **PyMuPDF (fitz)** — higher-fidelity text layer extraction
3. **OCR fallback** — pytesseract + Tesseract binary, triggered only when tiers 1 and 2 yield no text

OCR is active when `ENABLE_OCR_FALLBACK=true` (default). Additional OCR-related environment variables:

| Variable | Default | Description |
|---|---|---|
| `ENABLE_OCR_FALLBACK` | `true` | Enable/disable OCR fallback |
| `OCR_LANGUAGE` | `eng` | Tesseract language code(s), e.g. `eng+fra` |
| `OCR_DPI` | `220` | Render DPI for page-to-image conversion |

To use OCR, install Tesseract on your machine and ensure `tesseract` is on PATH. If the binary is missing, ingestion continues without OCR and records a `warning` in each file's `file_stats`.

Windows install:

```powershell
winget install --id UB-Mannheim.TesseractOCR -e
# open a new terminal and verify
tesseract --version
```

### Idempotent re-ingestion guarantee

Each chunk ID is deterministic: `sha256(source_path + "::" + chunk_text)`. Ingestion uses ChromaDB `upsert` (not insert), so re-running ingestion on the same content/path updates existing vectors rather than duplicating them.

## Evaluation Metrics Implemented

Retrieval metrics (from scratch):

- Recall@k
- MRR
- nDCG@k
- Context precision

Answer quality metrics:

- Exact Match (EM)
- F1 token overlap
- Claude LLM-as-judge scores:
  - Faithfulness (1-5)
  - Relevance (1-5)

Cost & latency:

- ChromaDB monthly cost estimate (embedded local): $0 managed-hosting cost
- Pinecone monthly estimate at 100K / 1M / 10M vectors with explicit assumptions
- p50 / p95 retrieval latency

## Discussion

### When to switch to a managed DB

Switch to a managed vector DB when you need horizontal scaling, high availability, managed backups, multi-region failover, strict operational SLAs, and team-wide production governance. For low-volume local workloads, embedded ChromaDB remains the most economical.

### Weaker link: retrieval or generation?

In this setup, retrieval is generally strong on the constrained corpus; the weaker link is usually generation consistency (wording variance affects EM/F1 even when retrieval is correct). If higher answer consistency is needed, add answer normalization, tighter prompt constraints, or a post-generation verifier.
