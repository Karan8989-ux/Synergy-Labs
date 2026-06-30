from __future__ import annotations

import json
import time
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from app.config import get_settings
from app.generation import GenerationService
from app.ingestion import IngestionService
from app.retrieval import RetrievalService


settings = get_settings()
ingestion_service = IngestionService(settings)
retrieval_service = RetrievalService(ingestion_service, settings)
generation_service = GenerationService(settings)

app = FastAPI(title="Cost-Efficient RAG API", version="1.0.0")


@app.get("/", response_class=HTMLResponse)
def index() -> str:
        return """
<!doctype html>
<html lang="en">
    <head>
        <meta charset="utf-8" />
        <meta name="viewport" content="width=device-width, initial-scale=1" />
        <title>Cost-Efficient RAG</title>
        <style>
            body { font-family: Segoe UI, Arial, sans-serif; margin: 2rem; max-width: 900px; }
            h1 { margin-bottom: 0.2rem; }
            .card { border: 1px solid #ddd; border-radius: 12px; padding: 1rem; margin-bottom: 1rem; }
            .row { display: flex; gap: 1rem; align-items: center; flex-wrap: wrap; }
            input[type=number], input[type=text], textarea { width: 100%; padding: 0.6rem; margin-top: 0.4rem; }
            textarea { min-height: 100px; }
            button { padding: 0.6rem 1rem; border: 0; border-radius: 8px; background: #0b66ff; color: white; cursor: pointer; }
            pre { background: #f7f7f7; padding: 0.8rem; border-radius: 8px; overflow: auto; }
            .muted { color: #555; }
        </style>
    </head>
    <body>
        <h1>RAG Upload + Ask</h1>
        <p class="muted">Upload files, ingest to ChromaDB, then ask grounded questions.</p>

        <div class="card">
            <h3>1) Upload Files</h3>
            <input id="files" type="file" multiple accept=".pdf,.html,.htm,.md,.markdown" />
            <div style="margin-top: 0.8rem;">
                <button id="ingestBtn">Ingest</button>
            </div>
            <pre id="ingestOut">No ingestion yet.</pre>
        </div>

        <div class="card">
            <h3>2) Ask Question</h3>
            <label for="question">Question</label>
            <textarea id="question" placeholder="Ask a question..."></textarea>

            <div class="row">
                <div style="flex: 1; min-width: 160px;">
                    <label for="k">Top-k</label>
                    <input id="k" type="number" min="1" max="20" value="5" />
                </div>
                <div style="flex: 2; min-width: 220px;">
                    <label for="source">Source filename filter (optional)</label>
                    <input id="source" type="text" placeholder="e.g. solar_basics.md" />
                </div>
            </div>

            <div style="margin-top: 0.8rem;">
                <button id="askBtn">Ask</button>
            </div>
            <pre id="queryOut">No query yet.</pre>
        </div>

        <script>
            const ingestBtn = document.getElementById('ingestBtn');
            const askBtn = document.getElementById('askBtn');
            const ingestOut = document.getElementById('ingestOut');
            const queryOut = document.getElementById('queryOut');

            ingestBtn.addEventListener('click', async () => {
                const filesEl = document.getElementById('files');
                if (!filesEl.files.length) {
                    ingestOut.textContent = 'Please select at least one file.';
                    return;
                }
                const formData = new FormData();
                for (const f of filesEl.files) {
                    formData.append('files', f);
                }
                ingestOut.textContent = 'Ingesting...';
                try {
                    const res = await fetch('/ingest', { method: 'POST', body: formData });
                    const data = await res.json();
                    ingestOut.textContent = JSON.stringify(data, null, 2);
                } catch (err) {
                    ingestOut.textContent = String(err);
                }
            });

            askBtn.addEventListener('click', async () => {
                const question = document.getElementById('question').value.trim();
                const k = Number(document.getElementById('k').value || '5');
                const source = document.getElementById('source').value.trim();

                if (!question) {
                    queryOut.textContent = 'Please enter a question.';
                    return;
                }

                const payload = { question, k };
                if (source) payload.source_filename = source;

                queryOut.textContent = 'Querying...';
                try {
                    const res = await fetch('/query', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify(payload)
                    });
                    const data = await res.json();
                    queryOut.textContent = JSON.stringify(data, null, 2);
                } catch (err) {
                    queryOut.textContent = String(err);
                }
            });
        </script>
    </body>
</html>
"""


class QueryRequest(BaseModel):
    question: str = Field(min_length=1)
    k: int | None = Field(default=None, ge=1, le=20)
    source_filename: str | None = None


class QueryResponse(BaseModel):
    answer: str
    citations: list[str]
    latency_ms: float
    chunk_count: int
    token_usage: dict
    retrieved_chunks: list[dict]


def _append_query_log(event: dict) -> None:
    with settings.query_log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(event, ensure_ascii=True) + "\n")


@app.get("/health")
def health() -> dict:
    ocr_ready, ocr_message = ingestion_service.get_ocr_status()
    return {
        "status": "ok",
        "collection": settings.chroma_collection_name,
        "collection_count": ingestion_service.collection.count(),
        "ocr_enabled": settings.enable_ocr_fallback,
        "ocr_ready": ocr_ready,
        "ocr_message": ocr_message,
    }


@app.post("/ingest")
async def ingest(files: list[UploadFile] = File(...)) -> dict:
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded")

    allowed = {".pdf", ".html", ".htm", ".md", ".markdown"}
    paths: list[Path] = []

    for upload in files:
        suffix = Path(upload.filename).suffix.lower() if upload.filename else ""
        if suffix not in allowed:
            raise HTTPException(status_code=400, detail=f"Unsupported file type for {upload.filename}")

        destination = settings.upload_dir / (upload.filename or f"upload{suffix}")
        destination.write_bytes(await upload.read())
        paths.append(destination)

    result = ingestion_service.ingest_files(paths)

    return result


@app.post("/query", response_model=QueryResponse)
def query(payload: QueryRequest) -> QueryResponse:
    start = time.perf_counter()

    retrieved = retrieval_service.retrieve(
        question=payload.question,
        k=payload.k,
        source_filename=payload.source_filename,
    )

    try:
        generation = generation_service.generate_answer(payload.question, retrieved)
    except RuntimeError as exc:
        if "ANTHROPIC_API_KEY" in str(exc):
            raise HTTPException(status_code=500, detail="ANTHROPIC_API_KEY is not set") from exc
        raise

    latency_ms = (time.perf_counter() - start) * 1000.0
    event = {
        "timestamp": time.time(),
        "question": payload.question,
        "latency_ms": latency_ms,
        "chunk_count": len(retrieved),
        "token_usage": generation.token_usage,
    }
    _append_query_log(event)

    return QueryResponse(
        answer=generation.answer,
        citations=generation.citations,
        latency_ms=latency_ms,
        chunk_count=len(retrieved),
        token_usage=generation.token_usage,
        retrieved_chunks=[
            {
                "chunk_id": r.chunk_id,
                "source_filename": r.metadata.get("source_filename"),
                "chunk_index": r.metadata.get("chunk_index"),
                "page_number": r.metadata.get("page_number"),
                "similarity": r.similarity,
            }
            for r in retrieved
        ],
    )
