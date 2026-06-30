# Synergy Labs - RAG Assignment

This repository contains a FastAPI-based Retrieval-Augmented Generation (RAG) app using ChromaDB.

## Project Location

The application code is inside:

`problem-1/rag-app`

## Run On Your Laptop

### 1) Clone and enter the app folder

```powershell
git clone https://github.com/Karan8989-ux/Synergy-Labs.git
cd Synergy-Labs/problem-1/rag-app
```

### 2) Create and activate a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3) Install dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4) Configure environment variables

Create a `.env` file in `problem-1/rag-app` and add:

```env
ANTHROPIC_API_KEY=your_api_key_here
```

Optional variables (defaults are already handled in code):

```env
CHROMA_DIR=./data/chroma
UPLOAD_DIR=./data/uploads
LOG_FILE=./logs/query_logs.jsonl
TOP_K=5
SIMILARITY_THRESHOLD=0.25
```

### 5) Start the API

```powershell
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Open in browser:

`http://127.0.0.1:8000/`

### 6) Run evaluation (optional)

```powershell
python evaluate.py
```

## Notes

- Do not commit `.env` or virtual environment folders.
- Sample documents are available in `problem-1/rag-app/sample_corpus`.
