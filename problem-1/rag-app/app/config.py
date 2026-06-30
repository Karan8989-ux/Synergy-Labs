from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


load_dotenv()


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Storage and indexing
    chroma_persist_dir: Path = Field(default=Path("data/chroma"), alias="CHROMA_PERSIST_DIR")
    chroma_collection_name: str = Field(default="rag_chunks", alias="CHROMA_COLLECTION_NAME")
    upload_dir: Path = Field(default=Path("data/uploads"), alias="UPLOAD_DIR")

    # Chunking
    chunk_size: int = Field(default=500, alias="CHUNK_SIZE")
    chunk_overlap: int = Field(default=50, alias="CHUNK_OVERLAP")
    tiktoken_encoding: str = Field(default="cl100k_base", alias="TIKTOKEN_ENCODING")

    # Retrieval
    default_top_k: int = Field(default=5, alias="TOP_K")
    similarity_threshold: float = Field(default=0.25, alias="SIMILARITY_THRESHOLD")

    # Embedding model
    embedding_model_name: str = Field(default="sentence-transformers/all-MiniLM-L6-v2", alias="EMBEDDING_MODEL_NAME")

    # Generation model
    anthropic_api_key: str | None = Field(default=None, alias="ANTHROPIC_API_KEY")
    anthropic_model: str = Field(default="claude-3-5-haiku-latest", alias="ANTHROPIC_MODEL")
    anthropic_max_tokens: int = Field(default=700, alias="ANTHROPIC_MAX_TOKENS")
    anthropic_temperature: float = Field(default=0.0, alias="ANTHROPIC_TEMPERATURE")

    # Logging
    query_log_path: Path = Field(default=Path("logs/query_logs.jsonl"), alias="QUERY_LOG_PATH")

    # OCR fallback for scanned PDFs
    enable_ocr_fallback: bool = Field(default=True, alias="ENABLE_OCR_FALLBACK")
    ocr_language: str = Field(default="eng", alias="OCR_LANGUAGE")
    ocr_dpi: int = Field(default=220, alias="OCR_DPI")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.chroma_persist_dir.mkdir(parents=True, exist_ok=True)
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    settings.query_log_path.parent.mkdir(parents=True, exist_ok=True)
    return settings
