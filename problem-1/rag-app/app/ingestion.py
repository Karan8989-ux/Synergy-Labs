from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import chromadb
import fitz
import markdown
import tiktoken
from bs4 import BeautifulSoup
from chromadb.api.models.Collection import Collection
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from PIL import Image

try:
    import pytesseract
except Exception:  # pragma: no cover - optional dependency at runtime
    pytesseract = None

from app.config import Settings


logger = logging.getLogger(__name__)


@dataclass
class ChunkRecord:
    chunk_id: str
    text: str
    metadata: dict


class IngestionService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.encoding = tiktoken.get_encoding(settings.tiktoken_encoding)
        self.embedder = SentenceTransformer(settings.embedding_model_name)
        self.client = chromadb.PersistentClient(path=str(settings.chroma_persist_dir))
        self.collection: Collection = self.client.get_or_create_collection(
            name=settings.chroma_collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def get_ocr_status(self) -> tuple[bool, str]:
        if not self.settings.enable_ocr_fallback:
            return False, "OCR fallback disabled by configuration"
        if pytesseract is None:
            return False, "pytesseract package is not installed"
        try:
            _ = pytesseract.get_tesseract_version()
            return True, "OCR ready"
        except Exception:
            return False, "Tesseract binary is not installed or not on PATH"

    def _content_hash_id(self, text: str, source_path: str) -> str:
        digest = hashlib.sha256(f"{source_path}::{text}".encode("utf-8")).hexdigest()
        return f"chunk_{digest[:24]}"

    def _chunk_text(self, text: str) -> list[str]:
        tokens = self.encoding.encode(text)
        if not tokens:
            return []

        chunk_size = self.settings.chunk_size
        chunk_overlap = self.settings.chunk_overlap
        if chunk_overlap >= chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")

        stride = chunk_size - chunk_overlap
        chunks: list[str] = []
        for start in range(0, len(tokens), stride):
            token_window = tokens[start : start + chunk_size]
            if not token_window:
                continue
            decoded = self.encoding.decode(token_window).strip()
            if decoded:
                chunks.append(decoded)
            if start + chunk_size >= len(tokens):
                break
        return chunks

    def _extract_markdown_text(self, path: Path) -> str:
        raw = path.read_text(encoding="utf-8", errors="ignore")
        html = markdown.markdown(raw)
        return BeautifulSoup(html, "html.parser").get_text("\n")

    def _extract_html_text(self, path: Path) -> str:
        raw = path.read_text(encoding="utf-8", errors="ignore")
        soup = BeautifulSoup(raw, "html.parser")
        return soup.get_text("\n")

    def _extract_pdf_pages_pypdf(self, path: Path) -> list[tuple[int, str]]:
        reader = PdfReader(str(path))
        pages: list[tuple[int, str]] = []
        for page_index, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append((page_index, text))
        return pages

    def _extract_pdf_pages_pymupdf(self, path: Path) -> list[tuple[int, str]]:
        pages: list[tuple[int, str]] = []
        doc = fitz.open(path)
        try:
            for page_index in range(doc.page_count):
                page = doc.load_page(page_index)
                text = (page.get_text("text") or "").strip()
                if text:
                    pages.append((page_index + 1, text))
        finally:
            doc.close()
        return pages

    def _extract_pdf_pages_ocr(self, path: Path) -> list[tuple[int, str]]:
        if not self.settings.enable_ocr_fallback:
            return []
        ocr_ok, ocr_msg = self.get_ocr_status()
        if not ocr_ok:
            logger.warning("OCR fallback unavailable: %s", ocr_msg)
            return []

        pages: list[tuple[int, str]] = []
        doc = fitz.open(path)
        try:
            for page_index in range(doc.page_count):
                page = doc.load_page(page_index)
                pix = page.get_pixmap(dpi=self.settings.ocr_dpi, alpha=False)
                image = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                ocr_text = pytesseract.image_to_string(
                    image,
                    lang=self.settings.ocr_language,
                    config="--psm 6",
                )
                text = (ocr_text or "").strip()
                if text:
                    pages.append((page_index + 1, text))
        except Exception as exc:
            logger.warning("OCR extraction failed for %s: %s", path.name, exc)
            return []
        finally:
            doc.close()

        return pages

    def _extract_pdf_pages(self, path: Path) -> tuple[list[tuple[int, str]], str]:
        pages = self._extract_pdf_pages_pypdf(path)
        if pages:
            return pages, "pypdf"

        pages = self._extract_pdf_pages_pymupdf(path)
        if pages:
            return pages, "pymupdf"

        pages = self._extract_pdf_pages_ocr(path)
        if pages:
            return pages, "ocr"

        return [], "none"

    def _build_chunk_records(self, path: Path) -> tuple[list[ChunkRecord], dict]:
        suffix = path.suffix.lower()
        source_path = path.resolve().as_posix()
        source_filename = path.name
        records: list[ChunkRecord] = []
        file_stats = {
            "source_filename": source_filename,
            "source_path": source_path,
            "file_type": suffix,
            "chunks_created": 0,
            "pages_total": None,
            "pages_with_text": None,
            "extractor": None,
            "ocr_enabled": self.settings.enable_ocr_fallback,
            "ocr_ready": None,
            "warning": None,
        }

        if suffix in {".md", ".markdown"}:
            chunks = self._chunk_text(self._extract_markdown_text(path))
            for idx, chunk in enumerate(chunks):
                chunk_id = self._content_hash_id(chunk, source_path)
                records.append(
                    ChunkRecord(
                        chunk_id=chunk_id,
                        text=chunk,
                        metadata={
                            "source_filename": source_filename,
                            "source_path": source_path,
                            "chunk_index": idx,
                            "page_number": -1,
                        },
                    )
                )
            file_stats["extractor"] = "markdown+bs4"
        elif suffix in {".html", ".htm"}:
            chunks = self._chunk_text(self._extract_html_text(path))
            for idx, chunk in enumerate(chunks):
                chunk_id = self._content_hash_id(chunk, source_path)
                records.append(
                    ChunkRecord(
                        chunk_id=chunk_id,
                        text=chunk,
                        metadata={
                            "source_filename": source_filename,
                            "source_path": source_path,
                            "chunk_index": idx,
                            "page_number": -1,
                        },
                    )
                )
            file_stats["extractor"] = "bs4"
        elif suffix == ".pdf":
            reader = PdfReader(str(path))
            file_stats["pages_total"] = len(reader.pages)
            ocr_ok, ocr_msg = self.get_ocr_status()
            file_stats["ocr_ready"] = ocr_ok

            pdf_pages, extractor = self._extract_pdf_pages(path)
            file_stats["pages_with_text"] = len(pdf_pages)
            file_stats["extractor"] = extractor

            chunk_counter = 0
            for page_number, page_text in pdf_pages:
                for chunk in self._chunk_text(page_text):
                    chunk_id = self._content_hash_id(chunk, source_path)
                    records.append(
                        ChunkRecord(
                            chunk_id=chunk_id,
                            text=chunk,
                            metadata={
                                "source_filename": source_filename,
                                "source_path": source_path,
                                "chunk_index": chunk_counter,
                                "page_number": page_number,
                            },
                        )
                    )
                    chunk_counter += 1

            if not pdf_pages:
                if self.settings.enable_ocr_fallback and not ocr_ok:
                    file_stats["warning"] = (
                        "No extractable text found. OCR fallback is enabled but unavailable: "
                        f"{ocr_msg}. Install Tesseract and retry ingestion."
                    )
                else:
                    file_stats["warning"] = (
                        "No extractable text found in PDF. If this is scanned, install Tesseract and retry OCR ingestion."
                    )
                logger.warning("No extractable text in PDF: %s", source_filename)
        else:
            raise ValueError(f"Unsupported file type: {path.suffix}")

        file_stats["chunks_created"] = len(records)
        return records, file_stats

    def ingest_files(self, paths: Iterable[Path]) -> dict:
        all_records: list[ChunkRecord] = []
        processed_files: list[str] = []
        file_stats: list[dict] = []

        for path in paths:
            if not path.exists():
                raise FileNotFoundError(f"File does not exist: {path}")
            records, stats = self._build_chunk_records(path)
            all_records.extend(records)
            processed_files.append(path.name)
            file_stats.append(stats)

        if not all_records:
            return {
                "processed_files": processed_files,
                "chunks_upserted": 0,
                "file_stats": file_stats,
                "warning": "No chunks were created. Check file_stats for extractor details and OCR guidance.",
            }

        texts = [r.text for r in all_records]
        embeddings = self.embedder.encode(texts, normalize_embeddings=True).tolist()
        ids = [r.chunk_id for r in all_records]
        metadatas = [r.metadata for r in all_records]

        self.collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )

        return {
            "processed_files": processed_files,
            "chunks_upserted": len(all_records),
            "collection_count": self.collection.count(),
            "file_stats": file_stats,
        }
