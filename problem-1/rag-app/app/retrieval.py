from __future__ import annotations

from dataclasses import dataclass

from app.config import Settings
from app.ingestion import IngestionService


@dataclass
class RetrievedChunk:
    chunk_id: str
    text: str
    metadata: dict
    distance: float
    similarity: float


class RetrievalService:
    def __init__(self, ingestion_service: IngestionService, settings: Settings) -> None:
        self.ingestion_service = ingestion_service
        self.settings = settings

    def retrieve(self, question: str, k: int | None = None, source_filename: str | None = None) -> list[RetrievedChunk]:
        requested_k = k or self.settings.default_top_k
        top_k = min(requested_k, max(1, self.ingestion_service.collection.count()))
        query_embedding = self.ingestion_service.embedder.encode([question], normalize_embeddings=True).tolist()[0]

        where_filter = {"source_filename": source_filename} if source_filename else None

        result = self.ingestion_service.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )

        ids = result.get("ids", [[]])[0]
        docs = result.get("documents", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]

        retrieved: list[RetrievedChunk] = []
        for idx, chunk_id in enumerate(ids):
            distance = float(distances[idx])
            similarity = 1.0 - distance
            if similarity < self.settings.similarity_threshold:
                continue

            retrieved.append(
                RetrievedChunk(
                    chunk_id=chunk_id,
                    text=docs[idx],
                    metadata=metadatas[idx],
                    distance=distance,
                    similarity=similarity,
                )
            )
        return retrieved
