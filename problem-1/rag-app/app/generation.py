from __future__ import annotations

import re
from dataclasses import dataclass

from anthropic import Anthropic

from app.config import Settings
from app.retrieval import RetrievedChunk


@dataclass
class GenerationResult:
    answer: str
    citations: list[str]
    token_usage: dict


class GenerationService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.client = Anthropic(api_key=settings.anthropic_api_key) if settings.anthropic_api_key else None

    @staticmethod
    def _extract_citations(answer: str) -> list[str]:
        return sorted(set(re.findall(r"\[Source:\s*([^\]]+)\]", answer)))

    @staticmethod
    def _token_set(text: str) -> set[str]:
        return set(re.findall(r"[a-z0-9]+", text.lower()))

    def _generate_local_fallback(self, question: str, chunks: list[RetrievedChunk]) -> GenerationResult:
        q_tokens = self._token_set(question)
        best_score = -1.0
        best_sentence = ""
        best_chunk_id = ""

        for chunk in chunks:
            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", chunk.text.strip()) if s.strip()]
            if not sentences:
                continue
            for sentence in sentences:
                overlap = len(q_tokens.intersection(self._token_set(sentence)))
                score = overlap + chunk.similarity
                if score > best_score:
                    best_score = score
                    best_sentence = sentence
                    best_chunk_id = chunk.chunk_id

        if not best_sentence:
            return GenerationResult(
                answer="I don't have enough information to answer this",
                citations=[],
                token_usage={"input_tokens": 0, "output_tokens": 0},
            )

        answer = f"{best_sentence} [Source: {best_chunk_id}]"
        return GenerationResult(
            answer=answer,
            citations=[best_chunk_id],
            token_usage={"input_tokens": 0, "output_tokens": 0},
        )

    def generate_answer(self, question: str, chunks: list[RetrievedChunk]) -> GenerationResult:
        if not chunks:
            return GenerationResult(
                answer="I don't have enough information to answer this",
                citations=[],
                token_usage={"input_tokens": 0, "output_tokens": 0},
            )

        if not self.client:
            return self._generate_local_fallback(question, chunks)

        context_lines = []
        for chunk in chunks:
            context_lines.append(
                f"Chunk ID: {chunk.chunk_id}\n"
                f"Source: {chunk.metadata.get('source_filename', 'unknown')}\n"
                f"Content:\n{chunk.text}\n"
            )
        context = "\n---\n".join(context_lines)

        system_prompt = (
            "You are a grounded RAG assistant. Answer ONLY using provided context. "
            "If context is insufficient, answer exactly: I don't have enough information to answer this. "
            "Every factual sentence must include citations in the format [Source: <chunk_id>] based on the context chunk IDs."
        )

        user_prompt = (
            f"Question: {question}\n\n"
            f"Context:\n{context}\n\n"
            "Provide a concise answer with citations."
        )

        response = self.client.messages.create(
            model=self.settings.anthropic_model,
            max_tokens=self.settings.anthropic_max_tokens,
            temperature=self.settings.anthropic_temperature,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        )

        text_parts = [block.text for block in response.content if getattr(block, "type", "") == "text"]
        answer = "\n".join(text_parts).strip()
        citations = self._extract_citations(answer)

        return GenerationResult(
            answer=answer,
            citations=citations,
            token_usage={
                "input_tokens": getattr(response.usage, "input_tokens", 0),
                "output_tokens": getattr(response.usage, "output_tokens", 0),
            },
        )
