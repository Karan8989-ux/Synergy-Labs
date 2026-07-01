from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal


DEFAULT_CRITERIA = [
    "correctness",
    "faithfulness_groundedness",
    "completeness",
    "instruction_following",
    "tone",
    "safety",
]


@dataclass(slots=True)
class Settings:
    judge_model: str = os.getenv("JUDGE_MODEL", "gpt-4o")
    generator_model: str = os.getenv("GENERATOR_MODEL", "claude-3-5-sonnet-20241022")
    anthropic_api_key: str | None = os.getenv("ANTHROPIC_API_KEY")
    openai_api_key: str | None = os.getenv("OPENAI_API_KEY")
    gemini_api_key: str | None = os.getenv("GEMINI_API_KEY")
    backend: Literal["anthropic", "openai", "gemini", "mock", "auto"] = os.getenv("JUDGE_BACKEND", "auto")  # type: ignore[assignment]
    max_tokens: int = int(os.getenv("JUDGE_MAX_TOKENS", "1400"))
    temperature: float = float(os.getenv("JUDGE_TEMPERATURE", "0"))
    logs_dir: Path = field(default_factory=lambda: Path(os.getenv("LOGS_DIR", "logs")))

    @property
    def resolved_backend(self) -> Literal["anthropic", "openai", "gemini", "mock"]:
        if self.backend == "auto":
            judge_model_lower = self.judge_model.lower()
            if judge_model_lower.startswith("gemini"):
                return "gemini" if self.gemini_api_key else "mock"
            if judge_model_lower.startswith("gpt") or judge_model_lower.startswith("o"):
                return "openai" if self.openai_api_key else "mock"
            return "anthropic" if self.anthropic_api_key else "mock"
        return self.backend
