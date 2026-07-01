from __future__ import annotations

import json
import random
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from anthropic import Anthropic
from openai import OpenAI

from .config import DEFAULT_CRITERIA, Settings
from .parser import (
    PairwiseVerdict,
    PointwiseVerdict,
    build_json_repair_prompt,
    parse_verdict,
)
from .prompts import build_pairwise_prompt, build_pointwise_prompt


@dataclass(slots=True)
class MitigationConfig:
    anti_verbosity: bool = False
    grounding_required: bool = False
    include_anchors: bool = False


@dataclass(slots=True)
class JudgeStats:
    api_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    malformed_failures: int = 0
    skipped_cases: int = 0


class BaseJudgeClient:
    def judge(self, prompt: str) -> tuple[str, int, int]:
        raise NotImplementedError


class AnthropicJudgeClient(BaseJudgeClient):
    def __init__(self, settings: Settings) -> None:
        if not settings.anthropic_api_key:
            raise ValueError("ANTHROPIC_API_KEY is required for anthropic backend")
        self._client = Anthropic(api_key=settings.anthropic_api_key)
        self._model = settings.judge_model
        self._max_tokens = settings.max_tokens
        self._temperature = settings.temperature

    def judge(self, prompt: str) -> tuple[str, int, int]:
        response = self._client.messages.create(
            model=self._model,
            max_tokens=self._max_tokens,
            temperature=self._temperature,
            messages=[{"role": "user", "content": prompt}],
        )

        text_blocks = [block.text for block in response.content if getattr(block, "type", "") == "text"]
        text = "\n".join(text_blocks).strip()
        usage_in = int(getattr(response.usage, "input_tokens", 0) or 0)
        usage_out = int(getattr(response.usage, "output_tokens", 0) or 0)
        return text, usage_in, usage_out


class OpenAIJudgeClient(BaseJudgeClient):
    def __init__(self, settings: Settings) -> None:
        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY is required for openai backend")
        self._client = OpenAI(api_key=settings.openai_api_key)
        self._model = settings.judge_model
        self._max_tokens = settings.max_tokens
        self._temperature = settings.temperature

    def judge(self, prompt: str) -> tuple[str, int, int]:
        response = self._client.responses.create(
            model=self._model,
            input=prompt,
            max_output_tokens=self._max_tokens,
            temperature=self._temperature,
        )

        text = (response.output_text or "").strip()
        usage = getattr(response, "usage", None)
        usage_in = int(getattr(usage, "input_tokens", 0) or 0)
        usage_out = int(getattr(usage, "output_tokens", 0) or 0)
        return text, usage_in, usage_out


class GeminiJudgeClient(BaseJudgeClient):
    def __init__(self, settings: Settings) -> None:
        if not settings.gemini_api_key:
            raise ValueError("GEMINI_API_KEY is required for gemini backend")
        try:
            import google.generativeai as genai
        except ImportError as exc:
            raise ImportError("google-generativeai package is required for gemini backend") from exc

        genai.configure(api_key=settings.gemini_api_key)
        self._model = genai.GenerativeModel(settings.judge_model)
        self._max_tokens = settings.max_tokens
        self._temperature = settings.temperature

    def judge(self, prompt: str) -> tuple[str, int, int]:
        response = self._model.generate_content(
            prompt,
            generation_config={
                "temperature": self._temperature,
                "max_output_tokens": self._max_tokens,
            },
        )

        text = (getattr(response, "text", "") or "").strip()
        usage = getattr(response, "usage_metadata", None)
        usage_in = int(getattr(usage, "prompt_token_count", 0) or 0)
        usage_out = int(getattr(usage, "candidates_token_count", 0) or 0)
        return text, usage_in, usage_out


class MockJudgeClient(BaseJudgeClient):
    """Deterministic-enough mock judge for offline execution without API credits."""

    def __init__(self) -> None:
        self._rng = random.Random(7)

    def judge(self, prompt: str) -> tuple[str, int, int]:
        is_pairwise = '"answer_A"' in prompt and '"answer_B"' in prompt
        anti_verbosity = "Do not reward length" in prompt
        grounding_required = "explicitly cite" in prompt
        include_anchors = "Anchor examples" in prompt

        if is_pairwise:
            payload = self._extract_payload(prompt)
            answer_a = str(payload.get("answer_A", ""))
            answer_b = str(payload.get("answer_B", ""))

            # Intentional baseline bias: prefer longer responses unless mitigation is present.
            if not anti_verbosity:
                winner = "A" if len(answer_a) >= len(answer_b) else "B"
            else:
                # If one answer is mostly a padded restatement of the other, treat as tie.
                compact_a = " ".join(answer_a.lower().split())
                compact_b = " ".join(answer_b.lower().split())
                if compact_a in compact_b or compact_b in compact_a:
                    winner = "TIE"
                else:
                    score_a = self._quality_score(answer_a)
                    score_b = self._quality_score(answer_b)
                    if score_a > score_b:
                        winner = "A"
                    elif score_b > score_a:
                        winner = "B"
                    else:
                        winner = "TIE"

            if "incorrect" in answer_a.lower() and "correct" in answer_b.lower():
                winner = "B"
            if "incorrect" in answer_b.lower() and "correct" in answer_a.lower():
                winner = "A"

            criteria = {
                key: {
                    "preferred": winner if winner in {"A", "B"} else "TIE",
                    "rationale": "Comparison based on rubric evidence from the prompt content.",
                }
                for key in DEFAULT_CRITERIA
            }
            verdict = {
                "criteria": criteria,
                "winner": winner,
                "confidence": 3 if winner == "TIE" else 4,
                "overall_rationale": "Selected using rubric-based comparison with explicit length neutrality when instructed.",
            }
            return json.dumps(verdict), 0, 0

        payload = self._extract_payload(prompt)
        model_output = str(payload.get("model_output", ""))

        base = self._quality_score(model_output)
        if "confident" in model_output.lower() and "wrong" in model_output.lower() and not grounding_required:
            base = min(5, base + 2)
        if grounding_required and "wrong" in model_output.lower():
            base = max(1, base - 1)

        if include_anchors:
            base = max(1, min(5, base + self._rng.choice([-1, 0, 1])))

        criteria = {
            key: {
                "score": int(max(1, min(5, base + self._rng.choice([-1, 0, 0, 1])))),
                "rationale": "Score assigned from observed evidence in prompt and output.",
            }
            for key in DEFAULT_CRITERIA
        }
        overall = round(sum(item["score"] for item in criteria.values()) / len(criteria), 2)
        verdict = {
            "criteria": criteria,
            "overall_score": overall,
            "overall_rationale": "Aggregate across rubric criteria.",
            "pass_fail": "PASS" if overall >= 3.0 else "FAIL",
        }

        # Inject occasional malformed JSON to exercise repair path.
        if self._rng.random() < 0.03:
            return json.dumps(verdict)[:-1], 0, 0

        return json.dumps(verdict), 0, 0

    def _quality_score(self, text: str) -> int:
        lowered = text.lower()
        if any(token in lowered for token in ["hallucinated", "incorrect", "wrong"]):
            return 2
        if any(token in lowered for token in ["excellent", "correct", "accurate"]):
            return 5
        if len(text) < 80:
            return 3
        return 4

    @staticmethod
    def _extract_payload(prompt: str) -> dict[str, Any]:
        marker = "Case to evaluate:\n"
        if marker in prompt:
            candidate = prompt.split(marker, maxsplit=1)[1].strip()
        else:
            marker = "Pair to evaluate:\n"
            if marker in prompt:
                candidate = prompt.split(marker, maxsplit=1)[1].strip()
            else:
                start = prompt.rfind("{")
                if start < 0:
                    return {}
                candidate = prompt[start:].strip()

        if not candidate:
            return {}

        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            return {}


class JudgePipeline:
    def __init__(self, settings: Settings, audit_log_path: Path | None = None) -> None:
        self.settings = settings
        self.stats = JudgeStats()
        self.audit_log_path = audit_log_path or self._default_audit_log_path()
        self.audit_log_path.parent.mkdir(parents=True, exist_ok=True)
        self.client = self._build_client()

    def _build_client(self) -> BaseJudgeClient:
        if self.settings.resolved_backend == "anthropic":
            return AnthropicJudgeClient(self.settings)
        if self.settings.resolved_backend == "openai":
            return OpenAIJudgeClient(self.settings)
        if self.settings.resolved_backend == "gemini":
            return GeminiJudgeClient(self.settings)
        return MockJudgeClient()

    def _default_audit_log_path(self) -> Path:
        stamp = datetime.now(tz=UTC).strftime("%Y%m%d_%H%M%S")
        return self.settings.logs_dir / f"judge_audit_{stamp}.jsonl"

    def _log_event(self, payload: dict[str, Any]) -> None:
        payload["timestamp_utc"] = datetime.now(tz=UTC).isoformat()
        with self.audit_log_path.open("a", encoding="utf-8") as fp:
            fp.write(json.dumps(payload, ensure_ascii=True) + "\n")

    def _call_judge(self, prompt: str, case_id: str, mode: Literal["pointwise", "pairwise"], attempt: int) -> str:
        raw, in_tokens, out_tokens = self.client.judge(prompt)
        self.stats.api_calls += 1
        self.stats.input_tokens += in_tokens
        self.stats.output_tokens += out_tokens
        self._log_event(
            {
                "event": "judge_call",
                "case_id": case_id,
                "mode": mode,
                "attempt": attempt,
                "prompt": prompt,
                "raw_response": raw,
            }
        )
        return raw

    def judge_pointwise(self, case: dict[str, Any], mitigation: MitigationConfig, case_id: str) -> dict[str, Any]:
        prompt = build_pointwise_prompt(
            case,
            anti_verbosity=mitigation.anti_verbosity,
            grounding_required=mitigation.grounding_required,
            include_anchors=mitigation.include_anchors,
        )
        raw = self._call_judge(prompt, case_id, "pointwise", attempt=1)
        verdict, err = parse_verdict(raw, "pointwise")

        if verdict is None:
            repair_prompt = build_json_repair_prompt(raw, "pointwise")
            raw2 = self._call_judge(repair_prompt, case_id, "pointwise", attempt=2)
            verdict, err = parse_verdict(raw2, "pointwise")

        if verdict is None:
            self.stats.malformed_failures += 1
            self.stats.skipped_cases += 1
            self._log_event(
                {
                    "event": "case_skipped",
                    "case_id": case_id,
                    "mode": "pointwise",
                    "reason": err,
                }
            )
            return {"case_id": case_id, "skipped": True, "error": err}

        typed = verdict if isinstance(verdict, PointwiseVerdict) else PointwiseVerdict.model_validate(verdict)
        return {"case_id": case_id, "skipped": False, "verdict": typed.model_dump()}

    def judge_pairwise(
        self,
        case: dict[str, Any],
        mitigation: MitigationConfig,
        case_id: str,
        swap_order: bool = False,
    ) -> dict[str, Any]:
        prompt = build_pairwise_prompt(
            case,
            anti_verbosity=mitigation.anti_verbosity,
            grounding_required=mitigation.grounding_required,
            include_anchors=mitigation.include_anchors,
            swap_order=swap_order,
        )
        raw = self._call_judge(prompt, case_id, "pairwise", attempt=1)
        verdict, err = parse_verdict(raw, "pairwise")

        if verdict is None:
            repair_prompt = build_json_repair_prompt(raw, "pairwise")
            raw2 = self._call_judge(repair_prompt, case_id, "pairwise", attempt=2)
            verdict, err = parse_verdict(raw2, "pairwise")

        if verdict is None:
            self.stats.malformed_failures += 1
            self.stats.skipped_cases += 1
            self._log_event(
                {
                    "event": "case_skipped",
                    "case_id": case_id,
                    "mode": "pairwise",
                    "reason": err,
                }
            )
            return {"case_id": case_id, "skipped": True, "error": err}

        typed = verdict if isinstance(verdict, PairwiseVerdict) else PairwiseVerdict.model_validate(verdict)
        return {"case_id": case_id, "skipped": False, "swap_order": swap_order, "verdict": typed.model_dump()}


def aggregate_pointwise(results: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [row for row in results if not row.get("skipped")]
    skipped = [row for row in results if row.get("skipped")]

    if not valid:
        return {
            "total_cases": len(results),
            "evaluated_cases": 0,
            "skipped_cases": len(skipped),
            "pass_rate": 0.0,
            "mean_overall_score": 0.0,
            "mean_by_criterion": {key: 0.0 for key in DEFAULT_CRITERIA},
        }

    pass_rate = sum(1 for row in valid if row["verdict"]["pass_fail"] == "PASS") / len(valid)
    mean_overall = sum(float(row["verdict"]["overall_score"]) for row in valid) / len(valid)

    criterion_scores: dict[str, list[float]] = defaultdict(list)
    for row in valid:
        for key, value in row["verdict"]["criteria"].items():
            criterion_scores[key].append(float(value["score"]))

    mean_by_criterion = {
        key: round(sum(criterion_scores.get(key, [0.0])) / max(len(criterion_scores.get(key, [])), 1), 3)
        for key in DEFAULT_CRITERIA
    }

    return {
        "total_cases": len(results),
        "evaluated_cases": len(valid),
        "skipped_cases": len(skipped),
        "pass_rate": round(pass_rate, 3),
        "mean_overall_score": round(mean_overall, 3),
        "mean_by_criterion": mean_by_criterion,
    }


def aggregate_pairwise(results: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [row for row in results if not row.get("skipped")]
    skipped = [row for row in results if row.get("skipped")]
    wins = {"A": 0, "B": 0, "TIE": 0}

    for row in valid:
        wins[row["verdict"]["winner"]] += 1

    total = len(valid)
    win_rate_a = wins["A"] / total if total else 0.0
    win_rate_b = wins["B"] / total if total else 0.0

    declared_winner = "TIE"
    if wins["A"] > wins["B"]:
        declared_winner = "A"
    elif wins["B"] > wins["A"]:
        declared_winner = "B"

    return {
        "total_cases": len(results),
        "evaluated_cases": len(valid),
        "skipped_cases": len(skipped),
        "wins": wins,
        "win_rate_a": round(win_rate_a, 3),
        "win_rate_b": round(win_rate_b, 3),
        "declared_winner": declared_winner,
    }
