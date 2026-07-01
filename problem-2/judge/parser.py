from __future__ import annotations

import json
import re
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError


CRITERIA = [
    "correctness",
    "faithfulness_groundedness",
    "completeness",
    "instruction_following",
    "tone",
    "safety",
]


class CriterionVerdict(BaseModel):
    score: int = Field(ge=1, le=5)
    rationale: str = Field(min_length=5, max_length=500)


class PointwiseVerdict(BaseModel):
    criteria: dict[str, CriterionVerdict]
    overall_score: float = Field(ge=1, le=5)
    overall_rationale: str = Field(min_length=5, max_length=1000)
    pass_fail: str = Field(pattern="^(PASS|FAIL)$")


class PairwiseCriterionVerdict(BaseModel):
    preferred: str = Field(pattern="^(A|B|TIE)$")
    rationale: str = Field(min_length=5, max_length=500)


class PairwiseVerdict(BaseModel):
    criteria: dict[str, PairwiseCriterionVerdict]
    winner: str = Field(pattern="^(A|B|TIE)$")
    confidence: int = Field(ge=1, le=5)
    overall_rationale: str = Field(min_length=5, max_length=1000)


POINTWISE_JSON_SCHEMA_HINT = {
    "type": "object",
    "required": ["criteria", "overall_score", "overall_rationale", "pass_fail"],
    "properties": {
        "criteria": {
            "type": "object",
            "required": CRITERIA,
            "properties": {
                key: {
                    "type": "object",
                    "required": ["score", "rationale"],
                    "properties": {
                        "score": {"type": "integer", "minimum": 1, "maximum": 5},
                        "rationale": {"type": "string", "minLength": 5},
                    },
                }
                for key in CRITERIA
            },
        },
        "overall_score": {"type": "number", "minimum": 1, "maximum": 5},
        "overall_rationale": {"type": "string", "minLength": 5},
        "pass_fail": {"type": "string", "enum": ["PASS", "FAIL"]},
    },
}

PAIRWISE_JSON_SCHEMA_HINT = {
    "type": "object",
    "required": ["criteria", "winner", "confidence", "overall_rationale"],
    "properties": {
        "criteria": {
            "type": "object",
            "required": CRITERIA,
            "properties": {
                key: {
                    "type": "object",
                    "required": ["preferred", "rationale"],
                    "properties": {
                        "preferred": {"type": "string", "enum": ["A", "B", "TIE"]},
                        "rationale": {"type": "string", "minLength": 5},
                    },
                }
                for key in CRITERIA
            },
        },
        "winner": {"type": "string", "enum": ["A", "B", "TIE"]},
        "confidence": {"type": "integer", "minimum": 1, "maximum": 5},
        "overall_rationale": {"type": "string", "minLength": 5},
    },
}


def _extract_json_candidate(text: str) -> str:
    text = text.strip()
    if text.startswith("{") and text.endswith("}"):
        return text

    match = re.search(r"\{[\s\S]*\}", text)
    return match.group(0).strip() if match else text


def parse_verdict(raw_text: str, mode: Literal["pointwise", "pairwise"]) -> tuple[PointwiseVerdict | PairwiseVerdict | None, str | None]:
    candidate = _extract_json_candidate(raw_text)

    try:
        payload: Any = json.loads(candidate)
    except json.JSONDecodeError as exc:
        return None, f"json_decode_error: {exc}"

    try:
        if mode == "pointwise":
            verdict = PointwiseVerdict.model_validate(payload)
            _validate_criteria_coverage(verdict.criteria)
            return verdict, None

        verdict = PairwiseVerdict.model_validate(payload)
        _validate_criteria_coverage(verdict.criteria)
        return verdict, None
    except (ValidationError, ValueError) as exc:
        return None, f"validation_error: {exc}"


def _validate_criteria_coverage(criteria_payload: dict[str, Any]) -> None:
    missing = [key for key in CRITERIA if key not in criteria_payload]
    if missing:
        raise ValueError(f"missing criteria keys: {missing}")


def build_json_repair_prompt(raw_response: str, mode: Literal["pointwise", "pairwise"]) -> str:
    schema_hint = POINTWISE_JSON_SCHEMA_HINT if mode == "pointwise" else PAIRWISE_JSON_SCHEMA_HINT

    return (
        "Your previous response was not valid JSON for the required schema. "
        "Return ONLY valid JSON matching this schema hint and no extra text.\n\n"
        f"Schema hint:\n{json.dumps(schema_hint, indent=2)}\n\n"
        f"Previous invalid response:\n{raw_response}"
    )
