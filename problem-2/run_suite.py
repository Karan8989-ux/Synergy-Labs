from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from judge.bias_checks import load_suite
from judge.config import Settings
from judge.pipeline import (
    MitigationConfig,
    JudgePipeline,
    aggregate_pairwise,
    aggregate_pointwise,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run an LLM-as-judge suite")
    parser.add_argument("--suite", required=True, help="Path to suite JSON/YAML")
    parser.add_argument("--mode", choices=["pointwise", "pairwise", "both"], default="pointwise")
    parser.add_argument("--mitigation-profile", choices=["baseline", "mitigated"], default="baseline")
    parser.add_argument("--out", default="reports/suite_report.json", help="Output report path")
    return parser.parse_args()


def _mitigation_from_profile(profile: str) -> MitigationConfig:
    if profile == "mitigated":
        return MitigationConfig(anti_verbosity=True, grounding_required=True, include_anchors=True)
    return MitigationConfig()


def _pointwise_run(pipeline: JudgePipeline, cases: list[dict[str, Any]], mitigation: MitigationConfig) -> dict[str, Any]:
    rows = []
    for idx, case in enumerate(cases, start=1):
        case_id = case.get("id", f"point_{idx}")
        rows.append(pipeline.judge_pointwise(case, mitigation, case_id))
    return {"results": rows, "summary": aggregate_pointwise(rows)}


def _pairwise_run(pipeline: JudgePipeline, cases: list[dict[str, Any]], mitigation: MitigationConfig) -> dict[str, Any]:
    rows = []
    for idx, case in enumerate(cases, start=1):
        case_id = case.get("id", f"pair_{idx}")
        rows.append(pipeline.judge_pairwise(case, mitigation, case_id))
    return {"results": rows, "summary": aggregate_pairwise(rows)}


def main() -> None:
    load_dotenv()
    args = _parse_args()

    suite_path = Path(args.suite)
    cases = load_suite(suite_path)

    settings = Settings()
    pipeline = JudgePipeline(settings)
    mitigation = _mitigation_from_profile(args.mitigation_profile)

    report: dict[str, Any] = {
        "suite": str(suite_path),
        "mode": args.mode,
        "mitigation_profile": args.mitigation_profile,
        "judge_model": settings.judge_model,
        "generator_model": settings.generator_model,
        "backend": settings.resolved_backend,
    }

    if args.mode in {"pointwise", "both"}:
        report["pointwise"] = _pointwise_run(pipeline, cases, mitigation)

    if args.mode in {"pairwise", "both"}:
        report["pairwise"] = _pairwise_run(pipeline, cases, mitigation)

    report["judge_stats"] = asdict(pipeline.stats)
    report["audit_log"] = str(pipeline.audit_log_path)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report["judge_stats"], indent=2))
    print(f"Report written to {out_path}")


if __name__ == "__main__":
    main()
