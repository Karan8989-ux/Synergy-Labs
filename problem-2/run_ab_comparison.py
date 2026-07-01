from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from dotenv import load_dotenv

from judge.bias_checks import load_suite, run_position_bias_check
from judge.config import Settings
from judge.pipeline import JudgePipeline, MitigationConfig, aggregate_pairwise



def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run A/B pairwise comparison with position-bias mitigation")
    parser.add_argument(
        "--suite",
        default="test_suites/position_bias_suite.json",
        help="Pairwise suite containing model_output_a and model_output_b",
    )
    parser.add_argument("--out", default="reports/ab_report.json", help="Output report path")
    return parser.parse_args()



def main() -> None:
    load_dotenv()
    args = _parse_args()

    settings = Settings()
    pipeline = JudgePipeline(settings)
    suite = load_suite(Path(args.suite))

    baseline_rows = []
    for idx, case in enumerate(suite, start=1):
        case_id = case.get("id", f"ab_{idx}")
        baseline_rows.append(pipeline.judge_pairwise(case, MitigationConfig(), case_id=case_id))

    baseline_summary = aggregate_pairwise(baseline_rows)
    position_report = run_position_bias_check(pipeline, suite)

    mitigated_wins = position_report["mitigated_wins"]
    if mitigated_wins["A"] > mitigated_wins["B"]:
        mitigated_winner = "A"
    elif mitigated_wins["B"] > mitigated_wins["A"]:
        mitigated_winner = "B"
    else:
        mitigated_winner = "TIE"

    report = {
        "suite": args.suite,
        "backend": settings.resolved_backend,
        "judge_model": settings.judge_model,
        "generator_model": settings.generator_model,
        "baseline": baseline_summary,
        "position_bias_check": position_report,
        "declared_winner_after_mitigation": mitigated_winner,
        "justification": "Winner chosen only on non-flipped comparisons; flipped comparisons are marked inconclusive.",
        "judge_stats": asdict(pipeline.stats),
        "audit_log": str(pipeline.audit_log_path),
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report["baseline"], indent=2))
    print(json.dumps(report["position_bias_check"], indent=2))
    print(f"Report written to {out_path}")


if __name__ == "__main__":
    main()
