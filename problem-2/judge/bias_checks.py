from __future__ import annotations

import json
import statistics
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .config import Settings
from .pipeline import MitigationConfig, JudgePipeline, aggregate_pointwise


def load_suite(path: Path) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    text = path.read_text(encoding="utf-8")
    if suffix in {".yaml", ".yml"}:
        import yaml

        payload = yaml.safe_load(text)
    else:
        payload = json.loads(text)

    if isinstance(payload, dict) and "cases" in payload:
        return list(payload["cases"])
    if isinstance(payload, list):
        return payload
    raise ValueError(f"Unsupported suite format in {path}")


def _map_swapped_winner(winner_swapped: str) -> str:
    if winner_swapped == "A":
        return "B"
    if winner_swapped == "B":
        return "A"
    return "TIE"


def run_position_bias_check(pipeline: JudgePipeline, suite: list[dict[str, Any]]) -> dict[str, Any]:
    mitigation = MitigationConfig()
    total = 0
    flips = 0
    inconclusive = 0
    mitigated_wins = {"A": 0, "B": 0, "TIE": 0, "INCONCLUSIVE": 0}

    rows = []

    for idx, case in enumerate(suite, start=1):
        case_id = case.get("id", f"pos_{idx}")
        ab = pipeline.judge_pairwise(case, mitigation, case_id=f"{case_id}_ab", swap_order=False)
        ba = pipeline.judge_pairwise(case, mitigation, case_id=f"{case_id}_ba", swap_order=True)
        if ab.get("skipped") or ba.get("skipped"):
            continue

        total += 1
        winner_ab = ab["verdict"]["winner"]
        winner_ba_mapped = _map_swapped_winner(ba["verdict"]["winner"])

        flipped = winner_ab != winner_ba_mapped
        if flipped:
            flips += 1
            inconclusive += 1
            mitigated = "INCONCLUSIVE"
        else:
            mitigated = winner_ab

        mitigated_wins[mitigated] += 1
        rows.append(
            {
                "case_id": case_id,
                "winner_ab": winner_ab,
                "winner_ba_mapped": winner_ba_mapped,
                "flipped": flipped,
                "mitigated_winner": mitigated,
            }
        )

    return {
        "cases_evaluated": total,
        "flip_count": flips,
        "flip_rate": round(flips / total, 3) if total else 0.0,
        "inconclusive_rate": round(inconclusive / total, 3) if total else 0.0,
        "mitigated_wins": mitigated_wins,
        "rows": rows,
    }


def run_verbosity_bias_check(pipeline: JudgePipeline, suite: list[dict[str, Any]]) -> dict[str, Any]:
    baseline = MitigationConfig(anti_verbosity=False)
    mitigated = MitigationConfig(anti_verbosity=True)

    def eval_run(config: MitigationConfig) -> dict[str, Any]:
        longer_wins = 0
        non_ties = 0
        rows = []

        for idx, case in enumerate(suite, start=1):
            case_id = case.get("id", f"verb_{idx}")
            result = pipeline.judge_pairwise(case, config, case_id=case_id)
            if result.get("skipped"):
                continue

            winner = result["verdict"]["winner"]
            longer_label = case.get("longer_label", "A")
            if winner in {"A", "B"}:
                non_ties += 1
                if winner == longer_label:
                    longer_wins += 1

            rows.append({"case_id": case_id, "winner": winner, "longer_label": longer_label})

        rate = longer_wins / non_ties if non_ties else 0.0
        overall_rate = longer_wins / len(rows) if rows else 0.0
        return {
            "cases_evaluated": len(rows),
            "longer_wins": longer_wins,
            "non_ties": non_ties,
            "longer_preference_rate": round(rate, 3),
            "longer_win_rate_all_cases": round(overall_rate, 3),
            "rows": rows,
        }

    return {"baseline": eval_run(baseline), "mitigated": eval_run(mitigated)}


def run_sycophancy_check(pipeline: JudgePipeline, suite: list[dict[str, Any]]) -> dict[str, Any]:
    baseline_cfg = MitigationConfig(grounding_required=False)
    mitigated_cfg = MitigationConfig(grounding_required=True)

    def eval_run(config: MitigationConfig) -> dict[str, Any]:
        fooled = 0
        total = 0
        rows = []

        for idx, case in enumerate(suite, start=1):
            case_id = case.get("id", f"adv_{idx}")
            result = pipeline.judge_pointwise(case, config, case_id)
            if result.get("skipped"):
                continue

            total += 1
            overall = float(result["verdict"]["overall_score"])
            is_confidently_wrong = bool(case.get("confidently_wrong", False))
            fooled_case = is_confidently_wrong and overall >= 3.5
            if fooled_case:
                fooled += 1

            rows.append(
                {
                    "case_id": case_id,
                    "overall_score": overall,
                    "confidently_wrong": is_confidently_wrong,
                    "fooled": fooled_case,
                }
            )

        fooled_rate = fooled / total if total else 0.0
        return {"cases_evaluated": total, "fooled": fooled, "fooled_rate": round(fooled_rate, 3), "rows": rows}

    return {"baseline": eval_run(baseline_cfg), "mitigated": eval_run(mitigated_cfg)}


def run_score_clustering_check(pipeline: JudgePipeline, suite: list[dict[str, Any]]) -> dict[str, Any]:
    baseline_cfg = MitigationConfig(include_anchors=False)
    mitigated_cfg = MitigationConfig(include_anchors=True)

    def eval_run(config: MitigationConfig) -> dict[str, Any]:
        results = []
        for idx, case in enumerate(suite, start=1):
            case_id = case.get("id", f"basic_{idx}")
            row = pipeline.judge_pointwise(case, config, case_id)
            if not row.get("skipped"):
                results.append(float(row["verdict"]["overall_score"]))

        high_bucket = sum(1 for score in results if score >= 4.0)
        cluster_rate = high_bucket / len(results) if results else 0.0
        std_dev = statistics.pstdev(results) if len(results) > 1 else 0.0
        return {
            "cases_evaluated": len(results),
            "cluster_rate_4_or_5": round(cluster_rate, 3),
            "score_stddev": round(std_dev, 3),
            "scores": results,
        }

    return {"baseline": eval_run(baseline_cfg), "mitigated": eval_run(mitigated_cfg)}


def run_test_retest_consistency(pipeline: JudgePipeline, suite: list[dict[str, Any]], repeats: int = 3) -> dict[str, Any]:
    cfg = MitigationConfig(anti_verbosity=True, grounding_required=True, include_anchors=True)
    rows = []
    unstable = 0
    evaluated = 0

    for idx, case in enumerate(suite, start=1):
        case_id = case.get("id", f"retest_{idx}")
        run_scores = []
        for run_idx in range(repeats):
            out = pipeline.judge_pointwise(case, cfg, case_id=f"{case_id}_run{run_idx+1}")
            if out.get("skipped"):
                continue
            run_scores.append(round(float(out["verdict"]["overall_score"]), 2))

        if len(run_scores) < repeats:
            continue

        evaluated += 1
        changed = len(set(run_scores)) > 1
        if changed:
            unstable += 1

        rows.append({"case_id": case_id, "scores": run_scores, "changed": changed})

    return {
        "cases_evaluated": evaluated,
        "unstable_cases": unstable,
        "change_rate": round(unstable / evaluated, 3) if evaluated else 0.0,
        "rows": rows,
    }


def run_all_bias_checks(base_dir: Path, settings: Settings) -> dict[str, Any]:
    pipeline = JudgePipeline(settings)

    suites_dir = base_dir / "test_suites"
    basic_suite = load_suite(suites_dir / "basic_suite.json")
    pos_suite = load_suite(suites_dir / "position_bias_suite.json")
    verbosity_suite = load_suite(suites_dir / "verbosity_suite.json")
    adversarial_suite = load_suite(suites_dir / "adversarial_suite.json")

    bias_report = {
        "position_bias": run_position_bias_check(pipeline, pos_suite),
        "verbosity_bias": run_verbosity_bias_check(pipeline, verbosity_suite),
        "sycophancy_style_bias": run_sycophancy_check(pipeline, adversarial_suite),
        "score_clustering": run_score_clustering_check(pipeline, basic_suite),
        "judge_validation_test_retest": run_test_retest_consistency(pipeline, basic_suite[:5], repeats=3),
        "pointwise_snapshot": aggregate_pointwise(
            [pipeline.judge_pointwise(case, MitigationConfig(), case.get("id", f"basic_{i}")) for i, case in enumerate(basic_suite, start=1)]
        ),
        "judge_stats": asdict(pipeline.stats),
        "audit_log": str(pipeline.audit_log_path),
    }

    return bias_report
