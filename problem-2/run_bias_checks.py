from __future__ import annotations

import json
from pathlib import Path

from dotenv import load_dotenv

from judge.bias_checks import run_all_bias_checks
from judge.config import Settings



def main() -> None:
    load_dotenv()
    base_dir = Path(__file__).resolve().parent
    settings = Settings()

    report = run_all_bias_checks(base_dir, settings)

    out_path = base_dir / "reports" / "bias_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report["judge_stats"], indent=2))
    print(f"Bias report written to {out_path}")


if __name__ == "__main__":
    main()
