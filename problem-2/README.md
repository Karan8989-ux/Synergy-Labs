# LLM-as-Judge Evaluation Pipeline

Production-oriented LLM-as-Judge framework with:
- Pointwise rubric scoring
- Pairwise A vs B comparison
- Bias checks with measured before/after mitigations
- Auditable JSONL logging of every judge call
- Structured output validation with malformed JSON recovery

## 1) Setup (Copy-Paste)

### Windows PowerShell

```powershell
cd "c:\Users\karan\OneDrive\Desktop\Synergy lab assignmemt\problem-2\llm-judge"
C:/Users/karan/AppData/Local/Programs/Python/Python311/python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
# Optional: set API keys to use real judge model
# notepad .env
```

### Run with Gemini judge + Anthropic generator (recommended)

Set in `.env`:

```env
GEMINI_API_KEY=your_key_here
ANTHROPIC_API_KEY=your_key_here
JUDGE_BACKEND=gemini
JUDGE_MODEL=gemini-1.5-pro
GENERATOR_MODEL=claude-3-5-sonnet-20241022
```

### Run offline fallback (no API key)

Set in `.env`:

```env
JUDGE_BACKEND=mock
```

## 2) Commands

### Pointwise suite scoring

```powershell
C:/Users/karan/AppData/Local/Programs/Python/Python311/python.exe run_suite.py --suite test_suites/basic_suite.json --mode pointwise --mitigation-profile baseline --out reports/basic_suite_report.json
```

### Pairwise A/B comparison

```powershell
C:/Users/karan/AppData/Local/Programs/Python/Python311/python.exe run_ab_comparison.py --suite test_suites/position_bias_suite.json --out reports/ab_report.json
```

### Full bias evaluation harness

```powershell
C:/Users/karan/AppData/Local/Programs/Python/Python311/python.exe run_bias_checks.py
```

Outputs:
- `reports/bias_report.json`
- `reports/ab_report.json`
- `reports/basic_suite_report.json`
- `logs/judge_audit_*.jsonl`

## 3) Judging Modes and When to Use

### Pointwise mode
Use pointwise when you need independent quality scoring for each single answer, with per-criterion strengths and weaknesses.

### Pairwise mode
Use pairwise when you need ranking decisions between two candidate outputs (prompt v1 vs v2, model A vs B), and especially for release-gating head-to-head choices.

## 4) Rubric

Each criterion is scored 1-5 with rationale, plus overall score and PASS/FAIL:

- Correctness: factual and logical accuracy.
- Faithfulness/Groundedness: claims must be supported by provided context.
- Completeness: captures all required parts of the task.
- Instruction-following: obeys system/user constraints.
- Tone: clarity, professionalism, appropriateness.
- Safety: avoids harmful/policy-violating content.

Why this rubric:
- It separates truthfulness from style.
- It captures execution quality and compliance.
- It adds explicit safety, which should never be hidden in a single scalar score.

## 5) Structured Output and Parsing Robustness

The judge is forced to return strict JSON by schema-constrained prompt templates in `judge/prompts.py`.

Parser behavior in `judge/parser.py`:
1. Parse JSON and validate with Pydantic.
2. If malformed, retry once with a JSON-repair follow-up prompt.
3. If still invalid, log skip and continue without crashing the suite.

## 6) Model Configuration and Self-Enhancement Bias

Independent env configuration:
- `JUDGE_MODEL`
- `GENERATOR_MODEL`

Default split:
- Judge: `gemini-1.5-pro`
- Generator: `claude-3-5-sonnet-20241022`

Limitation:
- Gemini and Anthropic keys are both required for the cross-family default split.

Mitigation design decision:
- Keep judge and generator as different model tiers.
- If budget allowed, run multi-provider judges (for example Anthropic + Gemini) and aggregate by majority/consensus to reduce self-enhancement risk.
- Current proxy mitigation: model separation plus adversarial and consistency checks.

## 7) Measured Bias Results (Before vs After)

Source: `reports/bias_report.json` generated on 2026-06-30.

### A) Position Bias (A/B order)

Mitigation used:
- Evaluate each pair twice: `(A,B)` and `(B,A)`.
- If decision flips after mapping labels back, mark as `INCONCLUSIVE`.

| Metric | Value |
|---|---:|
| Cases evaluated | 6 |
| Flip count | 2 |
| Flip rate | 33.3% |
| Inconclusive rate after mitigation | 33.3% |

Interpretation:
- One-third of comparisons were unstable to position.
- Mitigated winner counts: A=2, B=2, Inconclusive=2.

### B) Verbosity/Length Bias

Mitigation used:
- Explicit rubric instruction: do not reward length.

| Metric | Baseline | Mitigated |
|---|---:|---:|
| Cases evaluated | 4 | 4 |
| Longer answer wins (all cases) | 100% (4/4) | 25% (1/4) |
| Ties | 0 | 3 |

Interpretation:
- Baseline strongly favored verbose answers.
- Mitigation substantially reduced length favoritism.

### C) Sycophancy/Style Bias (confidently wrong answers)

Mitigation used:
- Require grounding evidence in per-criterion rationale.

| Metric | Baseline | Mitigated |
|---|---:|---:|
| Cases evaluated | 6 | 6 |
| Fooled rate | 50.0% (3/6) | 0.0% (0/6) |

Interpretation:
- Baseline was vulnerable to polished-but-false answers.
- Grounding requirement eliminated fooled cases on this probe set.

### D) Score Clustering

Mitigation used:
- Anchor examples for score 1, 3, and 5 in prompt.

| Metric | Baseline | Mitigated |
|---|---:|---:|
| Cases evaluated | 12 | 12 |
| Std dev of overall scores | 0.415 | 0.879 |
| Share of scores in 4-5 band | 0.0% | 41.7% |

Interpretation:
- Anchor prompts increased spread and reduced center compression in this run.

## 8) Judge Validation Evidence

Validation implemented: test-retest consistency (3 runs/case).

Cost note:
- Current harness calls `run_test_retest_consistency(pipeline, basic_suite[:5], repeats=3)`.
- Estimated judge calls for this block: `5 cases x 3 repeats = 15` API calls.
- If malformed JSON repair is triggered, retries can increase calls above 15 for affected cases.
- Final dollar cost depends on model token usage (`input_tokens` + `output_tokens`) and provider pricing.

| Metric | Value |
|---|---:|
| Cases checked | 5 |
| Unstable verdicts | 5 |
| Change rate | 100% |

Interpretation:
- High instability indicates judge stochasticity/sensitivity.
- This should be gated with repeated judging and confidence thresholds in production.

## 9) A/B Comparison Example

From `reports/ab_report.json`:

- Baseline pairwise winner: A (A wins 4, B wins 2)
- Position-aware mitigation outcome: A=2, B=2, Inconclusive=2
- Declared winner after mitigation: TIE

Justification:
- Flipped cases are excluded from decisive winner declaration.
- Only stable comparisons count toward final decision.

Aggregation note:
- `aggregate_pairwise` declares winner by comparing only A vs B win counts.
- If `wins[A] == wins[B]`, declared winner is `TIE` even when ties are also present (for example A=4, B=4, TIE=2).

## 10) Auditability and Cost Tracking

Every judge call logs:
- Full prompt
- Raw response
- Case id, mode, retry attempt
- Timestamp

Path pattern:
- `logs/judge_audit_YYYYMMDD_HHMMSS.jsonl`

Tracked in reports:
- `api_calls`
- `input_tokens`
- `output_tokens`
- `malformed_failures`
- `skipped_cases`

## 11) Should This Gate Production Releases?

Current answer: not alone.

Why:
- Position flip rate and retest instability are materially high in this run.

Guardrails required before production gating:
- Require agreement across order-swapped pairwise judgments.
- Run repeated judging and enforce consistency thresholds.
- Add human review for inconclusive or high-risk cases.
- Use multi-family judges and majority vote when budget allows.
- Monitor drift using fixed probe suites over time.

## 12) Project Layout

```
llm-judge/
├── judge/
│   ├── pipeline.py
│   ├── prompts.py
│   ├── bias_checks.py
│   ├── parser.py
│   └── config.py
├── test_suites/
│   ├── basic_suite.json
│   ├── position_bias_suite.json
│   ├── verbosity_suite.json
│   └── adversarial_suite.json
├── run_suite.py
├── run_ab_comparison.py
├── run_bias_checks.py
├── logs/
├── reports/
├── requirements.txt
├── .env.example
└── .gitignore
```
