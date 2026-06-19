"""Evaluation runner for the Email Generation Assistant.

Implements the workflow from docs/evaluation_metrics.md:

  1. Load the test scenarios.
  2. Generate emails with Strategy A (baseline single prompt).
  3. Generate emails with Strategy B (advanced pipeline).
  4. Score each generated email with the three custom metrics.
  5. Store raw scores + justifications in JSON.
  6. Compute per-metric and overall averages.
  7. Print a side-by-side comparison.

Usage:
    poetry run python evaluate.py                 # all scenarios, both strategies
    poetry run python evaluate.py --limit 3       # first 3 scenarios
    poetry run python evaluate.py --strategy advanced
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import List, Optional, Tuple

from model_a_approach.generator import generate_email as generate_baseline_email
from model_b_approach.pipeline import run_pipeline
from src.metrics import score_output
from src.schemas import CheckerStatus

DATA_FILE = Path("data/test_scenarios.json")
RESULTS_FILE = Path("data/evaluation_results.json")

STRATEGY_BASELINE = "baseline_prompt"
STRATEGY_ADVANCED = "advanced_pipeline"


def baseline_generate(intent: str, key_facts: List[str], tone: str) -> str:
    """Strategy A: one naive LLM call, no input checking."""
    return generate_baseline_email(intent=intent, key_facts=key_facts, tone=tone)


def advanced_generate(intent: str, key_facts: List[str], tone: str):
    """Strategy B: the full pipeline. Returns (email, clarification, target)."""
    result = run_pipeline(intent=intent, key_facts=key_facts, tone=tone)
    if result.status == CheckerStatus.READY:
        return result.email, None, None
    target = result.checker_output.clarification_target
    return None, result.clarifying_question, (target.value if target else None)


def _ground_truth(scenario: dict):
    """Reference facts for the metrics: explicit ground truth if provided,
    otherwise all key facts are must-include and nothing is excluded."""
    must = scenario.get("must_include_facts", scenario["key_facts"])
    excluded = scenario.get("excluded_facts", [])
    return scenario["intent"], must, excluded


def _indent(text: str, prefix: str = "        ") -> str:
    return "\n".join(prefix + ln for ln in (text or "").splitlines())


def _expected_action(scenario: dict) -> Tuple[str, Optional[str]]:
    expected = (scenario.get("expected_behavior") or "").lower()
    if "status should be 'clarify'" in expected:
        if "clarification_target = 'intent'" in expected:
            return "clarification", "intent"
        if "clarification_target = 'facts'" in expected:
            return "clarification", "facts"
        return "clarification", None
    return "email", None


def _infer_output_kind(text: str) -> str:
    lowered = (text or "").strip().lower()
    if not lowered:
        return "clarification"

    email_markers = ("subject:", "dear ", "hi ", "hello ", "best,", "regards,", "sincerely,")
    if any(marker in lowered for marker in email_markers):
        return "email"

    clarification_markers = (
        "could you clarify",
        "please clarify",
        "what is the main goal",
        "which one",
        "what happened",
        "do you mean",
    )
    if "?" in lowered and any(marker in lowered for marker in clarification_markers):
        return "clarification"
    return "email"


def _log_scenario_header(scenario: dict) -> None:
    print("\n" + "=" * 72)
    print(f"SCENARIO {scenario['scenario_id']} — {scenario['scenario_name']} "
          f"[{scenario.get('category', '?')}]")
    print(f"  type       : {scenario.get('scenario_type', '')}")
    print(f"  test_focus : {scenario.get('test_focus', '')}")
    print(f"  tone       : {scenario['tone']}")
    print(f"  intent     : {scenario['intent']}")
    print(f"  key_facts  ({len(scenario['key_facts'])}):")
    for f in scenario["key_facts"]:
        print(f"      - {f}")
    print(f"  expected   : {scenario.get('expected_behavior', '')}")
    print("=" * 72)


def _log_email_result(strategy: str, rec: dict) -> None:
    j, d = rec["justification"], rec["details"]
    print(f"\n  [{strategy}]  ->  overall {rec['overall_score']}  "
          f"(F={rec['intent_fact_fidelity_score']} A={rec['ambiguity_handling_score']} "
          f"Q={rec['quality_delivery_score']})")
    print(f"  output kind   : {rec['output_kind']}")
    if rec["output_kind"] == "clarification":
        print("  clarification:")
        print(_indent(rec["output_text"]))
    else:
        print("  generated email:")
        print(_indent(rec["output_text"]))
    print(f"  - fidelity    ({rec['intent_fact_fidelity_score']}): {j['intent_fact_fidelity']}")
    if d.get("missing_facts"):
        print(f"        missing_facts     : {d['missing_facts']}")
    if d.get("hallucinated_content"):
        print(f"        hallucinated      : {d['hallucinated_content']}")
    if d.get("fidelity_issues"):
        print(f"        fidelity_issues   : {d['fidelity_issues']}")
    print(f"  - ambiguity   ({rec['ambiguity_handling_score']}): {j['ambiguity_handling']}")
    if d.get("ambiguity_notes"):
        print(f"        ambiguity_notes   : {d['ambiguity_notes']}")
    print(f"  - quality     ({rec['quality_delivery_score']}): {j['quality_delivery']}")
    if d.get("structure_issues"):
        print(f"        structure_issues  : {d['structure_issues']}")
    if d.get("quality_issues"):
        print(f"        quality_issues    : {d['quality_issues']}")


def evaluate_scenario(scenario: dict, strategies: List[str]) -> List[dict]:
    """Generate + score one scenario for the requested strategies, logging each
    result in full."""
    sid = scenario["scenario_id"]
    tone = scenario["tone"]
    canonical_intent, must_include, excluded = _ground_truth(scenario)
    expected_action, expected_target = _expected_action(scenario)
    records: List[dict] = []
    _log_scenario_header(scenario)

    for strategy in strategies:
        try:
            if strategy == STRATEGY_BASELINE:
                output_text = baseline_generate(scenario["intent"], scenario["key_facts"], tone)
                output_kind = _infer_output_kind(output_text)
                target = None
            else:
                email, clarification, target = advanced_generate(
                    scenario["intent"], scenario["key_facts"], tone
                )
                if email:
                    output_text = email
                    output_kind = "email"
                else:
                    output_text = clarification or ""
                    output_kind = "clarification"
        except Exception as exc:
            print(f"\n  [{strategy}]  GENERATION ERROR: {exc}")
            records.append(
                {"scenario_id": sid, "model_name": strategy, "produced": "error",
                 "error": str(exc)}
            )
            continue

        try:
            score = score_output(
                scenario_id=sid,
                model_name=strategy,
                output_text=output_text,
                output_kind=output_kind,
                raw_intent=scenario["intent"],
                raw_key_facts=scenario["key_facts"],
                canonical_intent=canonical_intent,
                must_include_facts=must_include,
                excluded_facts=excluded,
                requested_tone=tone,
                expected_behavior=scenario.get("expected_behavior", ""),
                expected_action=expected_action,
                expected_target=expected_target,
                actual_target=target,
            )
        except Exception as exc:
            # A grader failure is recorded as an error, never a fabricated score.
            print(f"\n  [{strategy}]  SCORING ERROR: {exc}")
            records.append(
                {"scenario_id": sid, "model_name": strategy, "produced": "scoring_error",
                 "output_text": output_text, "output_kind": output_kind, "error": str(exc),
                 "intent_fact_fidelity_score": None, "ambiguity_handling_score": None,
                 "quality_delivery_score": None, "overall_score": None}
            )
            continue

        rec = score.model_dump()
        rec["produced"] = output_kind
        rec["output_text"] = output_text
        rec["clarification_target"] = target
        records.append(rec)
        _log_email_result(strategy, rec)

    return records


def summarize(records: List[dict], strategies: List[str]) -> dict:
    """Per-strategy averages over all scenarios that produced a scored output."""
    summary = {}
    for strategy in strategies:
        scored = [r for r in records
                  if r["model_name"] == strategy and r.get("overall_score") is not None]
        if not scored:
            summary[strategy] = {"scored_count": 0}
            continue
        summary[strategy] = {
            "scored_count": len(scored),
            "avg_intent_fact_fidelity": round(
                mean(r["intent_fact_fidelity_score"] for r in scored), 2
            ),
            "avg_ambiguity_handling": round(
                mean(r["ambiguity_handling_score"] for r in scored), 2
            ),
            "avg_quality_delivery": round(
                mean(r["quality_delivery_score"] for r in scored), 2
            ),
            "model_average_score": round(mean(r["overall_score"] for r in scored), 2),
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the email-assistant evaluation.")
    parser.add_argument("--limit", type=int, default=None, help="evaluate only the first N scenarios")
    parser.add_argument(
        "--strategy", choices=["baseline", "advanced", "both"], default="both",
        help="which strategy/strategies to run",
    )
    parser.add_argument("--output", type=Path, default=RESULTS_FILE)
    args = parser.parse_args()

    strategies = {
        "baseline": [STRATEGY_BASELINE],
        "advanced": [STRATEGY_ADVANCED],
        "both": [STRATEGY_BASELINE, STRATEGY_ADVANCED],
    }[args.strategy]

    scenarios = json.loads(DATA_FILE.read_text(encoding="utf-8"))
    if args.limit:
        scenarios = scenarios[: args.limit]

    print(f"Evaluating {len(scenarios)} scenario(s) with strategies: {', '.join(strategies)}\n")

    all_records: List[dict] = []
    for scenario in scenarios:
        all_records.extend(evaluate_scenario(scenario, strategies))

    summary = summarize(all_records, strategies)

    output = {"summary": summary, "results": all_records}
    args.output.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 60)
    print("SUMMARY (averaged over scenarios that produced a scored output)")
    print("=" * 60)
    header = f"{'metric':<22}" + "".join(f"{s:>20}" for s in strategies)
    print(header)
    for metric in [
        "scored_count",
        "avg_intent_fact_fidelity",
        "avg_ambiguity_handling",
        "avg_quality_delivery",
        "model_average_score",
    ]:
        row = f"{metric:<22}"
        for s in strategies:
            row += f"{summary[s].get(metric, '-'):>20}"
        print(row)
    print(f"\nFull results written to {args.output}")


if __name__ == "__main__":
    main()
