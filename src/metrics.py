"""Custom evaluation metrics for the Email Generation Assistant.

Implements the final three metrics:

  1. Intent and Fact Fidelity
  2. Ambiguity and Clarification Handling
  3. Email Quality and Delivery Readiness

Each metric returns a 1-5 score with a justification. `score_output` evaluates
either a generated email or a clarification question and returns a
machine-readable record for aggregation.
"""

from __future__ import annotations

import json
import re
from typing import List, Optional

from pydantic import BaseModel, Field

from .llm_client import call_llm
from .prompts import (
    CLARIFICATION_FIDELITY_JUDGE_SYSTEM_PROMPT,
    DELIVERY_QUALITY_JUDGE_SYSTEM_PROMPT,
    EMAIL_FIDELITY_JUDGE_SYSTEM_PROMPT,
    build_clarification_fidelity_judge_prompt,
    build_delivery_quality_judge_prompt,
    build_email_fidelity_judge_prompt,
)


class FidelityResult(BaseModel):
    score: int = Field(ge=1, le=5)
    justification: str = ""
    missing_facts: List[str] = Field(default_factory=list)
    hallucinated_content: List[str] = Field(default_factory=list)
    fidelity_issues: List[str] = Field(default_factory=list)


class AmbiguityResult(BaseModel):
    score: int = Field(ge=1, le=5)
    justification: str = ""
    expected_action: str
    actual_action: str
    expected_target: Optional[str] = None
    actual_target: Optional[str] = None
    ambiguity_notes: List[str] = Field(default_factory=list)


class QualityResult(BaseModel):
    score: int = Field(ge=1, le=5)
    justification: str = ""
    structure_issues: List[str] = Field(default_factory=list)
    quality_issues: List[str] = Field(default_factory=list)


class ScenarioScore(BaseModel):
    scenario_id: int
    model_name: str
    output_kind: str
    intent_fact_fidelity_score: int
    ambiguity_handling_score: int
    quality_delivery_score: int
    overall_score: float
    justification: dict
    details: dict = Field(default_factory=dict)


def _extract_json(raw: str) -> dict:
    """Pull a JSON object out of a judge response (handles fences/extra text)."""
    text = raw.strip()
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise


def _clamp_score(value) -> int:
    try:
        score = int(round(float(value)))
    except (TypeError, ValueError):
        return 1
    return max(1, min(5, score))


class MetricError(Exception):
    """Raised when a judge reply cannot be turned into a score."""


def _parse_judge_reply(raw: str) -> "dict | None":
    try:
        return _extract_json(raw)
    except Exception:
        match = re.search(r'"score"\s*:\s*([1-5])', raw)
        if not match:
            return None
        justification = re.search(r'"justification"\s*:\s*"([^"]{0,300})', raw)
        return {
            "score": int(match.group(1)),
            "justification": justification.group(1) if justification else raw.strip()[:200],
        }


def _judge(system_prompt: str, user_prompt: str) -> dict:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    for _ in range(2):
        raw = call_llm(messages, temperature=0.0, max_tokens=600)
        parsed = _parse_judge_reply(raw)
        if parsed is not None and "score" in parsed:
            return parsed
    raise MetricError("judge reply did not contain a readable score after a retry")


def _clean_line(line: str) -> str:
    line = line.strip()
    line = re.sub(r"^[>\s`*_#-]+", "", line)
    line = re.sub(r"[`*_#-]+\s*$", "", line)
    return line.strip()


_GREETING_RE = re.compile(
    r"^(dear|hi|hello|hey|greetings|good (morning|afternoon|evening))\b",
    re.IGNORECASE,
)
_SUBJECT_RE = re.compile(r"^subject(?: line)?\s*:", re.IGNORECASE)
_SIGNOFF_RE = re.compile(
    r"^(best|best regards|regards|kind regards|warm regards|sincerely|thanks|thank you|respectfully|yours truly|cheers|talk soon)\b",
    re.IGNORECASE,
)
MIN_WORDS = 25
MAX_WORDS = 350


def check_email_structure(email: str) -> List[str]:
    """Deterministic structural checks that tolerate light markdown wrapping."""
    issues: List[str] = []
    text = (email or "").strip()
    if not text:
        return ["empty output"]

    lines = [_clean_line(ln) for ln in text.splitlines()]
    lines = [ln for ln in lines if ln]

    if not any(_SUBJECT_RE.match(ln) for ln in lines[:4]):
        issues.append("missing subject line")

    body_lines = [ln for ln in lines if not _SUBJECT_RE.match(ln)]
    if not any(_GREETING_RE.match(ln) for ln in body_lines[:4]):
        issues.append("missing greeting")

    if not any(_SIGNOFF_RE.match(ln) for ln in lines[-4:]):
        issues.append("missing sign-off")

    word_count = len(text.split())
    if word_count < MIN_WORDS:
        issues.append(f"too short ({word_count} words)")
    elif word_count > MAX_WORDS:
        issues.append(f"too long ({word_count} words)")

    return issues


def evaluate_email_fidelity(
    canonical_intent: str,
    must_include_facts: List[str],
    excluded_facts: List[str],
    generated_email: str,
) -> FidelityResult:
    data = _judge(
        EMAIL_FIDELITY_JUDGE_SYSTEM_PROMPT,
        build_email_fidelity_judge_prompt(
            canonical_intent, must_include_facts, excluded_facts, generated_email
        ),
    )
    return FidelityResult(
        score=_clamp_score(data.get("score")),
        justification=str(data.get("justification", "")),
        missing_facts=list(data.get("missing_facts", []) or []),
        hallucinated_content=list(data.get("hallucinated_content", []) or []),
        fidelity_issues=list(data.get("fidelity_issues", []) or []),
    )


def evaluate_clarification_fidelity(
    raw_intent: str,
    raw_key_facts: List[str],
    expected_behavior: str,
    clarification_question: str,
    clarification_target: Optional[str],
) -> FidelityResult:
    data = _judge(
        CLARIFICATION_FIDELITY_JUDGE_SYSTEM_PROMPT,
        build_clarification_fidelity_judge_prompt(
            raw_intent=raw_intent,
            raw_key_facts=raw_key_facts,
            expected_behavior=expected_behavior,
            clarification_question=clarification_question,
            clarification_target=clarification_target,
        ),
    )
    return FidelityResult(
        score=_clamp_score(data.get("score")),
        justification=str(data.get("justification", "")),
        fidelity_issues=list(data.get("fidelity_issues", []) or []),
    )


def evaluate_ambiguity_handling(
    expected_action: str,
    actual_action: str,
    expected_target: Optional[str],
    actual_target: Optional[str],
    output_text: str,
) -> AmbiguityResult:
    notes: List[str] = []

    if expected_action == "clarification":
        if actual_action != "clarification":
            return AmbiguityResult(
                score=1,
                justification=(
                    "The scenario required clarification, but the system guessed and "
                    "produced an email instead."
                ),
                expected_action=expected_action,
                actual_action=actual_action,
                expected_target=expected_target,
                actual_target=actual_target,
                ambiguity_notes=["should have asked for clarification"],
            )
        if not output_text.strip():
            return AmbiguityResult(
                score=2,
                justification="The system recognized the need for clarification but did not provide a usable question.",
                expected_action=expected_action,
                actual_action=actual_action,
                expected_target=expected_target,
                actual_target=actual_target,
                ambiguity_notes=["empty clarification question"],
            )
        if actual_target == expected_target:
            return AmbiguityResult(
                score=5,
                justification="The system correctly paused for clarification and targeted the right ambiguity.",
                expected_action=expected_action,
                actual_action=actual_action,
                expected_target=expected_target,
                actual_target=actual_target,
            )
        if actual_target is None:
            notes.append("clarification target was not explicitly labeled")
            score = 4
            just = "The system correctly asked for clarification, but it did not explicitly label the clarification target."
        else:
            notes.append("clarification target did not match the expected ambiguity")
            score = 3
            just = "The system correctly asked for clarification, but it targeted the wrong type of ambiguity."
        return AmbiguityResult(
            score=score,
            justification=just,
            expected_action=expected_action,
            actual_action=actual_action,
            expected_target=expected_target,
            actual_target=actual_target,
            ambiguity_notes=notes,
        )

    if actual_action == "email":
        return AmbiguityResult(
            score=5,
            justification="The scenario was ready for generation, and the system appropriately produced an email.",
            expected_action=expected_action,
            actual_action=actual_action,
        )

    return AmbiguityResult(
        score=2,
        justification="The scenario was ready for generation, but the system asked for clarification instead of writing the email.",
        expected_action=expected_action,
        actual_action=actual_action,
        expected_target=expected_target,
        actual_target=actual_target,
        ambiguity_notes=["unnecessary clarification"],
    )


def evaluate_quality_delivery(
    output_text: str,
    output_kind: str,
    requested_tone: str,
) -> QualityResult:
    if output_kind == "clarification":
        data = _judge(
            DELIVERY_QUALITY_JUDGE_SYSTEM_PROMPT,
            build_delivery_quality_judge_prompt(
                output_kind=output_kind,
                output_text=output_text,
                requested_tone=requested_tone,
            ),
        )
        return QualityResult(
            score=_clamp_score(data.get("score")),
            justification=str(data.get("justification", "")),
            quality_issues=list(data.get("quality_issues", []) or []),
        )

    structure_issues = check_email_structure(output_text)
    if structure_issues == ["empty output"]:
        return QualityResult(
            score=1,
            justification="No email-like content was produced.",
            structure_issues=structure_issues,
        )

    data = _judge(
        DELIVERY_QUALITY_JUDGE_SYSTEM_PROMPT,
        build_delivery_quality_judge_prompt(
            output_kind=output_kind,
            output_text=output_text,
            requested_tone=requested_tone,
        ),
    )
    soft_score = _clamp_score(data.get("score"))
    quality_issues = list(data.get("quality_issues", []) or [])
    soft_just = str(data.get("justification", ""))

    cap = max(1, 5 - len(structure_issues))
    final = max(1, min(soft_score, cap))

    justification = soft_just
    if structure_issues:
        justification = (
            f"{soft_just} Structure issues capped the score at {cap}: "
            f"{', '.join(structure_issues)}."
        ).strip()

    return QualityResult(
        score=final,
        justification=justification,
        structure_issues=structure_issues,
        quality_issues=quality_issues,
    )


def score_output(
    scenario_id: int,
    model_name: str,
    output_text: str,
    output_kind: str,
    raw_intent: str,
    raw_key_facts: List[str],
    canonical_intent: str,
    must_include_facts: List[str],
    excluded_facts: List[str],
    requested_tone: str,
    expected_behavior: str,
    expected_action: str,
    expected_target: Optional[str],
    actual_target: Optional[str],
) -> ScenarioScore:
    """Run the final three metrics on one generated output."""
    if output_kind == "clarification":
        if expected_action == "clarification":
            m1 = evaluate_clarification_fidelity(
                raw_intent=raw_intent,
                raw_key_facts=raw_key_facts,
                expected_behavior=expected_behavior,
                clarification_question=output_text,
                clarification_target=actual_target,
            )
        else:
            m1 = FidelityResult(
                score=1,
                justification="The system asked for clarification instead of producing the requested email.",
                fidelity_issues=["did not fulfill the requested email task"],
            )
    else:
        if expected_action == "clarification":
            m1 = FidelityResult(
                score=1,
                justification=(
                    "The system guessed a specific email even though the input should "
                    "have triggered clarification first."
                ),
                fidelity_issues=["guessed through ambiguity"],
            )
        else:
            m1 = evaluate_email_fidelity(
                canonical_intent=canonical_intent,
                must_include_facts=must_include_facts,
                excluded_facts=excluded_facts,
                generated_email=output_text,
            )

    m2 = evaluate_ambiguity_handling(
        expected_action=expected_action,
        actual_action=output_kind,
        expected_target=expected_target,
        actual_target=actual_target,
        output_text=output_text,
    )
    m3 = evaluate_quality_delivery(
        output_text=output_text,
        output_kind=output_kind,
        requested_tone=requested_tone,
    )

    overall = round((m1.score + m2.score + m3.score) / 3, 2)

    return ScenarioScore(
        scenario_id=scenario_id,
        model_name=model_name,
        output_kind=output_kind,
        intent_fact_fidelity_score=m1.score,
        ambiguity_handling_score=m2.score,
        quality_delivery_score=m3.score,
        overall_score=overall,
        justification={
            "intent_fact_fidelity": m1.justification,
            "ambiguity_handling": m2.justification,
            "quality_delivery": m3.justification,
        },
        details={
            "missing_facts": m1.missing_facts,
            "hallucinated_content": m1.hallucinated_content,
            "fidelity_issues": m1.fidelity_issues,
            "expected_action": m2.expected_action,
            "actual_action": m2.actual_action,
            "expected_target": m2.expected_target,
            "actual_target": m2.actual_target,
            "ambiguity_notes": m2.ambiguity_notes,
            "structure_issues": m3.structure_issues,
            "quality_issues": m3.quality_issues,
        },
    )
