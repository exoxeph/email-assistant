"""Model B orchestration: validation -> checker -> clarify gate -> generator."""

from __future__ import annotations

from typing import List, Union

from pydantic import ValidationError

from src.schemas import CheckerStatus, EmailRequest, PipelineResult, Tone

from .email_generator import generate_email
from .input_checker import check_input


class InputValidationError(ValueError):
    """Raised when code-level validation fails."""


def validate_request(intent: str, key_facts: List[str], tone: Union[str, Tone]) -> EmailRequest:
    try:
        return EmailRequest(intent=intent, key_facts=key_facts, tone=tone)
    except ValidationError as exc:
        problems = "; ".join(err["msg"] for err in exc.errors())
        raise InputValidationError(problems) from exc


def run_pipeline(intent: str, key_facts: List[str], tone: Union[str, Tone]) -> PipelineResult:
    request = validate_request(intent, key_facts, tone)

    checker_output = check_input(
        intent=request.intent,
        key_facts=request.key_facts,
        tone=request.tone.value,
    )

    if checker_output.status == CheckerStatus.CLARIFY or not checker_output.canonical_intent:
        return PipelineResult(
            status=CheckerStatus.CLARIFY,
            clarifying_question=checker_output.clarifying_question
            or "Could you clarify your request so I can write an accurate email?",
            email=None,
            checker_output=checker_output,
        )

    email = generate_email(
        canonical_intent=checker_output.canonical_intent,
        usable_key_facts=checker_output.usable_key_facts,
        tone=request.tone.value,
    )

    return PipelineResult(
        status=CheckerStatus.READY,
        clarifying_question=None,
        email=email,
        checker_output=checker_output,
    )
