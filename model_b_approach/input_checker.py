"""Model B stage 1: input checker LLM."""

from __future__ import annotations

import json
import re
from typing import List

from pydantic import ValidationError

from src.llm_client import call_llm
from src.schemas import CheckerOutput, CheckerStatus

from .prompts import INPUT_CHECKER_SYSTEM_PROMPT, build_input_checker_user_prompt


def _extract_json(raw: str) -> dict:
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


def check_input(intent: str, key_facts: List[str], tone: str) -> CheckerOutput:
    messages = [
        {"role": "system", "content": INPUT_CHECKER_SYSTEM_PROMPT},
        {"role": "user", "content": build_input_checker_user_prompt(intent, key_facts, tone)},
    ]

    raw = call_llm(messages, temperature=0.1, max_tokens=1200)

    try:
        data = _extract_json(raw)
        return CheckerOutput.model_validate(data)
    except (json.JSONDecodeError, ValidationError) as exc:
        return CheckerOutput(
            status=CheckerStatus.CLARIFY,
            canonical_intent=None,
            usable_key_facts=[],
            excluded_bullets=[],
            unclear_facts=[],
            missing_critical_info=[f"Could not parse checker output: {exc}"],
            clarifying_question=(
                "Sorry, I couldn't process that reliably. Could you restate your "
                "request and the key facts a bit more clearly?"
            ),
        )

