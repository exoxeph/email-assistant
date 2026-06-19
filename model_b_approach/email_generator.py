"""Model B stage 2: generate from cleaned input only."""

from __future__ import annotations

from typing import List

from src.llm_client import call_llm

from .prompts import EMAIL_GENERATOR_SYSTEM_PROMPT, build_email_generator_user_prompt


def generate_email(canonical_intent: str, usable_key_facts: List[str], tone: str) -> str:
    messages = [
        {"role": "system", "content": EMAIL_GENERATOR_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": build_email_generator_user_prompt(
                canonical_intent, usable_key_facts, tone
            ),
        },
    ]
    return call_llm(messages, temperature=0.3, max_tokens=1500).strip()

