"""Model A generator: raw input directly to one LLM email-writing call."""

from __future__ import annotations

from typing import List

from src.llm_client import call_llm

from .prompts import BASELINE_SYSTEM_PROMPT, build_baseline_user_prompt


def generate_email(intent: str, key_facts: List[str], tone: str) -> str:
    """Run the baseline single-prompt generation path."""
    return call_llm(
        [
            {"role": "system", "content": BASELINE_SYSTEM_PROMPT},
            {"role": "user", "content": build_baseline_user_prompt(intent, key_facts, tone)},
        ],
        temperature=0.3,
        max_tokens=1500,
    ).strip()

