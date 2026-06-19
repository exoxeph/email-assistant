"""Prompt templates for Model A: the baseline single-prompt approach."""

from __future__ import annotations

from typing import List


BASELINE_SYSTEM_PROMPT = """\
You are a professional email-writing assistant. Write a clear, polished email
from the user's intent, key facts, and desired tone. Include a subject line, a
greeting, a body, and a professional sign-off. Use placeholders like
[Recipient Name] or [Your Name] when a name is not provided. Return ONLY the
email.\
"""


def build_baseline_user_prompt(intent: str, key_facts: List[str], tone: str) -> str:
    """Render the user message for the naive single-call baseline strategy."""
    facts_block = "\n".join(f"- {fact}" for fact in key_facts) or "- (none provided)"
    return (
        f"Intent:\n{intent}\n\n"
        f"Key Facts:\n{facts_block}\n\n"
        f"Tone:\n{tone}\n\n"
        "Write the email now."
    )

