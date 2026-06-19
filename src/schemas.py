"""Input and output schemas for the Email Generation Assistant pipeline.

These models define the contract between the UI, the pipeline stages, and the
two LLM calls. They are intentionally small: an input model for what the user
submits, and a checker-output model for the structured JSON returned by the
Input Checker LLM.
"""

from __future__ import annotations

from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field, field_validator


# --------------------------------------------------------------------------- #
# Tone
# --------------------------------------------------------------------------- #
class Tone(str, Enum):
    """Allowed tone values. Tone comes from a static dropdown, so it is a
    closed set validated in code rather than by an LLM."""

    PROFESSIONAL = "professional"
    POLITE = "polite"
    FORMAL = "formal"
    FRIENDLY = "friendly"
    EMPATHETIC = "empathetic"
    URGENT_RESPECTFUL = "urgent but respectful"
    CASUAL_RESPECTFUL = "casual but respectful"


# Convenience list for populating the Streamlit dropdown.
TONE_OPTIONS: List[str] = [t.value for t in Tone]


# --------------------------------------------------------------------------- #
# Pipeline input
# --------------------------------------------------------------------------- #
class EmailRequest(BaseModel):
    """The three user inputs, after basic code-level validation."""

    intent: str = Field(..., min_length=1, description="What the email should accomplish.")
    key_facts: List[str] = Field(..., min_length=1, description="Factual bullet details.")
    tone: Tone = Field(..., description="Selected writing style from the dropdown.")

    @field_validator("intent")
    @classmethod
    def _intent_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("intent must not be empty")
        return value.strip()

    @field_validator("key_facts")
    @classmethod
    def _facts_clean(cls, value: List[str]) -> List[str]:
        cleaned = [fact.strip() for fact in value if fact and fact.strip()]
        if not cleaned:
            raise ValueError("key_facts must contain at least one non-empty fact")
        return cleaned


# --------------------------------------------------------------------------- #
# Input Checker LLM output
# --------------------------------------------------------------------------- #
class CheckerStatus(str, Enum):
    READY = "ready"
    CLARIFY = "clarify"


class ClarificationTarget(str, Enum):
    """Where a clarification answer should be applied when status is 'clarify'."""

    INTENT = "intent"  # the purpose/goal of the email is unclear
    FACTS = "facts"  # a factual detail is missing, contradictory, or unclear


class ExcludedBullet(BaseModel):
    """A key-fact bullet that was removed, with the reason it was excluded."""

    text: str
    reason: str


class CheckerOutput(BaseModel):
    """Structured output returned by the Input Checker LLM."""

    status: CheckerStatus
    canonical_intent: Optional[str] = None
    usable_key_facts: List[str] = Field(default_factory=list)
    excluded_bullets: List[ExcludedBullet] = Field(default_factory=list)
    unclear_facts: List[str] = Field(default_factory=list)
    missing_critical_info: List[str] = Field(default_factory=list)
    clarifying_question: Optional[str] = None
    clarification_target: Optional[ClarificationTarget] = None


# --------------------------------------------------------------------------- #
# Pipeline result
# --------------------------------------------------------------------------- #
class PipelineResult(BaseModel):
    """What the pipeline hands back to the UI.

    Either a clarification question (when the checker is not confident enough to
    proceed) or a final email. The raw checker output is always included so the
    optional debug view can display it.
    """

    status: CheckerStatus
    clarifying_question: Optional[str] = None
    email: Optional[str] = None
    checker_output: CheckerOutput
