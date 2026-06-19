"""Provider-neutral LLM client wrapper.

The rest of the pipeline calls `call_llm(...)` and never touches provider details
directly. The standard configured providers use OpenAI-compatible
chat-completions endpoints, selected with the LLM_PROVIDER env var:

    LLM_PROVIDER=gemini   (default)  -> Google Gemini
    LLM_PROVIDER=nvidia              -> NVIDIA-compatible endpoint

Swapping providers is just an env change. Environment variables (loaded from
.env in local development):

    LLM_PROVIDER         "gemini" | "nvidia" (default "gemini")

    GEMINI_API_KEY       free key from https://aistudio.google.com
    GEMINI_BASE_URL      OpenAI-compatible chat-completions URL (has a default)
    GEMINI_MODEL         e.g. gemini-2.5-flash (default)

    NVIDIA_API_KEY       key from build.nvidia.com
    NVIDIA_BASE_URL      chat-completions URL (has a default)
    NVIDIA_MODEL         e.g. deepseek-ai/deepseek-v4-flash (default)
    NVIDIA_ENABLE_THINKING  optional; only for NIM reasoning models

    NVIDIA_READ_TIMEOUT  max seconds to wait for a response (default 120)
"""

from __future__ import annotations

import os
import time
from typing import Dict, List

import requests
from dotenv import load_dotenv

# Load .env once at import time so callers do not have to.
load_dotenv()

CONNECT_TIMEOUT = 10  # seconds to establish the connection
MAX_RETRIES = 5  # extra attempts on transient errors
RETRY_BACKOFF = 4  # base seconds between 5xx retries; grows per attempt
RATE_LIMIT_COOLDOWN = 12  # extra wait on 429 to let the per-minute window drain
# Transient status codes worth retrying: rate limit + server overload/unavailable.
RETRY_STATUS = {429, 500, 502, 503, 504}

# Client-side throttle: minimum seconds between requests, to stay under the
# provider's requests-per-minute limit. Set LLM_MIN_INTERVAL=0 to disable.
# Every call_llm goes through this, so generation and evaluation requests are
# spaced out automatically.
_last_request_ts = 0.0


def _throttle() -> None:
    global _last_request_ts
    try:
        interval = float(os.getenv("LLM_MIN_INTERVAL", "7.5"))
    except ValueError:
        interval = 7.5
    if interval <= 0:
        return
    wait = interval - (time.monotonic() - _last_request_ts)
    if wait > 0:
        time.sleep(wait)
    _last_request_ts = time.monotonic()

_PROVIDERS = {
    "gemini": {
        "label": "Google Gemini",
        "key_env": "GEMINI_API_KEY",
        "url_env": "GEMINI_BASE_URL",
        "url_default": "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        "model_env": "GEMINI_MODEL",
        "model_default": "gemini-2.5-flash",
    },
    "nvidia": {
        "label": "NVIDIA NIM",
        "key_env": "NVIDIA_API_KEY",
        "url_env": "NVIDIA_BASE_URL",
        "url_default": "https://integrate.api.nvidia.com/v1/chat/completions",
        "model_env": "NVIDIA_MODEL",
        "model_default": "deepseek-ai/deepseek-v4-flash",
    },
}


class LLMClientError(Exception):
    """Raised for any failure talking to the LLM provider (config, network,
    or unexpected response shape)."""


def _provider() -> str:
    return os.getenv("LLM_PROVIDER", "gemini").strip().lower()

def _read_timeout() -> float:
    try:
        return float(os.getenv("NVIDIA_READ_TIMEOUT", "120"))
    except ValueError:
        return 120.0


def _enable_thinking() -> "bool | None":
    # chat_template_kwargs is NVIDIA-specific and only accepted by some models
    # (others return 422). Only send it when NVIDIA_ENABLE_THINKING is set.
    raw = os.getenv("NVIDIA_ENABLE_THINKING")
    if raw is None or raw.strip() == "":
        return None
    return raw.strip().lower() in {"1", "true", "yes"}


def call_llm(
    messages: List[Dict[str, str]],
    temperature: float = 0.2,
    max_tokens: int = 1500,
    top_p: float = 0.9,
) -> str:
    """Call the configured LLM and return the assistant message content as text.

    Args:
        messages: Chat messages in OpenAI format
            (e.g. [{"role": "system", ...}, {"role": "user", ...}]).
        temperature: Sampling temperature. Low by default for predictable output.
        max_tokens: Maximum tokens to generate.
        top_p: Nucleus sampling parameter.

    Returns:
        The text content of the model's first choice.

    Raises:
        LLMClientError: on missing config, request failure, or bad response shape.
    """
    provider = _provider()

    cfg = _PROVIDERS.get(provider)
    if cfg is None:
        raise LLMClientError(
            f"Unknown LLM_PROVIDER '{provider}'. Use 'gemini' or 'nvidia'."
        )

    label = cfg["label"]
    api_key = os.getenv(cfg["key_env"])
    invoke_url = os.getenv(cfg["url_env"], cfg["url_default"])
    model = os.getenv(cfg["model_env"], cfg["model_default"])

    if not api_key:
        raise LLMClientError(
            f"Missing {cfg['key_env']} in environment variables for provider "
            f"'{provider}'. Set it in your .env file (see .env.example)."
        )

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Accept": "application/json",
        "Content-Type": "application/json",
    }

    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "stream": False,
    }

    # NVIDIA-only: some reasoning models require chat_template_kwargs to respond.
    if provider == "nvidia":
        thinking = _enable_thinking()
        if thinking is not None:
            payload["chat_template_kwargs"] = {"enable_thinking": thinking}

    timeout = (CONNECT_TIMEOUT, _read_timeout())

    for attempt in range(MAX_RETRIES + 1):
        # Throttle EVERY request (including retries) so retries never burst past
        # the provider's per-minute rate limit.
        _throttle()
        try:
            response = requests.post(
                invoke_url, headers=headers, json=payload, timeout=timeout
            )
            if response.status_code in RETRY_STATUS:
                # Transient (rate limit / server overload). Back off and retry.
                if attempt < MAX_RETRIES:
                    # On a rate limit, wait extra to let the window drain.
                    if response.status_code == 429:
                        time.sleep(RATE_LIMIT_COOLDOWN)
                    else:
                        time.sleep(RETRY_BACKOFF * (attempt + 1))
                    continue
                if response.status_code == 429:
                    raise LLMClientError(
                        f"Rate limited by {label} (HTTP 429) after retries. "
                        "Wait a full idle minute and try again, or check your "
                        "remaining quota in the provider dashboard."
                    )
                raise LLMClientError(
                    f"{label} is temporarily unavailable (HTTP "
                    f"{response.status_code}) after retries. Please try again "
                    "in a moment."
                )
            response.raise_for_status()
            data = response.json()
            return data["choices"][0]["message"]["content"].strip()
        except requests.exceptions.RequestException as exc:
            raise LLMClientError(f"{label} request failed: {exc}") from exc
        except (KeyError, IndexError, ValueError) as exc:
            # ValueError covers response.json() failing to decode.
            raise LLMClientError(f"Unexpected {label} response format: {exc}") from exc

    # Unreachable, but keeps type checkers happy.
    raise LLMClientError(f"{label} request failed: exhausted retries.")
