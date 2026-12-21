"""One log line per model call: tokens, cache and reasoning, labelled by the function that made the call.

A repeated prompt prefix is cached by the provider (a cache read costs a fraction of normal input, a cache write more),
so the number that matters is the hit rate; reasoning tokens are billed as output. These lines are what the AI-cost
review is measured from (`llm_usage label=... prompt=... cached=... hit_rate=...`). Prices are deliberately not applied
here: they change, and are checked against the provider's price list when the review is made."""

from __future__ import annotations

import logging
import sys
from typing import Any

logger = logging.getLogger("llm_usage")
# The service sets up no logging of its own, so INFO lines of the application are dropped. This one logger gets a
# handler on stdout (where the host collects logs) and nothing else changes.
logger.setLevel(logging.INFO)


class _StdoutHandler(logging.StreamHandler):
    """Writes to whatever sys.stdout is at the moment of writing."""

    def __init__(self) -> None:
        super().__init__(sys.stdout)

    @property
    def stream(self):  # type: ignore[override]
        return sys.stdout

    @stream.setter
    def stream(self, _value) -> None:
        pass


if not any(isinstance(h, _StdoutHandler) for h in logger.handlers):
    _handler = _StdoutHandler()
    _handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(_handler)


def _int(value: Any) -> int:
    return value if isinstance(value, int) else 0


def usage_numbers(usage: Any) -> dict[str, int]:
    """The same five numbers from either answer shape (chat completions or Responses API)."""
    prompt = _int(getattr(usage, "prompt_tokens", None)) or _int(
        getattr(usage, "input_tokens", None)
    )
    completion = _int(getattr(usage, "completion_tokens", None)) or _int(
        getattr(usage, "output_tokens", None)
    )
    prompt_details = getattr(usage, "prompt_tokens_details", None) or getattr(
        usage, "input_tokens_details", None
    )
    completion_details = getattr(usage, "completion_tokens_details", None) or getattr(
        usage, "output_tokens_details", None
    )
    return {
        "prompt": prompt,
        "cached": _int(getattr(prompt_details, "cached_tokens", None)),
        "cache_write": _int(getattr(prompt_details, "cache_write_tokens", None)),
        "completion": completion,
        "reasoning": _int(getattr(completion_details, "reasoning_tokens", None)),
    }


def log_llm_usage(label: str, usage: Any) -> None:
    """Never raises: a logging problem must not break the person's request."""
    try:
        if usage is None:
            return
        n = usage_numbers(usage)
        logger.info(
            "llm_usage label=%s prompt=%d cached=%d cache_write=%d completion=%d reasoning=%d hit_rate=%.2f",
            label,
            n["prompt"],
            n["cached"],
            n["cache_write"],
            n["completion"],
            n["reasoning"],
            (n["cached"] / n["prompt"]) if n["prompt"] else 0.0,
        )
    except Exception:  # noqa: BLE001
        logger.debug("llm_usage logging failed", exc_info=True)
