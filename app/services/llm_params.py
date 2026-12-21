"""One place that knows what each OpenAI model family accepts.

The 4-series (gpt-4o, gpt-4o-mini) shuts down on 14.01.2027. Its replacement,
gpt-6-luna, is a reasoning model and behaves differently:

* it rejects ``temperature`` (only the default is allowed), in both Chat
  Completions and the Responses API;
* it rejects ``max_tokens`` in Chat Completions (``max_completion_tokens``) and
  uses ``max_output_tokens`` in the Responses API;
* reasoning tokens count against that cap, so the cap needs headroom;
* ``reasoning_effort`` (chat) / ``reasoning={"effort": ...}`` (responses) is
  accepted, and defaults to "medium".

Call ``llm_kwargs`` instead of passing those parameters by hand, so the same
code keeps working for a 4-series model and for gpt-6-luna.
"""

from __future__ import annotations

import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

# Model families that take no temperature / max_tokens and reason internally.
_REASONING_PREFIXES = ("gpt-5", "gpt-6", "o1", "o3", "o4")

# Reasoning tokens are billed as output and counted against the output cap, so
# a cap tuned for the visible answer alone would cut the answer short.
REASONING_HEADROOM_TOKENS = 4000

# Effort for light tasks (summaries, classification, drafting). Heavy tasks
# (matching, corrections, review) pass ``None`` and keep the model default.
# Keep a call site's effort constant: changing it changes the cached prompt
# prefix and forces a new (1.25x) cache write.
LIGHT_EFFORT = os.getenv("OPENAI_REASONING_EFFORT_LIGHT", "low")


# Effort for the AI Fill match call. The model default ("medium") answered a drawing pack's draft (34k-token prompt) in
# 29 s, which the web proxy in front of the app (about 26 s) turns into a 504 and an empty draft; "low" took 17-20 s and
# matched no fewer works (library eval 42/45 against 41/45 at the default). Set the variable to an empty string to go
# back to the model default.
PREVIEW_EFFORT = os.getenv("OPENAI_REASONING_EFFORT_PREVIEW", "low") or None


def is_reasoning_model(model: str | None) -> bool:
    return bool(model) and model.lower().startswith(_REASONING_PREFIXES)


def llm_kwargs(
    model: str | None,
    *,
    api: str = "chat",
    temperature: float | None = None,
    max_tokens: int | None = None,
    effort: str | None = None,
) -> dict[str, Any]:
    """Sampling / length / reasoning keyword arguments valid for ``model``.

    ``api`` is "chat" (chat.completions, incl. beta parse) or "responses".
    """
    kwargs: dict[str, Any] = {}
    if not is_reasoning_model(model):
        if temperature is not None:
            kwargs["temperature"] = temperature
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        return kwargs

    if max_tokens is not None:
        cap = max_tokens + REASONING_HEADROOM_TOKENS
        kwargs["max_output_tokens" if api == "responses" else "max_completion_tokens"] = cap
    if effort:
        if api == "responses":
            kwargs["reasoning"] = {"effort": effort}
        else:
            kwargs["reasoning_effort"] = effort
    return kwargs


def cached_tokens_of(usage: Any) -> int:
    """Prompt tokens served from the cache, for either usage shape."""
    if usage is None:
        return 0
    for details_name in ("prompt_tokens_details", "input_tokens_details"):
        details = getattr(usage, details_name, None)
        cached = getattr(details, "cached_tokens", None)
        if isinstance(cached, int) and not isinstance(cached, bool) and cached > 0:
            return cached
    return 0
