"""Telling "the AI is slow or hiccuping" from "the AI account cannot be used at all".

A timeout or a dropped connection is worth another try. A used-up credit balance, a revoked key or a missing permission is not:
trying again changes nothing and only makes the person wait. Before this, each of the several model calls in one draft was
retried, the waits added up past the proxy's limit, the browser got a bare 504, and (outside production) the service
quietly answered with a degraded keyword match instead of saying the AI was unavailable."""

from __future__ import annotations

ACCOUNT_ERROR_CODES = {
    "insufficient_quota",
    "billing_not_active",
    "billing_hard_limit_reached",
    "credit_balance_exhausted",  # what the provider answered on 20 Dec 2026 when the prepaid credits ran out
    "invalid_api_key",
}
# The provider's own error "type" says the same thing whatever the code is called this month.
ACCOUNT_ERROR_TYPES = {"insufficient_quota"}

USER_MESSAGE = (
    "The AI service cannot be used right now (its provider account has a problem). Nothing was changed. "
    "Please try again later; the owner has been told."
)


class AIAccountUnavailableError(RuntimeError):
    """The model provider refuses every request from this account; retrying is pointless."""

    user_message = USER_MESSAGE


def _error_code(exc: BaseException) -> str:
    code = getattr(exc, "code", None)
    if isinstance(code, str) and code:
        return code
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        inner = body.get("error", body)
        if isinstance(inner, dict) and isinstance(inner.get("code"), str):
            return inner["code"]
    return ""


def _error_type(exc: BaseException) -> str:
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        inner = body.get("error", body)
        if isinstance(inner, dict) and isinstance(inner.get("type"), str):
            return inner["type"]
    return ""


def is_account_problem(exc: BaseException | None) -> bool:
    """True for a refusal that retrying cannot fix: no credits, a bad or revoked key, no permission."""
    seen = 0
    while exc is not None and seen < 5:
        name = exc.__class__.__name__
        if name in {"AuthenticationError", "PermissionDeniedError"}:
            return True
        if name == "RateLimitError" and _error_code(exc) in ACCOUNT_ERROR_CODES:
            return True  # a plain rate limit (too many requests a minute) is transient; a spent balance is not
        if _error_code(exc) in ACCOUNT_ERROR_CODES:
            return True
        if name == "RateLimitError" and _error_type(exc) in ACCOUNT_ERROR_TYPES:
            return True
        exc = exc.__cause__ or exc.__context__
        seen += 1
    return False
