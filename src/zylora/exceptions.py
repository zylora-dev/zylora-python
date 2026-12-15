"""Zylora exception hierarchy.

Every error includes a ``request_id`` for support lookup when available.
"""

from __future__ import annotations


class ZyloraError(Exception):
    """Base exception for all Zylora SDK errors."""

    def __init__(
        self,
        message: str,
        *,
        request_id: str | None = None,
        code: str | None = None,
        hint: str | None = None,
    ) -> None:
        self.message = message
        self.request_id = request_id
        self.code = code
        self.hint = hint
        super().__init__(message)

    def __str__(self) -> str:
        base = self.message
        if self.request_id:
            base += f" [request_id: {self.request_id}]"
        if self.hint:
            base += f"\nNext step: {self.hint}"
        return base


class AuthenticationError(ZyloraError):
    """API key is missing, invalid, or expired."""


class InsufficientCreditsError(ZyloraError):
    """Account does not have enough credits to complete the invocation."""


class FunctionNotFoundError(ZyloraError):
    """The requested function does not exist or has been deleted."""


class RateLimitError(ZyloraError):
    """Too many requests — slow down.

    Attributes:
        retry_after: Seconds to wait before retrying.
    """

    def __init__(
        self,
        message: str,
        *,
        request_id: str | None = None,
        retry_after: int = 0,
        code: str | None = None,
        hint: str | None = None,
    ) -> None:
        super().__init__(message, request_id=request_id, code=code, hint=hint)
        self.retry_after = retry_after


class ProviderError(ZyloraError):
    """The upstream GPU provider returned an error."""


class ZyloraTimeoutError(ZyloraError):
    """Function execution exceeded the configured timeout."""


class BuildError(ZyloraError):
    """Container build failed during deployment."""


class ValidationError(ZyloraError):
    """Invalid input — failed schema or parameter validation."""


class NoCapacityError(ZyloraError):
    """No GPU capacity right now (code ``capacity_unavailable``). Retry shortly."""


class TierLimitError(ZyloraError):
    """The plan does not include this (code ``tier_limit``): GPU, mode, run length."""


class FunctionError(ZyloraError):
    """The function raised (code ``function_error``) or ran out of memory (``oom``)."""
