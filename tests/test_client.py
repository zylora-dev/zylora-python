"""Tests for the HTTP client — error mapping and invocation."""

from __future__ import annotations

import httpx
import pytest
import respx

from zylora.client import Zylora, _map_error, _parse_sse_sync
from zylora.exceptions import (
    AuthenticationError,
    FunctionNotFoundError,
    InsufficientCreditsError,
    RateLimitError,
    ZyloraError,
)


def test_map_error_401() -> None:
    resp = httpx.Response(
        401,
        json={"error": {"code": "unauthorized", "message": "Bad key"}},
    )
    err = _map_error(resp)
    assert isinstance(err, AuthenticationError)
    assert "Bad key" in str(err)


def test_map_error_402() -> None:
    resp = httpx.Response(
        402,
        json={
            "error": {
                "code": "insufficient_credits",
                "message": "Not enough credits",
                "request_id": "abc-123",
            }
        },
    )
    err = _map_error(resp)
    assert isinstance(err, InsufficientCreditsError)
    assert err.request_id == "abc-123"


def test_map_error_404() -> None:
    resp = httpx.Response(
        404,
        json={"error": {"code": "not_found", "message": "Function not found"}},
    )
    err = _map_error(resp)
    assert isinstance(err, FunctionNotFoundError)


def test_map_error_429_retry_after() -> None:
    resp = httpx.Response(
        429,
        json={"error": {"code": "rate_limit_exceeded", "message": "Slow down"}},
        headers={"retry-after": "30"},
    )
    err = _map_error(resp)
    assert isinstance(err, RateLimitError)
    assert err.retry_after == 30


def test_map_error_unknown_status() -> None:
    resp = httpx.Response(418, json={"error": {"code": "teapot", "message": "I'm a teapot"}})
    err = _map_error(resp)
    assert isinstance(err, ZyloraError)
    assert "teapot" in str(err)


@respx.mock
def test_invoke_success(monkeypatch: pytest.MonkeyPatch) -> None:
    """A successful invocation should return the deserialized result."""
    monkeypatch.setenv("ZYLORA_API_KEY", "zy_test_key")
    monkeypatch.setenv("ZYLORA_API_URL", "https://mock.api")

    respx.post("https://mock.api/v1/functions/embed/invoke").mock(
        return_value=httpx.Response(
            200,
            json={
                "invocation_id": "019d0000-0000-7000-0000-000000000001",
                "status": "completed",
                "output": {"embedding": [0.1, 0.2, 0.3]},
                "duration_ms": 42,
                "cost_cents": 1,
                "gpu_type": "h100",
                "cold_start": False,
            },
        ),
    )

    zy = Zylora(api_key="zy_test_key", api_url="https://mock.api")
    result = zy.invoke("embed", {"text": "hello"})
    assert result == {"embedding": [0.1, 0.2, 0.3]}


@respx.mock
def test_invoke_auth_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """401 should raise AuthenticationError."""
    monkeypatch.setenv("ZYLORA_API_KEY", "zy_bad_key")
    monkeypatch.setenv("ZYLORA_API_URL", "https://mock.api")

    respx.post("https://mock.api/v1/functions/embed/invoke").mock(
        return_value=httpx.Response(
            401,
            json={"error": {"code": "unauthorized", "message": "Invalid API key"}},
        ),
    )

    zy = Zylora(api_key="zy_bad_key", api_url="https://mock.api")
    with pytest.raises(AuthenticationError, match="Invalid API key"):
        zy.invoke("embed", {"text": "hello"})


def test_error_codes_map_to_specific_exceptions() -> None:
    import httpx

    from zylora import FunctionError, NoCapacityError, TierLimitError
    from zylora.client import _map_error

    def make(status: int, code: str) -> httpx.Response:
        return httpx.Response(
            status,
            json={"error": {"code": code, "message": "m", "hint": "do x", "request_id": "r"}},
        )

    assert isinstance(_map_error(make(403, "tier_limit")), TierLimitError)
    assert isinstance(_map_error(make(503, "capacity_unavailable")), NoCapacityError)
    err = _map_error(make(422, "oom"))
    assert isinstance(err, FunctionError)
    assert err.code == "oom" and err.hint == "do x"
    assert "Next step: do x" in str(err)


def _sse(*events: tuple[str, str]) -> httpx.Response:
    body = "".join(f"event: {name}\ndata: {data}\n\n" for name, data in events)
    return httpx.Response(200, content=(body + "data: [DONE]\n\n").encode())


def test_stream_yields_the_output_and_skips_progress() -> None:
    resp = _sse(
        ("started", '{"status": "queued"}'),
        ("queued", '{"queue_position": 2}'),
        ("output", '{"status": "completed", "output": {"answer": 42}}'),
    )
    assert list(_parse_sse_sync(resp)) == ['{"answer": 42}']


def test_stream_raises_when_the_run_fails() -> None:
    resp = _sse(("error", '{"status": "failed", "code": "oom", "error": "out of memory"}'))
    with pytest.raises(ZyloraError) as caught:
        list(_parse_sse_sync(resp))
    assert caught.value.code == "oom"
