"""Published APIs."""

from __future__ import annotations

import httpx
import pytest
import respx

from zylora.client import Zylora
from zylora.exceptions import ZyloraError

API = "https://api.zylora.dev"
JOB = {
    "job_id": "01970000-0000-7000-8000-000000000001",
    "status": "succeeded",
    "output": {"text": "hello"},
    "max_price_micros": 90_000,
    "price_micros": 30_000,
}


@pytest.fixture
def zy() -> Zylora:
    return Zylora(api_key="zy_test_key", api_url=API)


@respx.mock
def test_a_call_carries_its_limits(zy: Zylora) -> None:
    route = respx.post(f"{API}/v1/run/asha/transcribe/sync").mock(
        return_value=httpx.Response(200, json=JOB)
    )
    job = zy.listings.call(
        "asha/transcribe", {"url": "x"}, idempotency_key="once", max_price_micros=100_000
    )
    assert job.output == {"text": "hello"}
    sent = route.calls.last.request
    assert sent.headers["Idempotency-Key"] == "once"
    assert sent.headers["X-Max-Price-Micros"] == "100000"


@respx.mock
def test_a_failed_send_is_not_repeated(zy: Zylora) -> None:
    route = respx.post(f"{API}/v1/run/asha/transcribe").mock(return_value=httpx.Response(500))
    with pytest.raises(ZyloraError):
        zy.listings.start("asha/transcribe", {})
    assert route.call_count == 1


def test_an_address_has_two_parts(zy: Zylora) -> None:
    for bad in ("transcribe", "a/b/c", "../x", "a/"):
        with pytest.raises(ValueError):
            zy.listings.call(bad, {})
