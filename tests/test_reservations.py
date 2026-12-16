"""Reserved GPUs."""

from __future__ import annotations

import json

import httpx
import pytest
import respx

from zylora.client import Zylora
from zylora.exceptions import ZyloraError

API = "https://api.zylora.dev"
FUNCTION_ID = "01970000-0000-7000-8000-000000000001"
RESERVATION = {
    "id": "01970000-0000-7000-8000-000000000002",
    "gpu_type": "l4",
    "count": 1,
    "term": "day",
    "status": "active",
    "auto_renew": False,
    "function_id": None,
    "price_cents_per_period": 2135,
    "period_start": "2026-12-16T00:00:00Z",
    "period_end": "2026-12-17T00:00:00Z",
    "created_at": "2026-12-16T00:00:00Z",
}


@pytest.fixture
def zy() -> Zylora:
    return Zylora(api_key="zy_test_key", api_url=API)


@respx.mock
def test_a_failed_purchase_is_not_sent_again(zy: Zylora) -> None:
    route = respx.post(f"{API}/v1/reservations").mock(return_value=httpx.Response(500))
    with pytest.raises(ZyloraError):
        zy.reservations.create(gpu_type="l4", count=1, term="day")
    assert route.call_count == 1


@respx.mock
def test_attach_by_name_looks_the_function_up(zy: Zylora) -> None:
    respx.get(f"{API}/v1/functions/embed").mock(
        return_value=httpx.Response(200, json={"id": FUNCTION_ID})
    )
    bind = respx.put(f"{API}/v1/reservations/{RESERVATION['id']}/function").mock(
        return_value=httpx.Response(200, json={**RESERVATION, "function_id": FUNCTION_ID})
    )
    result = zy.reservations.attach(RESERVATION["id"], "embed")
    assert result.function_id == FUNCTION_ID
    assert json.loads(bind.calls[0].request.content) == {"function_id": FUNCTION_ID}


@respx.mock
async def test_list_and_cancel_async(zy: Zylora) -> None:
    respx.get(f"{API}/v1/reservations").mock(
        return_value=httpx.Response(200, json={"data": [RESERVATION]})
    )
    respx.delete(f"{API}/v1/reservations/{RESERVATION['id']}").mock(
        return_value=httpx.Response(
            200, json={"id": RESERVATION["id"], "status": "cancelled", "refund_cents": 0}
        )
    )
    assert [r.count for r in await zy.reservations.alist()] == [1]
    assert (await zy.reservations.acancel(RESERVATION["id"])).refund_cents == 0
