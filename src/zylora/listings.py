"""Published APIs: ``zy.listings``."""

from __future__ import annotations

import builtins
import uuid
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

from pydantic import BaseModel

from zylora.config import resolve_config

if TYPE_CHECKING:
    from zylora.client import Zylora


class CallJob(BaseModel):
    """One call of a published API. Money is in millionths of a dollar."""

    job_id: str
    status: str
    output: dict[str, Any] | None = None
    error_code: str | None = None
    error_message: str | None = None
    max_price_micros: int
    price_micros: int | None = None


class CallAccepted(BaseModel):
    job_id: str
    max_price_micros: int


class Listings:
    """Find and call APIs that others published.

    Every method has an async variant with an ``a`` prefix. A call is paid from your
    credits, so it is sent once and never retried; pass ``idempotency_key`` to make
    sending it again safe.

    Example::

        job = zy.listings.call("zylora/transcribe", {"url": "https://example.com/a.wav"})
        print(job.output)
    """

    def __init__(self, client: Zylora) -> None:
        self._client = client

    def search(
        self, query: str | None = None, *, category: str | None = None
    ) -> builtins.list[dict[str, Any]]:
        """Listings in the public directory."""
        found = self._send("GET", "/v1/catalogue", params=_search(query, category))
        return builtins.list(found["data"])

    def call(
        self,
        listing: str,
        input: dict[str, Any],
        *,
        idempotency_key: str | None = None,
        max_price_micros: int | None = None,
    ) -> CallJob:
        """Call ``creator/name`` and wait. A long run comes back still ``running``."""
        data = self._send(
            "POST",
            f"/v1/run/{_path(listing)}/sync",
            json=input,
            headers=_headers(idempotency_key, max_price_micros),
            retries=1,
        )
        return CallJob.model_validate(data)

    def start(
        self,
        listing: str,
        input: dict[str, Any],
        *,
        idempotency_key: str | None = None,
        max_price_micros: int | None = None,
    ) -> CallAccepted:
        """Queue a call of ``creator/name``; read it later with :meth:`job`."""
        data = self._send(
            "POST",
            f"/v1/run/{_path(listing)}",
            json=input,
            headers=_headers(idempotency_key, max_price_micros),
            retries=1,
        )
        return CallAccepted.model_validate(data)

    def job(self, job_id: str) -> CallJob:
        """The state and result of a call."""
        return CallJob.model_validate(self._send("GET", f"/v1/run/jobs/{uuid.UUID(job_id)}"))

    async def asearch(
        self, query: str | None = None, *, category: str | None = None
    ) -> builtins.list[dict[str, Any]]:
        """Async version of :meth:`search`."""
        found = await self._asend("GET", "/v1/catalogue", params=_search(query, category))
        return builtins.list(found["data"])

    async def acall(
        self,
        listing: str,
        input: dict[str, Any],
        *,
        idempotency_key: str | None = None,
        max_price_micros: int | None = None,
    ) -> CallJob:
        """Async version of :meth:`call`."""
        data = await self._asend(
            "POST",
            f"/v1/run/{_path(listing)}/sync",
            json=input,
            headers=_headers(idempotency_key, max_price_micros),
            retries=1,
        )
        return CallJob.model_validate(data)

    async def astart(
        self,
        listing: str,
        input: dict[str, Any],
        *,
        idempotency_key: str | None = None,
        max_price_micros: int | None = None,
    ) -> CallAccepted:
        """Async version of :meth:`start`."""
        data = await self._asend(
            "POST",
            f"/v1/run/{_path(listing)}",
            json=input,
            headers=_headers(idempotency_key, max_price_micros),
            retries=1,
        )
        return CallAccepted.model_validate(data)

    async def ajob(self, job_id: str) -> CallJob:
        """Async version of :meth:`job`."""
        data = await self._asend("GET", f"/v1/run/jobs/{uuid.UUID(job_id)}")
        return CallJob.model_validate(data)

    def _send(self, method: str, path: str, **kwargs: Any) -> Any:
        return self._client._request_with_retry(resolve_config(), method, path, **kwargs).json()

    async def _asend(self, method: str, path: str, **kwargs: Any) -> Any:
        resp = await self._client._arequest_with_retry(resolve_config(), method, path, **kwargs)
        return resp.json()


def _path(listing: str) -> str:
    parts = listing.split("/")
    if len(parts) != 2 or not all(p and p not in (".", "..") for p in parts):
        raise ValueError(f"write the listing as creator/name, not {listing!r}")
    return "/".join(quote(p, safe="") for p in parts)


def _search(query: str | None, category: str | None) -> dict[str, str]:
    return {k: v for k, v in (("q", query), ("category", category)) if v}


def _headers(idempotency_key: str | None, max_price_micros: int | None) -> dict[str, str]:
    headers = {}
    if idempotency_key:
        headers["Idempotency-Key"] = idempotency_key
    if max_price_micros is not None:
        headers["X-Max-Price-Micros"] = str(max_price_micros)
    return headers
