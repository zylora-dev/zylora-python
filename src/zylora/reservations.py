"""Reserved GPUs: ``zy.reservations``."""

from __future__ import annotations

import builtins
import uuid
from typing import TYPE_CHECKING, Any

from zylora.config import resolve_config
from zylora.types import (
    CancelledReservation,
    GpuType,
    Reservation,
    ReservationTerm,
)

if TYPE_CHECKING:
    from zylora.client import Zylora

_PATH = "/v1/reservations"


class Reservations:
    """Hold GPUs for a day, week or month.

    Every method has an async variant with an ``a`` prefix.

    Buying charges credits, so :meth:`create` and :meth:`update` are sent once
    and never retried. If one fails with a network error, check :meth:`list`
    before trying again.

    Example::

        r = zy.reservations.create(gpu_type="l4", count=1, term="day", auto_renew=False)
        zy.reservations.attach(r.id, "my-function")
    """

    def __init__(self, client: Zylora) -> None:
        self._client = client

    # -- sync ----------------------------------------------------------

    def list(self) -> builtins.list[Reservation]:
        """Your reservations, active ones first."""
        return _many(self._send("GET", _PATH))

    def create(
        self,
        *,
        gpu_type: GpuType | str,
        count: int,
        term: ReservationTerm | str,
        auto_renew: bool = True,
    ) -> Reservation:
        """Reserve GPUs. The first period is charged from your credits now."""
        body = _create_body(gpu_type, count, term, auto_renew)
        return Reservation.model_validate(self._send("POST", _PATH, body, once=True))

    def update(
        self,
        reservation_id: str,
        *,
        count: int | None = None,
        auto_renew: bool | None = None,
    ) -> Reservation:
        """Change the number of GPUs or turn auto-renew on or off."""
        body = _update_body(count, auto_renew)
        data = self._send("PATCH", f"{_PATH}/{reservation_id}", body, once=True)
        return Reservation.model_validate(data)

    def cancel(self, reservation_id: str) -> CancelledReservation:
        """Release the GPUs at once. The result says how much was refunded."""
        data = self._send("DELETE", f"{_PATH}/{reservation_id}", once=True)
        return CancelledReservation.model_validate(data)

    def attach(self, reservation_id: str, function: str) -> Reservation:
        """Run ``function`` (name or ID) on the reserved GPUs."""
        function_id = (
            function
            if _is_uuid(function)
            else self._send("GET", f"/v1/functions/{function}")["id"]
        )
        return self._bind(reservation_id, function_id)

    def detach(self, reservation_id: str) -> Reservation:
        """Stop running a function on the reserved GPUs."""
        return self._bind(reservation_id, None)

    # -- async ---------------------------------------------------------

    async def alist(self) -> builtins.list[Reservation]:
        """Async version of :meth:`list`."""
        return _many(await self._asend("GET", _PATH))

    async def acreate(
        self,
        *,
        gpu_type: GpuType | str,
        count: int,
        term: ReservationTerm | str,
        auto_renew: bool = True,
    ) -> Reservation:
        """Async version of :meth:`create`."""
        body = _create_body(gpu_type, count, term, auto_renew)
        return Reservation.model_validate(await self._asend("POST", _PATH, body, once=True))

    async def aupdate(
        self,
        reservation_id: str,
        *,
        count: int | None = None,
        auto_renew: bool | None = None,
    ) -> Reservation:
        """Async version of :meth:`update`."""
        body = _update_body(count, auto_renew)
        data = await self._asend("PATCH", f"{_PATH}/{reservation_id}", body, once=True)
        return Reservation.model_validate(data)

    async def acancel(self, reservation_id: str) -> CancelledReservation:
        """Async version of :meth:`cancel`."""
        data = await self._asend("DELETE", f"{_PATH}/{reservation_id}", once=True)
        return CancelledReservation.model_validate(data)

    async def aattach(self, reservation_id: str, function: str) -> Reservation:
        """Async version of :meth:`attach`."""
        function_id = function
        if not _is_uuid(function):
            function_id = (await self._asend("GET", f"/v1/functions/{function}"))["id"]
        return await self._abind(reservation_id, function_id)

    async def adetach(self, reservation_id: str) -> Reservation:
        """Async version of :meth:`detach`."""
        return await self._abind(reservation_id, None)

    # -- helpers -------------------------------------------------------

    def _bind(self, reservation_id: str, function_id: str | None) -> Reservation:
        data = self._send(
            "PUT", f"{_PATH}/{reservation_id}/function", {"function_id": function_id}
        )
        return Reservation.model_validate(data)

    async def _abind(self, reservation_id: str, function_id: str | None) -> Reservation:
        data = await self._asend(
            "PUT", f"{_PATH}/{reservation_id}/function", {"function_id": function_id}
        )
        return Reservation.model_validate(data)

    def _send(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
        *,
        once: bool = False,
    ) -> Any:
        kwargs: dict[str, Any] = {} if body is None else {"json": body}
        if once:
            kwargs["retries"] = 1
        return self._client._request_with_retry(resolve_config(), method, path, **kwargs).json()

    async def _asend(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
        *,
        once: bool = False,
    ) -> Any:
        kwargs: dict[str, Any] = {} if body is None else {"json": body}
        if once:
            kwargs["retries"] = 1
        resp = await self._client._arequest_with_retry(resolve_config(), method, path, **kwargs)
        return resp.json()


def _many(data: Any) -> list[Reservation]:
    return [Reservation.model_validate(item) for item in data["data"]]


def _create_body(
    gpu_type: GpuType | str, count: int, term: ReservationTerm | str, auto_renew: bool
) -> dict[str, Any]:
    return {
        "gpu_type": GpuType(gpu_type).value,
        "count": count,
        "term": ReservationTerm(term).value,
        "auto_renew": auto_renew,
    }


def _update_body(count: int | None, auto_renew: bool | None) -> dict[str, Any]:
    body: dict[str, Any] = {}
    if count is not None:
        body["count"] = count
    if auto_renew is not None:
        body["auto_renew"] = auto_renew
    if not body:
        raise ValueError("pass count or auto_renew")
    return body


def _is_uuid(value: str) -> bool:
    try:
        uuid.UUID(value)
    except ValueError:
        return False
    return True
