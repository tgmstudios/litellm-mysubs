"""`GET /api/usage`: a read-only, cached quota view for external clients.

It reuses `UsageSnapshot` and the existing quota probes (`MySubsService.fetch_usage`); no
provider client lives here. Unknown stays unknown (`null`), never zero. Nothing from a
credential or from an upstream error body reaches the response.

Auth: the normal admin guard, **or** an optional dedicated read key
(`MYSUBS_USAGE_API_KEY`, `Authorization: Bearer ...`) that opens this one route only.
"""

from __future__ import annotations

import asyncio
import hmac
import inspect
import os
import time
from datetime import UTC, datetime
from typing import Any

from ..credentials.accounts import DEFAULT_ACCOUNT
from .service import PROVIDER_LABELS, MySubsService

SCHEMA_VERSION = 1
USAGE_KEY_ENV = "MYSUBS_USAGE_API_KEY"
CACHE_TTL_S = 60.0
#: A reading older than this is reported as stale.
STALE_AFTER_S = 300.0


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _reset_credits(snap: Any) -> dict[str, Any] | None:
    rc = getattr(snap, "reset_credits", None)
    if rc is None:
        return None
    return {
        "available_count": rc.available_count,
        "credits": [
            {"kind": k, "expires_at": None if e is None else _iso(e)} for k, e in rc.credits
        ],
    }


def configured_key() -> str:
    return os.environ.get(USAGE_KEY_ENV, "").strip()


def bearer(request: Any) -> str:
    header = request.headers.get("authorization", "")
    scheme, _, token = header.partition(" ")
    return token.strip() if scheme.lower() == "bearer" else ""


def read_key_matches(request: Any) -> bool:
    """Constant-time comparison; an unset/blank key or an empty bearer never matches."""
    key, given = configured_key(), bearer(request)
    if not key or not given:
        return False
    return hmac.compare_digest(key.encode(), given.encode())


class UsageApi:
    def __init__(self, service: MySubsService, *, ttl_s: float = CACHE_TTL_S) -> None:
        self.service = service
        self.ttl_s = ttl_s
        self._lock = asyncio.Lock()
        self._payload: dict[str, Any] | None = None
        self._at = 0.0
        self._errors: set[str] = set()

    async def read(self) -> dict[str, Any]:
        if self._fresh():
            return self._payload  # type: ignore[return-value]
        async with self._lock:  # concurrent readers wait for one refresh
            if not self._fresh():
                await self._refresh()
                self._at = time.time()
                self._payload = self._build()
        return self._payload  # type: ignore[return-value]

    def _fresh(self) -> bool:
        return self._payload is not None and time.time() - self._at < self.ttl_s

    async def _refresh(self) -> None:
        svc = self.service
        slots = [
            base if acc == DEFAULT_ACCOUNT else f"{base}@{acc}" for base, acc in svc._slots()
        ]
        due = []
        for slot in slots:
            if svc._safe_get(slot) is None:
                continue
            known = svc.usage.get(slot)
            if known is not None and known.known and known.age_s() < self.ttl_s:
                continue
            due.append(slot)

        async def one(slot: str) -> None:
            try:
                await svc.fetch_usage(slot)
                self._errors.discard(slot)
            except Exception:  # isolated; the response says only "error"
                self._errors.add(slot)

        await asyncio.gather(*(one(s) for s in due))

    def _build(self) -> dict[str, Any]:
        svc = self.service
        now = time.time()
        labels = {(p, a.id): a.label for p in PROVIDER_LABELS for a in svc.accounts.list(p)}
        accounts = []
        for base, acc in svc._slots():
            slot = base if acc == DEFAULT_ACCOUNT else f"{base}@{acc}"
            credential = svc._safe_get(slot)
            snap = svc.usage.get(slot)
            known = snap is not None and snap.known
            if credential is None:
                connection, status = "not_connected", "not_connected"
            else:
                connection = "expired" if credential.is_expired(now=now) else "connected"
                status = "ok" if known else ("error" if slot in self._errors else "unknown")
            accounts.append(
                {
                    "slot": slot,
                    "account_id": acc,
                    "provider": base,
                    "provider_label": PROVIDER_LABELS[base],
                    "label": "Default" if acc == DEFAULT_ACCOUNT else labels.get((base, acc), acc),
                    "connection": connection,
                    "plan": (snap.plan or None) if known and snap else None,
                    "credits_balance": (snap.credits_balance or None) if known and snap else None,
                    "observed_at": _iso(snap.taken_at) if known and snap else None,
                    "stale": (snap.age_s(now=now) > STALE_AFTER_S) if known and snap else None,
                    "reset_credits": _reset_credits(snap) if known and snap else None,
                    "usage_status": status,
                    "windows": (
                        [
                            {
                                "label": w.label,
                                "used_percent": w.used_percent,
                                "resets_at": _iso(w.resets_at) if w.resets_at > 0 else None,
                            }
                            for w in snap.windows
                        ]
                        if known and snap
                        else None
                    ),
                }
            )
        return {
            "schema_version": SCHEMA_VERSION,
            "generated_at": _iso(time.time()),
            "cache_ttl_s": self.ttl_s,
            "accounts": accounts,
        }


async def authorize(request: Any, guard: Any | None) -> None:
    """Read key first; otherwise the ordinary admin guard. With a configured key and a
    non-matching bearer, a refusal is always 401."""
    if guard is None or read_key_matches(request):
        return
    fn = guard.dependency
    try:
        params = inspect.signature(fn).parameters
        result = fn(request) if "request" in params else fn()
        if inspect.isawaitable(result):
            await result
    except Exception as error:
        from fastapi import HTTPException

        if isinstance(error, HTTPException) and not (configured_key() and bearer(request)):
            raise
        raise HTTPException(status_code=401, detail="unauthorized") from None
