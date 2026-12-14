"""OpenCode Go usage: `GET https://opencode.ai/inference/go/v1/usage`.

Kept apart from `usage.py` / `usage_probe.py` (owned elsewhere). Interface:

    parse(payload, *, now=None) -> UsageSnapshot      # pure
    async probe(credential, *, client) -> UsageSnapshot   # never raises

Documented shape (https://opencode.ai/docs/go/):

    {"usage": {"rolling": {"status": "ok", "percent": 30, "resetsAt": "2026-11-21T15:00:00.000Z"},
               "weekly":  {"status": "rate-limited", "percent": 100, "resetsAt": "..."},
               "monthly": {"status": "ok", "percent": 50, "resetsAt": "..."}}}

`rolling` is the 5-hour window, `weekly` resets Mondays 00:00 UTC, `monthly` follows the
billing cycle. `percent` is already 0-100. `rate-limited` forces 100 even if `percent`
lags. Windows come back labelled "5h", "weekly", "monthly", in that order; a meter that is
missing or malformed is omitted rather than drawn as 0%.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from datetime import datetime
from typing import Any, Final

import httpx

from ..credentials.store import Credential
from ..opencode_go import USAGE_URL, USER_AGENT
from .usage import UsageSnapshot, Window

_METERS: Final = (("rolling", "5h"), ("weekly", "weekly"), ("monthly", "monthly"))
_TIMEOUT_S: Final = 15.0


def _epoch(raw: object) -> float:
    if not isinstance(raw, str) or not raw:
        return 0.0
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return 0.0


def parse(payload: Mapping[str, Any], *, now: float | None = None) -> UsageSnapshot:
    usage = payload.get("usage")
    if not isinstance(usage, Mapping):
        return UsageSnapshot()
    windows: list[Window] = []
    for key, label in _METERS:
        meter = usage.get(key)
        if not isinstance(meter, Mapping):
            continue
        percent = meter.get("percent")
        if isinstance(percent, bool) or not isinstance(percent, int | float):
            if meter.get("status") != "rate-limited":
                continue
            percent = 100
        if meter.get("status") == "rate-limited":
            percent = 100
        windows.append(
            Window(
                label=label,
                used_percent=float(min(100.0, max(0.0, percent))),
                resets_at=_epoch(meter.get("resetsAt")),
            )
        )
    if not windows:
        return UsageSnapshot()
    return UsageSnapshot(
        windows=tuple(windows), plan="Go", taken_at=time.time() if now is None else now
    )


async def probe(credential: Credential, *, client: httpx.AsyncClient) -> UsageSnapshot:
    """Official usage endpoint. Any failure (401/403 entitlement, network, bad body) is an
    empty snapshot, as in `usage_probe.probe`."""
    try:
        response = await client.get(
            USAGE_URL,
            headers={
                "Authorization": f"Bearer {credential.access_token}",
                "User-Agent": USER_AGENT,
                "accept": "application/json",
            },
            timeout=_TIMEOUT_S,
        )
        if response.status_code != 200:
            return UsageSnapshot()
        payload = response.json()
    except Exception:
        return UsageSnapshot()
    return parse(payload) if isinstance(payload, dict) else UsageSnapshot()
