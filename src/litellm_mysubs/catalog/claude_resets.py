"""Read-only probe for banked Claude usage resets (undocumented, observed shape).

GET /api/oauth/usage?cedar_ember=1&skip_spend=1 -> {"cedar_ember": {"eligible": true,
"grants": [{"resets_left": int, "starts_at": ISO, "ends_at": ISO, "paused": bool,
"clears": ["five_hour", "seven_day"]}]}}. Never redeems. Returns no identifiers.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Final

import httpx

CLAUDE_RESETS_URL: Final = "https://api.anthropic.com/api/oauth/usage?cedar_ember=1&skip_spend=1"
TIMEOUT_S: Final = 5.0
MAX_GRANTS: Final = 32
MAX_CLEARS: Final = 8
MAX_COUNT: Final = 1000


def _parse_ts(value: Any) -> datetime | None:
    if not isinstance(value, str) or len(value) > 64:
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


def _kind(clears: Any) -> str:
    if not isinstance(clears, list):
        return "unknown"
    names = sorted({c for c in clears[:MAX_CLEARS] if isinstance(c, str) and 0 < len(c) <= 32})
    return "+".join(names) if names else "unknown"


def parse(payload: Any, now: datetime | None = None) -> dict[str, Any] | None:
    """None = unknown/ineligible/malformed; {available_count: 0, ...} = known none."""
    now = now or datetime.now(UTC)
    if not isinstance(payload, dict):
        return None
    ce = payload.get("cedar_ember")
    if not isinstance(ce, dict) or ce.get("eligible") is not True:
        return None
    grants = ce.get("grants")
    if not isinstance(grants, list):
        return None
    credits: list[dict[str, Any]] = []
    for g in grants[:MAX_GRANTS]:
        if not isinstance(g, dict) or (
            g.get("paused") is not False and g.get("paused") is not None
        ):
            continue
        n = g.get("resets_left")
        if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
            continue
        start, end = _parse_ts(g.get("starts_at")), _parse_ts(g.get("ends_at"))
        if (start and start > now) or (end and end <= now):
            continue
        kind = _kind(g.get("clears"))
        exp = end.isoformat() if end else None
        # A combined grant (one reset clearing several windows) is one credit.
        credits.extend({"kind": kind, "expires_at": exp} for _ in range(min(n, MAX_COUNT)))
        credits = credits[:MAX_COUNT]
    return {"available_count": len(credits), "credits": credits}


async def probe(client: httpx.AsyncClient, headers: dict[str, str]) -> dict[str, Any] | None:
    try:
        resp = await client.get(CLAUDE_RESETS_URL, headers=headers, timeout=TIMEOUT_S)
        if resp.status_code != 200:
            return None
        return parse(resp.json())
    except (httpx.HTTPError, ValueError):
        return None
