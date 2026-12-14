import asyncio
from datetime import UTC, datetime

import httpx

from litellm_mysubs.catalog.claude_resets import CLAUDE_RESETS_URL, parse, probe

NOW = datetime(2026, 9, 19, tzinfo=UTC)


def g(**kw):
    d = {"resets_left": 1, "starts_at": "2026-09-01T00:00:00Z", "ends_at": "2026-10-01T00:00:00Z",
         "paused": False, "clears": ["five_hour"]}
    d.update(kw)
    return d


def p(*grants, eligible=True):
    return {"cedar_ember": {"eligible": eligible, "grants": list(grants)}}


def test_basic_and_combined_once():
    r = parse(p(g(), g(clears=["five_hour", "seven_day"])), NOW)
    assert r["available_count"] == 2
    assert r["credits"][1] == {
        "kind": "five_hour+seven_day",
        "expires_at": "2026-10-01T00:00:00+00:00",
    }


def test_unknown_vs_none():
    assert parse({}, NOW) is None
    assert parse(p(eligible=False), NOW) is None
    assert parse(p(), NOW) == {"available_count": 0, "credits": []}


def test_filtered():
    r = parse(
        p(
            g(paused=True),
            g(ends_at="2026-09-01T00:00:00Z"),
            g(starts_at="2026-10-01T00:00:00Z"),
            g(resets_left=0),
            g(resets_left="2"),
            "x",
        ),
        NOW,
    )
    assert r["available_count"] == 0


def test_malformed_and_bounded():
    assert parse(p() | {"cedar_ember": {"eligible": True, "grants": "x"}}, NOW) is None
    assert parse([], NOW) is None
    assert parse(p(g(resets_left=10**9)), NOW)["available_count"] == 1000
    assert parse(p(*[g()] * 100), NOW)["available_count"] == 32
    assert parse(p(g(ends_at="junk")), NOW)["credits"][0]["expires_at"] is None


def run(handler):
    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as c:
            return await probe(c, {"authorization": "Bearer t"})
    return asyncio.run(go())


def test_probe():
    seen = []

    def ok(req):
        seen.append(req)
        return httpx.Response(200, json=p(g(ends_at=None)))

    assert run(ok)["available_count"] == 1
    assert seen[0].method == "GET" and str(seen[0].url) == CLAUDE_RESETS_URL
    assert run(lambda r: httpx.Response(403)) is None
    assert run(lambda r: httpx.Response(200, text="nope")) is None

    def boom(r):
        raise httpx.ConnectError("x")

    assert run(boom) is None
