"""Read-only banked Codex resets: probe, API payload, dashboard."""

from __future__ import annotations

import time
from types import SimpleNamespace

import httpx
import pytest

from litellm_mysubs.catalog import usage_probe
from litellm_mysubs.catalog.usage import (
    ResetCredits,
    UsageSnapshot,
    Window,
    from_codex_usage,
    parse_reset_credits,
)
from litellm_mysubs.credentials.store import Credential
from litellm_mysubs.ui import app
from litellm_mysubs.ui.usage_api import _reset_credits

CRED = Credential("openai-codex", "tok")
USAGE = {
    "plan_type": "plus",
    "rate_limit": {"primary_window": {"used_percent": 4, "reset_at": 1789830279}},
}
GOOD = {
    "available_count": 3,
    "credits": [
        {
            "status": "available",
            "reset_type": "codex_rate_limits",
            "expires_at": "2026-10-01T00:00:00Z",
        },
        {"status": "available", "reset_type": "codex_rate_limits", "expires_at": None},
        {"status": "used", "reset_type": "codex_rate_limits", "expires_at": "2026-10-02T00:00:00Z"},
        {"status": "available", "reset_type": "other", "expires_at": None},
        {"status": "available", "reset_type": "codex_rate_limits", "expires_at": "garbage"},
    ],
}


def _run(routes):
    seen = []

    def handle(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        r = routes[req.url.path]
        if isinstance(r, Exception):
            raise r
        return httpx.Response(r[0], json=r[1])

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as c:
            return await usage_probe.probe(CRED, client=c)

    import asyncio

    return asyncio.run(go()), seen


def test_parse_filters_and_keeps_nonexpiring():
    rc = parse_reset_credits(GOOD)
    assert rc == ResetCredits(3, (("codex", 1790812800.0), ("codex", None)))  # partial list is fine


@pytest.mark.parametrize("bad", [None, [], {}, {"available_count": True}, {"available_count": -1},
                                 {"available_count": "2"}, {"available_count": 1.5}])
def test_parse_rejects_bad(bad):
    assert parse_reset_credits(bad) is None


def test_expiries_never_exceed_count():
    assert parse_reset_credits({**GOOD, "available_count": 1}).expires_at == (1790812800.0,)


def test_probe_uses_endpoint_with_same_auth_and_5s_timeout():
    snap, seen = _run(
        {
            "/backend-api/wham/usage": (200, USAGE),
            "/backend-api/wham/rate-limit-reset-credits": (200, GOOD),
        }
    )
    assert snap.reset_credits.available_count == 3 and snap.windows[0].used_percent == 4
    a, b = seen
    assert b.method == "GET" and b.headers["authorization"] == "Bearer tok"
    assert b.extensions["timeout"]["read"] == 5.0
    assert a.headers["authorization"] == b.headers["authorization"]


@pytest.mark.parametrize(
    "resp", [(500, {}), (200, ["x"]), (200, {"available_count": "no"}), httpx.ConnectError("x")]
)
def test_error_preserves_windows_and_falls_back_to_usage_count(resp):
    fallback = {**USAGE, "rate_limit_reset_credits": {"available_count": 2}}
    snap, _ = _run(
        {
            "/backend-api/wham/usage": (200, fallback),
            "/backend-api/wham/rate-limit-reset-credits": resp,
        }
    )
    assert snap.windows[0].used_percent == 4 and snap.plan == "plus"
    assert snap.reset_credits == ResetCredits(2, ())


def test_error_without_fallback_is_none_and_windows_kept():
    snap, _ = _run(
        {
            "/backend-api/wham/usage": (200, USAGE),
            "/backend-api/wham/rate-limit-reset-credits": (404, {}),
        }
    )
    assert snap.reset_credits is None and snap.windows


def test_endpoint_wins_over_usage_fallback():
    snap, _ = _run(
        {
            "/backend-api/wham/usage": (
                200,
                {**USAGE, "rate_limit_reset_credits": {"available_count": 9}},
            ),
            "/backend-api/wham/rate-limit-reset-credits": (
                200,
                {"available_count": 0, "credits": []},
            ),
        }
    )
    assert snap.reset_credits == ResetCredits(0, ())


def test_usage_failure_makes_no_second_request():
    snap, seen = _run({"/backend-api/wham/usage": (401, {})})
    assert not snap.known and len(seen) == 1


def test_fallback_parse_only():
    snap = from_codex_usage({**USAGE, "rate_limit_reset_credits": {"available_count": 1}}, now=1.0)
    assert snap.reset_credits == ResetCredits(1, ())
    assert from_codex_usage(USAGE, now=1.0).reset_credits is None


def test_api_shape():
    assert _reset_credits(UsageSnapshot()) is None
    out = _reset_credits(
        SimpleNamespace(reset_credits=ResetCredits(3, (("codex", 1790812800.0), ("codex", None))))
    )
    assert out == {
        "available_count": 3,
        "credits": [
            {"kind": "codex", "expires_at": "2026-10-01T00:00:00Z"},
            {"kind": "codex", "expires_at": None},
        ],
    }
    assert "id" not in str(out)


def test_dashboard_renders_and_marks_for_local_countdown():
    now = time.time()
    usage = UsageSnapshot(
        windows=(Window("5h", 1.0, now + 60),),
        plan="plus",
        taken_at=now,
        reset_credits=ResetCredits(2, (("5h + weekly", now + 3600), ("codex", None))),
    )
    html = app._usage(SimpleNamespace(usage=usage))
    assert "2 banked resets" in html and 'data-kind="bank"' in html and "no expiry" in html
    none = app._usage(SimpleNamespace(usage=UsageSnapshot(windows=usage.windows, taken_at=now)))
    assert "banked" not in none
    one = app._usage(
        SimpleNamespace(
            usage=UsageSnapshot(windows=usage.windows, taken_at=now, reset_credits=ResetCredits(1))
        )
    )
    assert "1 banked reset" in one and "resets " in one
    assert "72 * 3600" in app._shell("")


# --- Claude -----------------------------------------------------------------------------
from litellm_mysubs.catalog.usage import claude_kind, from_claude_resets  # noqa: E402

ANTHROPIC = Credential("anthropic", "ctok")
CLAUDE_USAGE = {"five_hour": {"utilization": 15.0, "resets_at": "2026-09-19T12:30:00+00:00"}}


def _grant(clears, ends="2099-01-01T00:00:00Z", n=1):
    return {"resets_left": n, "starts_at": "2026-01-01T00:00:00Z", "ends_at": ends,
            "paused": False, "clears": clears}


def test_claude_kind_friendly():
    assert claude_kind("five_hour") == "5h"
    assert claude_kind("seven_day") == "weekly"
    assert claude_kind("five_hour+seven_day") == "5h + weekly"
    assert claude_kind("x") == "x" and claude_kind(None) == "unknown"


def test_from_claude_resets_none_and_zero():
    assert from_claude_resets(None) is None
    assert from_claude_resets({"available_count": 0, "credits": []}) == ResetCredits(0, ())


def _run_claude(reset_response):
    import asyncio

    seen = []

    def handle(req):
        seen.append(req)
        if req.url.query:
            if isinstance(reset_response, Exception):
                raise reset_response
            return httpx.Response(reset_response[0], json=reset_response[1])
        return httpx.Response(200, json=CLAUDE_USAGE)

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as c:
            return await usage_probe.probe(ANTHROPIC, client=c)

    return asyncio.run(go()), seen


def test_claude_probe_banked_friendly_with_real_headers():
    body = {"cedar_ember": {"eligible": True, "grants": [
        _grant(["five_hour"]), _grant(["five_hour", "seven_day"], ends=None)]}}
    snap, seen = _run_claude((200, body))
    assert [k for k, _ in snap.reset_credits.credits] == ["5h", "5h + weekly"]
    assert snap.reset_credits.credits[1][1] is None and snap.windows
    usage_req, reset_req = seen
    for name in ("authorization", "anthropic-beta", "user-agent"):
        assert reset_req.headers[name] == usage_req.headers[name]
    assert reset_req.headers["user-agent"].startswith("litellm-mysubs/")
    out = _reset_credits(snap)
    assert [c["kind"] for c in out["credits"]] == ["5h", "5h + weekly"]
    assert out["credits"][0]["expires_at"] == "2099-01-01T00:00:00Z"
    html = app._usage(SimpleNamespace(usage=snap))
    assert "5h + weekly no expiry" in html and "2 banked resets" in html


@pytest.mark.parametrize(
    "resp",
    [
        (500, {}),
        (200, {"cedar_ember": {"eligible": False}}),
        (200, "junk"),
        httpx.ConnectError("x"),
    ],
)
def test_claude_failure_or_ineligible_keeps_windows_reset_credits_none(resp):
    snap, _ = _run_claude(resp)
    assert snap.reset_credits is None and snap.windows[0].used_percent == 15.0
