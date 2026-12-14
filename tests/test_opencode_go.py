"""OpenCode Go: credentials, deployment shape, session headers, discovery, usage."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from litellm_mysubs import opencode_go
from litellm_mysubs.catalog import deployments, discovery, opencode_go_usage
from litellm_mysubs.credentials.env_store import EnvCredentialStore
from litellm_mysubs.credentials.store import PROVIDER_IDS, Credential

USAGE = {
    "usage": {
        "rolling": {"status": "ok", "percent": 30, "resetsAt": "2026-11-21T15:00:00.000Z"},
        "weekly": {"status": "rate-limited", "percent": 99, "resetsAt": "2026-11-23T00:00:00.000Z"},
        "monthly": {"status": "ok", "percent": 50, "resetsAt": "2026-12-01T00:00:00.000Z"},
    }
}
CRED = Credential(provider="opencode-go", access_token="go-key")


def test_provider_registered_and_env_key() -> None:
    assert "opencode-go" in PROVIDER_IDS
    cred = EnvCredentialStore({"OPENCODE_API_KEY": "k"}).get("opencode-go")
    assert cred is not None and cred.access_token == "k" and cred.refresh_token == ""
    assert not cred.is_expired()
    assert EnvCredentialStore({}).get("opencode-go") is None


def test_deployment_shape() -> None:
    model = discovery.DiscoveredModel(wire_name="kimi-k3", suggested_name="kimi-k3", verified=False)
    dep = deployments.to_deployment(model, "opencode-go")
    assert dep["model_name"] == "mysubs/opencode-go/kimi-k3"
    assert dep["litellm_params"]["model"] == "openai/kimi-k3"
    assert dep["litellm_params"]["api_base"] == opencode_go.BASE_URL
    assert dep["model_info"]["mysubs_provider"] == "opencode-go"
    assert "api_key" not in dep["litellm_params"]


def test_delegate_kwargs_session_header() -> None:
    kw = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
    a = opencode_go.delegate_kwargs(kw, "tok")
    b = opencode_go.delegate_kwargs(kw, "tok")
    assert a["api_key"] == "tok"
    assert (
        a["extra_headers"][opencode_go.SESSION_HEADER]
        == b["extra_headers"][opencode_go.SESSION_HEADER]
    )
    assert a["extra_headers"]["User-Agent"].startswith("litellm-mysubs/")
    own = opencode_go.delegate_kwargs({**kw, "extra_headers": {"X-OpenCode-Session": "mine"}}, "t")
    assert own["extra_headers"]["X-OpenCode-Session"] == "mine"
    assert opencode_go.SESSION_HEADER not in own["extra_headers"]


def test_usage_parse() -> None:
    snap = opencode_go_usage.parse(USAGE, now=1.0)
    assert [w.label for w in snap.windows] == ["5h", "weekly", "monthly"]
    assert [w.used_percent for w in snap.windows] == [30.0, 100.0, 50.0]  # rate-limited => 100
    assert snap.windows[0].resets_at == 1795273200.0  # 2026-11-21T15:00Z
    assert snap.known and snap.plan == "Go"


@pytest.mark.parametrize("payload", [{}, {"usage": None}, {"usage": {"rolling": {"percent": "x"}}}])
def test_usage_parse_empty(payload: dict) -> None:
    assert not opencode_go_usage.parse(payload).known


def _client(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def test_probe_ok_and_failures() -> None:
    seen: list[httpx.Request] = []

    def ok(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=USAGE)

    async def run(handler) -> object:
        async with _client(handler) as c:
            return await opencode_go_usage.probe(CRED, client=c)

    assert asyncio.run(run(ok)).known  # type: ignore[attr-defined]
    assert str(seen[0].url) == opencode_go.USAGE_URL
    assert seen[0].headers["authorization"] == "Bearer go-key"
    forbidden = lambda r: httpx.Response(403, json={"type": "error"})  # noqa: E731
    assert not asyncio.run(run(forbidden)).known  # type: ignore[attr-defined]


def test_discovery_lists_chat_models_only() -> None:
    body = {
        "data": [
            {"id": "kimi-k3"},
            {"id": "qwen3-embedding-8b"},
            {"id": "jev-1.14"},
            {"id": "glm-5.4", "type": "chat"},
            {"id": "other", "type": "decision"},
        ]
    }

    async def run() -> list[discovery.DiscoveredModel]:
        async with _client(lambda r: httpx.Response(200, content=json.dumps(body))) as c:
            return await discovery._discover_opencode_go(CRED, client=c)

    assert [m.wire_name for m in asyncio.run(run())] == ["kimi-k3", "glm-5.4"]


def test_login_cli_rejects_api_key_provider():
    import pytest

    from litellm_mysubs.login_cli import resolve_provider

    with pytest.raises(SystemExit, match="OPENCODE_API_KEY"):
        resolve_provider("opencode-go")
