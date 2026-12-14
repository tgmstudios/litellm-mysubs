"""Explicit OpenCode Go model verification: mocked transport only, no real requests."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx
import pytest

from litellm_mysubs.catalog.discovery import DiscoveredModel
from litellm_mysubs.credentials.file_store import FileCredentialStore
from litellm_mysubs.credentials.store import Credential
from litellm_mysubs.ui.service import MySubsService


def _svc(tmp_path: Any, handler: Any, calls: list[httpx.Request]) -> MySubsService:
    def record(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return handler(request)

    svc = MySubsService(
        store=FileCredentialStore(tmp_path / "credentials.json"),
        router_source=lambda: None,
        client_factory=lambda: httpx.AsyncClient(transport=httpx.MockTransport(record)),
        verification_path=tmp_path / "verification.json",
    )
    return svc


def _connect(svc: MySubsService, slot: str, key: str) -> None:
    svc.store.set(slot, Credential(provider="opencode-go", access_token=key))  # type: ignore[arg-type]


def _models() -> list[DiscoveredModel]:
    return [DiscoveredModel("glm-5", "glm-5", False, "listed; not probed")]


@pytest.mark.asyncio
async def test_verify_ok_uses_account_key_session_and_persists(tmp_path: Any) -> None:
    calls: list[httpx.Request] = []
    svc = _svc(tmp_path, lambda r: httpx.Response(200, json={"choices": [{}]}), calls)
    acct = svc.add_account("opencode-go", "second")
    slot = f"opencode-go@{acct.id}"
    _connect(svc, "opencode-go", "key-default")
    _connect(svc, slot, "key-second")
    svc.discovered[slot] = _models()

    model = await svc.verify_model(slot, "glm-5")

    assert model.verified and not model.refused
    assert len(calls) == 1
    req = calls[0]
    assert req.headers["authorization"] == "Bearer key-second"
    assert req.headers["x-opencode-session"].startswith("mysubs-verify-")
    assert req.headers["user-agent"].startswith("litellm-mysubs/")
    assert b'"max_tokens":1' in req.content.replace(b" ", b"")
    # survives a fresh discovery (which never probes)
    again = svc._overlay_verification(slot, _models())
    assert again[0].verified
    # other account unaffected
    assert not svc._overlay_verification("opencode-go", _models())[0].verified


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "body", "verified", "refused"),
    [
        (404, "nope", False, True),
        (400, '{"error":"model not supported"}', False, True),
        (401, "bad key", False, False),
        (429, "slow", False, False),
        (500, "x", False, False),
        (200, '{"error":{"message":"quota"}}', False, False),
        (200, "<html>ok</html>", False, False),
        (200, '{"choices":[]}', False, False),
    ],
)
async def test_verify_failures_are_honest(
    tmp_path: Any, status: int, body: str, verified: bool, refused: bool
) -> None:
    svc = _svc(tmp_path, lambda r: httpx.Response(status, content=body.encode()), [])
    _connect(svc, "opencode-go", "k")
    svc.discovered["opencode-go"] = _models()
    model = await svc.verify_model("opencode-go", "glm-5")
    assert (model.verified, model.refused) == (verified, refused)
    assert model.note
    assert svc._overlay_verification("opencode-go", _models())[0].refused is refused


@pytest.mark.asyncio
async def test_verify_transport_error_is_unverified(tmp_path: Any) -> None:
    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down")

    svc = _svc(tmp_path, boom, [])
    _connect(svc, "opencode-go", "k")
    svc.discovered["opencode-go"] = _models()
    model = await svc.verify_model("opencode-go", "glm-5")
    assert not model.verified and not model.refused and model.note


@pytest.mark.asyncio
async def test_verify_refuses_bad_targets_without_spending(tmp_path: Any) -> None:
    calls: list[httpx.Request] = []
    svc = _svc(tmp_path, lambda r: httpx.Response(200), calls)
    with pytest.raises(LookupError):
        await svc.verify_model("anthropic", "x")
    with pytest.raises(LookupError):
        await svc.verify_model("opencode-go", "glm-5")  # not connected
    _connect(svc, "opencode-go", "k")
    with pytest.raises(LookupError):
        await svc.verify_model("opencode-go", "glm-5")  # not discovered
    with pytest.raises(LookupError):
        await svc.verify_model("opencode-go@ghost", "glm-5")
    assert calls == []


@pytest.mark.asyncio
async def test_discover_makes_no_chat_request(tmp_path: Any) -> None:
    calls: list[httpx.Request] = []

    def handler(r: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{"id": "glm-5", "type": "chat"}]})

    svc = _svc(tmp_path, handler, calls)
    _connect(svc, "opencode-go", "k")
    found = await svc.discover("opencode-go")
    assert [m.verified for m in found] == [False]
    assert all(c.method == "GET" for c in calls)


@pytest.mark.asyncio
async def test_verdict_not_inherited_after_key_change_or_removal(tmp_path: Any) -> None:
    svc = _svc(tmp_path, lambda r: httpx.Response(200, json={"choices": [{}]}), [])
    _connect(svc, "opencode-go", "key-a")
    svc.discovered["opencode-go"] = _models()
    assert (await svc.verify_model("opencode-go", "glm-5")).verified
    _connect(svc, "opencode-go", "key-b")
    assert not svc._overlay_verification("opencode-go", _models())[0].verified
    _connect(svc, "opencode-go", "key-a")
    assert svc._overlay_verification("opencode-go", _models())[0].verified
    svc.disconnect("opencode-go")
    _connect(svc, "opencode-go", "key-a")
    assert not svc._overlay_verification("opencode-go", _models())[0].verified


@pytest.mark.asyncio
async def test_key_changed_in_flight_discards_result_and_no_secret_stored(tmp_path: Any) -> None:
    holder: dict[str, MySubsService] = {}

    def handler(r: httpx.Request) -> httpx.Response:
        _connect(holder["svc"], "opencode-go", "key-new")
        return httpx.Response(200, json={"choices": [{}]})

    svc = _svc(tmp_path, handler, [])
    holder["svc"] = svc
    _connect(svc, "opencode-go", "key-old-SECRET")
    svc.discovered["opencode-go"] = _models()
    with pytest.raises(LookupError):
        await svc.verify_model("opencode-go", "glm-5")
    assert not svc._overlay_verification("opencode-go", _models())[0].verified
    assert (
        "SECRET" not in (tmp_path / "verification.json").read_text()
        if (tmp_path / "verification.json").exists()
        else True
    )


@pytest.mark.asyncio
async def test_concurrent_rediscovery_keeps_other_models(tmp_path: Any) -> None:
    svc = _svc(tmp_path, lambda r: httpx.Response(200, json={"choices": [{}]}), [])
    _connect(svc, "opencode-go", "k")
    svc.discovered["opencode-go"] = [*_models(), DiscoveredModel("kimi", "kimi", False, "x")]
    await asyncio.gather(
        svc.verify_model("opencode-go", "glm-5"), svc.verify_model("opencode-go", "kimi")
    )
    assert all(m.verified for m in svc.discovered["opencode-go"])


@pytest.mark.asyncio
async def test_transport_error_note_has_no_exception_text(tmp_path: Any) -> None:
    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Bearer key-SECRET")

    svc = _svc(tmp_path, boom, [])
    _connect(svc, "opencode-go", "key-SECRET")
    svc.discovered["opencode-go"] = _models()
    model = await svc.verify_model("opencode-go", "glm-5")
    assert "SECRET" not in model.note
    assert "SECRET" not in (tmp_path / "verification.json").read_text()
