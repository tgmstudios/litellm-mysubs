"""GET /mysubs/api/usage: a read-only, cached, per-account quota view."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any, ClassVar

import pytest
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.testclient import TestClient

from litellm_mysubs.catalog.usage import UsageSnapshot, Window
from litellm_mysubs.credentials.file_store import FileCredentialStore
from litellm_mysubs.credentials.store import Credential
from litellm_mysubs.ui import mount
from litellm_mysubs.ui.service import MySubsService

KEY = "fake-read-key-1234567890"
ADMIN = "fake-admin-key"
SECRET_TOKEN = "SECRET-ACCESS-TOKEN"
SECRET_REFRESH = "SECRET-REFRESH-TOKEN"


class FakeRouter:
    model_list: ClassVar[list[Any]] = []

    def set_model_list(self, m: Any) -> None:
        self.model_list = m


def _admin_guard() -> Any:
    async def guard(request: Request) -> str:
        if request.headers.get("authorization") == f"Bearer {ADMIN}":
            return "admin"
        raise HTTPException(status_code=401, detail="admin only")

    return Depends(guard)


def _snap(pct: float, plan: str = "plus", label: str = "5h") -> UsageSnapshot:
    return UsageSnapshot(
        windows=(Window(label=label, used_percent=pct, resets_at=time.time() + 3600),),
        plan=plan,
        taken_at=time.time(),
    )


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setenv("MYSUBS_USAGE_API_KEY", KEY)
    service = MySubsService(
        store=FileCredentialStore(tmp_path / "c.json"), router_source=lambda: FakeRouter()
    )
    far = time.time() + 3600
    for slot in ("openai-codex", "google-antigravity"):
        service.store.set(
            slot,
            Credential(
                provider=slot,  # type: ignore[arg-type]
                access_token=SECRET_TOKEN,
                refresh_token=SECRET_REFRESH,
                expires_at=far,
                project_id="proj-secretish",
            ),
        )
    work = service.add_account("openai-codex", "Work")
    service.store.set(
        work.slot,
        Credential(
            provider="openai-codex",
            access_token=SECRET_TOKEN,
            refresh_token=SECRET_REFRESH,
            expires_at=far,
        ),
    )
    calls: list[str] = []

    async def fetch(_self: Any, slot: str) -> UsageSnapshot:
        calls.append(slot)
        await asyncio.sleep(0.02)
        snap = {"openai-codex": _snap(10), work.slot: _snap(77, "team")}.get(slot)
        if slot == "google-antigravity":
            raise RuntimeError(f"upstream said {SECRET_TOKEN} boom body")
        assert snap is not None
        service.usage[slot] = snap
        return snap

    monkeypatch.setattr(MySubsService, "fetch_usage", fetch)
    app = FastAPI()
    mount(app, service, guard=_admin_guard())
    return TestClient(app), service, calls, work


def _get(client: TestClient, key: str | None = KEY, **kw: Any) -> Any:
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    return client.get("/mysubs/api/usage", headers=headers, **kw)


class TestAuthBoundaries:
    def test_read_key_works_for_usage(self, env: Any) -> None:
        assert _get(env[0]).status_code == 200

    def test_admin_still_works(self, env: Any) -> None:
        assert _get(env[0], ADMIN).status_code == 200

    def test_no_credentials_is_401(self, env: Any) -> None:
        assert _get(env[0], None).status_code == 401

    def test_wrong_key_fails_closed_with_401(self, env: Any) -> None:
        assert _get(env[0], "nope").status_code == 401

    def test_key_in_query_is_not_accepted(self, env: Any) -> None:
        r = env[0].get("/mysubs/api/usage", params={"key": KEY, "api_key": KEY})
        assert r.status_code == 401

    def test_read_key_cannot_reach_anything_else(self, env: Any) -> None:
        client = env[0]
        h = {"Authorization": f"Bearer {KEY}"}
        assert client.get("/mysubs/api/state", headers=h).status_code == 401
        assert client.get("/mysubs/", headers=h).status_code == 401
        for route in ("connect", "discover", "apply", "disconnect", "refresh"):
            r = client.post(f"/mysubs/{route}/openai-codex", headers=h, follow_redirects=False)
            assert r.status_code == 401, route
        r = client.post("/mysubs/accounts/anthropic", headers=h, data={"label": "x"})
        assert r.status_code == 401
        assert env[1].accounts.list("anthropic") == []

    def test_without_a_configured_key_only_admin_gets_in(
        self, env: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("MYSUBS_USAGE_API_KEY")
        assert _get(env[0], KEY).status_code == 401
        assert _get(env[0], ADMIN).status_code == 200

    def test_blank_configured_key_never_matches_an_empty_bearer(
        self, env: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("MYSUBS_USAGE_API_KEY", "  ")
        r = env[0].get("/mysubs/api/usage", headers={"Authorization": "Bearer "})
        assert r.status_code == 401


class TestPayload:
    def test_schema_and_per_account_isolation(self, env: Any) -> None:
        client, _service, _, work = env
        body = _get(client).json()
        assert body["schema_version"] == 1
        assert body["generated_at"].endswith("Z")
        by = {a["slot"]: a for a in body["accounts"]}
        codex, other = by["openai-codex"], by[work.slot]
        assert codex["provider"] == "openai-codex" and codex["account_id"] == "default"
        assert other["account_id"] == work.id and other["label"] == "Work"
        assert codex["windows"][0]["used_percent"] == 10
        assert other["windows"][0]["used_percent"] == 77
        assert codex["plan"] == "plus" and other["plan"] == "team"
        assert codex["connection"] == "connected"
        assert codex["usage_status"] == "ok" and codex["stale"] is False
        assert codex["observed_at"].endswith("Z")

    def test_window_resets_iso(self, env: Any) -> None:
        by = {a["slot"]: a for a in _get(env[0]).json()["accounts"]}
        assert by["openai-codex"]["windows"][0]["resets_at"].endswith("Z")
        assert "subscription_renews_at" not in by["openai-codex"]

    def test_unavailable_usage_is_null_never_zero(self, env: Any) -> None:
        by = {a["slot"]: a for a in _get(env[0]).json()["accounts"]}
        g = by["google-antigravity"]
        assert g["windows"] is None and g["plan"] is None and g["observed_at"] is None
        assert g["usage_status"] == "error" and g["stale"] is None
        assert by["anthropic"]["connection"] == "not_connected"
        assert by["anthropic"]["windows"] is None
        assert by["anthropic"]["usage_status"] == "not_connected"

    def test_a_provider_failure_does_not_break_the_others(self, env: Any) -> None:
        r = _get(env[0])
        assert r.status_code == 200
        ok = [a for a in r.json()["accounts"] if a["usage_status"] == "ok"]
        assert len(ok) == 2

    def test_no_secrets_or_raw_errors_leak(self, env: Any) -> None:
        text = _get(env[0]).text
        for secret in (SECRET_TOKEN, SECRET_REFRESH, "proj-secretish", "boom"):
            assert secret not in text, secret
        assert "access_token" not in text and "refresh_token" not in text
        json.loads(text)

    def test_window_labels_are_not_merged_across_providers(self, env: Any) -> None:
        by = {a["slot"]: a for a in _get(env[0]).json()["accounts"]}
        assert [w["label"] for w in by["openai-codex"]["windows"]] == ["5h"]

    def test_stale_snapshot_is_flagged(self, env: Any) -> None:
        from litellm_mysubs.ui.usage_api import UsageApi

        _, service, _, _ = env
        service.usage["openai-codex"] = UsageSnapshot(
            windows=(Window("5h", 5.0),), plan="plus", taken_at=time.time() - 3600
        )
        codex = {a["slot"]: a for a in UsageApi(service)._build()["accounts"]}["openai-codex"]
        assert codex["stale"] is True and codex["usage_status"] == "ok"


class TestCacheAndCoalescing:
    def test_second_read_within_ttl_does_not_hit_providers(self, env: Any) -> None:
        client, _, calls, _ = env
        _get(client)
        n = len(calls)
        assert n >= 1
        _get(client)
        assert len(calls) == n

    def test_ttl_expiry_refreshes(self, env: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        client, service, calls, _ = env
        _get(client)
        n = len(calls)
        from litellm_mysubs.ui import usage_api

        real = time.time
        monkeypatch.setattr(usage_api.time, "time", lambda: real() + 61)
        service.usage.clear()
        _get(client)
        assert len(calls) > n

    async def test_concurrent_reads_coalesce_into_one_refresh(self, env: Any) -> None:
        import httpx

        client, _service, calls, _ = env
        app = client.app
        transport = httpx.ASGITransport(app=app)  # type: ignore[arg-type]
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as ac:
            h = {"Authorization": f"Bearer {KEY}"}
            rs = await asyncio.gather(*(ac.get("/mysubs/api/usage", headers=h) for _ in range(8)))
        assert all(r.status_code == 200 for r in rs)
        assert sorted(calls) == sorted(set(calls)), calls  # each slot fetched once
