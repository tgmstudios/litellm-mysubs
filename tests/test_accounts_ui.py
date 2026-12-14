"""The page and its routes with several accounts per provider."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from litellm_mysubs.catalog.discovery import DiscoveredModel
from litellm_mysubs.credentials.file_store import FileCredentialStore
from litellm_mysubs.credentials.store import Credential
from litellm_mysubs.ui import mount
from litellm_mysubs.ui import service as service_module
from litellm_mysubs.ui.service import MySubsService

from .test_accounts_service import FakeRouter


@pytest.fixture
def env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[TestClient, MySubsService, FakeRouter]:
    router = FakeRouter()
    service = MySubsService(
        store=FileCredentialStore(tmp_path / "credentials.json"), router_source=lambda: router
    )
    app = FastAPI()
    mount(app, service, guard=None)

    async def complete(provider: str, request: Any, pasted: str, *, client: Any) -> Credential:
        return Credential(
            provider=provider,  # type: ignore[arg-type]
            access_token=pasted,
            refresh_token="r",
            expires_at=time.time() + 3600,
            project_id="p" if provider == "google-antigravity" else "",
        )

    async def discover(credential: Credential, *, client: Any, probe: Any = False) -> Any:
        return [
            DiscoveredModel(wire_name="m1", suggested_name="m1", family="openai", verified=True)
        ]

    monkeypatch.setattr(service_module.oauth, "complete", complete)
    monkeypatch.setattr(service_module, "discover", discover)
    return TestClient(app), service, router


def _add(client: TestClient, provider: str, label: str) -> str:
    response = client.post(
        f"/mysubs/accounts/{provider}", data={"label": label}, follow_redirects=False
    )
    assert response.status_code == 303, response.text
    return response.headers["location"]


def test_adding_an_account_creates_its_card_with_friendly_label(env: Any) -> None:
    client, service, _ = env
    location = _add(client, "openai-codex", "Personal Plus")
    (account,) = service.accounts.list("openai-codex")
    assert f"card=openai-codex@{account.id}" in location
    body = client.get("/mysubs/").text
    assert f'id="openai-codex@{account.id}"' in body
    assert "Personal Plus" in body
    assert 'id="openai-codex"' in body  # the original card is still there
    assert body.count("Add account") >= 3  # one form per provider


def test_a_label_with_markup_is_escaped_everywhere(env: Any) -> None:
    client, _, _ = env
    _add(client, "anthropic", '<script>alert(1)</script><img src=x onerror=alert(2)>')
    body = client.get("/mysubs/").text
    assert "<script>alert(1)</script>" not in body
    assert "<img src=x" not in body
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in body


def test_each_account_connects_discovers_and_applies_on_its_own(env: Any) -> None:
    client, service, router = env
    _add(client, "openai-codex", "A")
    _add(client, "openai-codex", "B")
    a, b = (acc.slot for acc in service.accounts.list("openai-codex"))

    client.post(f"/mysubs/connect/{a}", follow_redirects=False)
    client.post(f"/mysubs/connect/{b}", follow_redirects=False)
    assert {a, b} <= set(service.pending)
    client.post(f"/mysubs/paste/{b}", data={"pasted": "TOKEN-B"}, follow_redirects=False)
    assert service.store.get(b).access_token == "TOKEN-B"  # type: ignore[union-attr]
    assert service.store.get(a) is None and a in service.pending

    client.post(f"/mysubs/discover/{b}", follow_redirects=False)
    client.post(f"/mysubs/apply/{b}", data={"chosen": ["m1"]}, follow_redirects=False)
    assert [d["model_name"] for d in router.model_list] == [
        f"mysubs/codex/{service.accounts.list('openai-codex')[1].id}/m1"
    ]
    state = client.get("/mysubs/api/state").json()
    assert {p["account"] for p in state["providers"]} >= {"default"}
    assert len(state["providers"]) == 6


@pytest.mark.parametrize(
    "slot",
    ["openai-codex@ghost", "openai-codex@..%2Fx", "openai-codex@../x", "openai-codex@a%00", "x@y"],
)
def test_unknown_or_hostile_slots_are_404_on_every_route(env: Any, slot: str) -> None:
    client, _, _ = env
    for route in ("connect", "paste", "refresh", "discover", "apply", "disconnect", "pair"):
        response = client.post(
            f"/mysubs/{route}/{slot}", data={"pasted": "x"}, follow_redirects=False
        )
        assert response.status_code in (404, 405), (route, slot, response.status_code)


def test_removing_an_account_needs_the_explicit_confirmation(env: Any) -> None:
    client, service, _ = env
    _add(client, "anthropic", "Team")
    (account,) = service.accounts.list("anthropic")
    refused = client.post(
        f"/mysubs/accounts/{account.slot}/remove", data={"confirm": "nope"}, follow_redirects=False
    )
    assert refused.status_code == 303 and "error=" in refused.headers["location"]
    assert service.accounts.get("anthropic", account.id) is not None

    ok = client.post(
        f"/mysubs/accounts/{account.slot}/remove",
        data={"confirm": account.slot},
        follow_redirects=False,
    )
    assert ok.status_code == 303
    assert service.accounts.get("anthropic", account.id) is None


def test_the_default_card_cannot_be_removed_through_the_account_route(env: Any) -> None:
    client, service, _ = env
    service.store.set("anthropic", Credential(provider="anthropic", access_token="keep"))
    response = client.post(
        "/mysubs/accounts/anthropic/remove", data={"confirm": "anthropic"}, follow_redirects=False
    )
    assert "error=" in response.headers["location"]
    assert service.store.get("anthropic") is not None


def test_an_empty_label_is_refused_politely_or_defaulted(env: Any) -> None:
    client, service, _ = env
    response = client.post(
        "/mysubs/accounts/anthropic", data={"label": "  "}, follow_redirects=False
    )
    assert response.status_code == 303
    assert [a.label for a in service.accounts.list("anthropic")] == [
        service.accounts.list("anthropic")[0].id
    ]


def test_disconnecting_an_account_keeps_its_card_and_the_defaults(env: Any) -> None:
    client, service, _ = env
    _add(client, "openai-codex", "A")
    (acc,) = service.accounts.list("openai-codex")
    client.post(f"/mysubs/connect/{acc.slot}", follow_redirects=False)
    client.post(f"/mysubs/paste/{acc.slot}", data={"pasted": "T"}, follow_redirects=False)
    service.store.set("openai-codex", Credential(provider="openai-codex", access_token="D"))
    client.post(
        f"/mysubs/disconnect/{acc.slot}", data={"confirm": acc.slot}, follow_redirects=False
    )
    assert service.store.get(acc.slot) is None
    assert service.store.get("openai-codex") is not None
    assert f'id="{acc.slot}"' in client.get("/mysubs/").text
