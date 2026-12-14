"""The service with several accounts per provider: each flow runs on one slot."""

from __future__ import annotations

import time
from typing import Any

import httpx
import pytest

from litellm_mysubs.catalog.discovery import DiscoveredModel
from litellm_mysubs.credentials import oauth
from litellm_mysubs.credentials.accounts import AccountRegistry
from litellm_mysubs.credentials.file_store import FileCredentialStore
from litellm_mysubs.credentials.store import Credential
from litellm_mysubs.ui import service as service_module
from litellm_mysubs.ui.service import MySubsService


class FakeRouter:
    def __init__(self) -> None:
        self.model_list: list[dict[str, Any]] = []

    def set_model_list(self, model_list: list[dict[str, Any]]) -> None:
        self.model_list = model_list

    @property
    def names(self) -> list[str]:
        return sorted(d["model_name"] for d in self.model_list)


def _service(tmp_path: Any, router: FakeRouter | None = None) -> tuple[MySubsService, FakeRouter]:
    router = router or FakeRouter()
    svc = MySubsService(
        store=FileCredentialStore(tmp_path / "credentials.json"), router_source=lambda: router
    )
    return svc, router


@pytest.fixture
def fake_oauth(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """The code the user pastes IS the access token of the account it connects: a fake
    OAuth callback, nothing real."""
    seen: list[tuple[str, str]] = []

    async def complete(provider: str, request: Any, pasted: str, *, client: Any) -> Credential:
        seen.append((provider, pasted))
        return Credential(
            provider=provider,  # type: ignore[arg-type]
            access_token=pasted,
            refresh_token="r-" + pasted,
            expires_at=time.time() + 3600,
            project_id="proj-" + pasted if provider == "google-antigravity" else "",
        )

    monkeypatch.setattr(service_module.oauth, "complete", complete)
    return seen


@pytest.fixture
def fake_discovery(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Discovery answers with names derived from the credential it was asked with."""
    asked: list[str] = []

    async def discover(credential: Credential, *, client: Any, probe: Any = False) -> Any:
        asked.append(credential.access_token)
        return [
            DiscoveredModel(
                wire_name="m1", suggested_name="m1", family="openai", verified=True
            ),
            DiscoveredModel(
                wire_name="m2", suggested_name="m2", family="openai", verified=True
            ),
        ]

    monkeypatch.setattr(service_module, "discover", discover)
    return asked


async def _connect(svc: MySubsService, slot: str, token: str) -> None:
    svc.begin(slot)
    await svc.complete(slot, token)


class TestAccountsAndCards:
    def test_two_codex_and_two_google_accounts_get_their_own_cards(self, tmp_path: Any) -> None:
        svc, _ = _service(tmp_path)
        a = svc.add_account("openai-codex", "Personal")
        b = svc.add_account("openai-codex", "Team")
        c = svc.add_account("google-antigravity", "Main")
        d = svc.add_account("google-antigravity", "Spare")
        slots = [card.slot for card in svc.cards()]
        assert slots[:3] == ["anthropic", "openai-codex", f"openai-codex@{a.id}"]
        for account in (a, b, c, d):
            assert account.slot in slots
        assert len({card.slot for card in svc.cards()}) == len(svc.cards()) == 8
        assert all(not card.connected for card in svc.cards())
        labels = {card.account_label for card in svc.cards() if card.account != "default"}
        assert labels == {"Personal", "Team", "Main", "Spare"}

    def test_a_card_for_an_account_that_was_never_added_does_not_exist(self, tmp_path: Any) -> None:
        svc, _ = _service(tmp_path)
        with pytest.raises(LookupError):
            svc.resolve("openai-codex@ghost")
        with pytest.raises(LookupError):
            svc.resolve("openai-codex@../x")
        assert svc.resolve("openai-codex") == "openai-codex"


class TestConnectingEachAccountIndependently:
    async def test_completing_b_does_not_touch_a(
        self, tmp_path: Any, fake_oauth: list[tuple[str, str]]
    ) -> None:
        svc, _ = _service(tmp_path)
        a = svc.add_account("openai-codex", "A")
        b = svc.add_account("openai-codex", "B")
        req_a = svc.begin(a.slot)
        req_b = svc.begin(b.slot)
        assert req_a.state != req_b.state and set(svc.pending) == {a.slot, b.slot}

        await svc.complete(b.slot, "TOKEN-B")

        assert svc.store.get(b.slot).access_token == "TOKEN-B"  # type: ignore[union-attr]
        assert svc.store.get(a.slot) is None
        assert svc.store.get("openai-codex") is None  # the default account untouched
        assert set(svc.pending) == {a.slot}  # A's PKCE state is still waiting
        assert fake_oauth == [("openai-codex", "TOKEN-B")]  # the base provider hit OAuth

        await svc.complete(a.slot, "TOKEN-A")
        assert svc.store.get(a.slot).access_token == "TOKEN-A"  # type: ignore[union-attr]
        assert svc.store.get(b.slot).access_token == "TOKEN-B"  # type: ignore[union-attr]

    async def test_the_default_card_keeps_working_beside_added_accounts(
        self, tmp_path: Any, fake_oauth: list[tuple[str, str]]
    ) -> None:
        svc, _ = _service(tmp_path)
        a = svc.add_account("openai-codex", "A")
        await _connect(svc, "openai-codex", "TOKEN-DEFAULT")
        await _connect(svc, a.slot, "TOKEN-A")
        cards = {c.slot: c for c in svc.cards()}
        assert cards["openai-codex"].connected and cards[a.slot].connected
        assert not cards["anthropic"].connected


class TestModelsPerAccount:
    async def test_discovery_uses_each_accounts_own_credential(
        self, tmp_path: Any, fake_oauth: Any, fake_discovery: list[str]
    ) -> None:
        svc, _ = _service(tmp_path)
        a = svc.add_account("google-antigravity", "A")
        b = svc.add_account("google-antigravity", "B")
        await _connect(svc, a.slot, "TA")
        await _connect(svc, b.slot, "TB")
        await svc.discover(b.slot)
        await svc.discover(a.slot)
        assert fake_discovery == ["TB", "TA"]
        assert set(svc.discovered) == {a.slot, b.slot}

    async def test_apply_publishes_default_and_namespaced_names_together(
        self, tmp_path: Any, fake_oauth: Any, fake_discovery: Any
    ) -> None:
        svc, router = _service(tmp_path)
        a = svc.add_account("openai-codex", "A")
        await _connect(svc, "openai-codex", "TD")
        await _connect(svc, a.slot, "TA")
        await svc.discover("openai-codex")
        await svc.discover(a.slot)
        svc.apply("openai-codex", ["m1"])
        result = svc.apply(a.slot, ["m1", "m2"])
        assert router.names == sorted(
            ["mysubs/codex/m1", f"mysubs/codex/{a.id}/m1", f"mysubs/codex/{a.id}/m2"]
        )
        assert result.added == [f"mysubs/codex/{a.id}/m1", f"mysubs/codex/{a.id}/m2"]
        infos = {d["model_name"]: d["model_info"] for d in router.model_list}
        assert infos["mysubs/codex/m1"].get("mysubs_account_id") is None
        assert infos[f"mysubs/codex/{a.id}/m1"]["mysubs_account_id"] == a.id

    async def test_deselecting_in_one_account_leaves_the_others(
        self, tmp_path: Any, fake_oauth: Any, fake_discovery: Any
    ) -> None:
        svc, router = _service(tmp_path)
        a = svc.add_account("openai-codex", "A")
        for slot, token in (("openai-codex", "TD"), (a.slot, "TA")):
            await _connect(svc, slot, token)
            await svc.discover(slot)
            svc.apply(slot, ["m1", "m2"])
        assert len(router.model_list) == 4
        result = svc.apply(a.slot, ["m1"])
        assert result.removed == [f"mysubs/codex/{a.id}/m2"]
        assert router.names == sorted(
            ["mysubs/codex/m1", "mysubs/codex/m2", f"mysubs/codex/{a.id}/m1"]
        )

    async def test_every_slot_selection_comes_back_after_a_restart(
        self, tmp_path: Any, fake_oauth: Any, fake_discovery: Any
    ) -> None:
        svc, _ = _service(tmp_path)
        a = svc.add_account("google-antigravity", "A")
        b = svc.add_account("google-antigravity", "B")
        for slot, token in (("google-antigravity", "TD"), (a.slot, "TA"), (b.slot, "TB")):
            await _connect(svc, slot, token)
            await svc.discover(slot)
        svc.apply("google-antigravity", ["m1"])
        svc.apply(a.slot, ["m1", "m2"])
        svc.apply(b.slot, ["m2"])

        reborn, router = _service(tmp_path)
        assert reborn.reapply() == 4
        assert len(router.model_list) == 4
        assert reborn.selected == {
            "google-antigravity": ["m1"],
            a.slot: ["m1", "m2"],
            b.slot: ["m2"],
        }
        assert {c.slot: c.applied for c in reborn.cards()}[a.slot] == 2

    async def test_the_applied_count_is_per_account(
        self, tmp_path: Any, fake_oauth: Any, fake_discovery: Any
    ) -> None:
        svc, _ = _service(tmp_path)
        a = svc.add_account("openai-codex", "A")
        await _connect(svc, a.slot, "TA")
        await svc.discover(a.slot)
        svc.apply(a.slot, ["m1"])
        counts = {c.slot: c.applied for c in svc.cards()}
        assert counts[a.slot] == 1 and counts["openai-codex"] == 0


class TestDisconnectAndRemove:
    async def test_disconnecting_one_account_keeps_the_other_and_its_models(
        self, tmp_path: Any, fake_oauth: Any, fake_discovery: Any
    ) -> None:
        svc, router = _service(tmp_path)
        a = svc.add_account("openai-codex", "A")
        for slot, token in (("openai-codex", "TD"), (a.slot, "TA")):
            await _connect(svc, slot, token)
            await svc.discover(slot)
            svc.apply(slot, ["m1"])
        svc.disconnect(a.slot)
        assert svc.store.get(a.slot) is None
        assert svc.store.get("openai-codex") is not None
        assert router.names == ["mysubs/codex/m1"]
        assert svc.accounts.get("openai-codex", a.id) is not None  # still registered

    async def test_removing_an_account_forgets_it_but_never_the_default(
        self, tmp_path: Any, fake_oauth: Any
    ) -> None:
        svc, _ = _service(tmp_path)
        a = svc.add_account("openai-codex", "A")
        await _connect(svc, a.slot, "TA")
        await _connect(svc, "openai-codex", "TD")
        svc.remove_account(a.slot)
        assert svc.store.get(a.slot) is None
        assert all(c.slot != a.slot for c in svc.cards())
        assert svc.store.get("openai-codex") is not None
        with pytest.raises(ValueError):
            svc.remove_account("openai-codex")


class TestUsageIsPerAccount:
    def test_observed_headers_land_on_the_slot_they_came_from(self, tmp_path: Any) -> None:
        svc, _ = _service(tmp_path)
        a = svc.add_account("openai-codex", "A")
        svc.observe(a.slot, {"x-codex-primary-used-percent": "40"})
        assert svc.usage[a.slot].windows[0].used_percent == 40
        assert "openai-codex" not in svc.usage


def test_registry_and_service_share_the_same_default_file(tmp_path: Any) -> None:
    svc, _ = _service(tmp_path)
    account = svc.add_account("anthropic", "Team")
    assert AccountRegistry().get("anthropic", account.id) is not None


_ = (httpx, oauth)
