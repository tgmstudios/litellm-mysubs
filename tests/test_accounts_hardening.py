"""Review follow-ups: registry fail-closed + locking, signature isolation, catalog cleanup,
local-callback ownership, banner encoding, native routes with an explicit api_base."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import litellm
import openai
import pytest

from litellm_mysubs import plugin, specs
from litellm_mysubs.credentials.accounts import AccountRegistry, RegistryCorruptError
from litellm_mysubs.credentials.file_store import FileCredentialStore
from litellm_mysubs.turns import signature_key
from litellm_mysubs.ui.service import MySubsService

from .test_accounts_requests import _cred, clean, store  # noqa: F401
from .test_plugin import FakeTransport, codex_events


class TestRegistryFailsClosed:
    @pytest.mark.parametrize("junk", ["{not json", "[]", '{"accounts": 5}', "\x00\x01"])
    def test_a_corrupt_file_is_never_overwritten(self, tmp_path: Path, junk: str) -> None:
        path = tmp_path / "accounts.json"
        path.write_text(junk)
        reg = AccountRegistry(path)
        assert reg.list("openai-codex") == []  # reads stay up
        with pytest.raises(RegistryCorruptError):
            reg.add("openai-codex", "New")
        with pytest.raises(RegistryCorruptError):
            reg.remove("openai-codex", "x")
        assert path.read_text() == junk  # bytes untouched

    def test_a_missing_file_is_an_empty_registry(self, tmp_path: Path) -> None:
        reg = AccountRegistry(tmp_path / "new" / "accounts.json")
        assert reg.add("anthropic", "A").label == "A"

    def test_concurrent_adds_lose_nothing(self, tmp_path: Path) -> None:
        reg = AccountRegistry(tmp_path / "accounts.json")
        errors: list[BaseException] = []

        def go(i: int) -> None:
            try:
                reg.add("openai-codex", f"acct {i}")
            except BaseException as error:  # pragma: no cover
                errors.append(error)

        threads = [threading.Thread(target=go, args=(i,)) for i in range(12)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        assert not errors
        assert len(reg.list("openai-codex")) == 12
        assert len({a.id for a in reg.list("openai-codex")}) == 12


class TestSignaturesAreIsolatedPerAccount:
    def test_the_same_call_id_in_two_accounts_keeps_two_signatures(self) -> None:
        specs._state.signatures.clear()
        specs._remember_signature(signature_key("default", "call-1"), "SIG-A")
        specs._remember_signature(signature_key("work", "call-1"), "SIG-B")
        assert specs._scoped_signatures("default").get("call-1") == "SIG-A"
        assert specs._scoped_signatures("work").get("call-1") == "SIG-B"
        assert specs._scoped_signatures("other").get("call-1") is None
        specs._state.signatures.clear()


class TestServiceHardening:
    def test_removing_an_account_clears_its_antigravity_catalog(self, tmp_path: Path) -> None:
        svc = MySubsService(
            store=FileCredentialStore(tmp_path / "c.json"), router_source=lambda: None
        )
        svc.accounts.path = tmp_path / "accounts.json"
        a = svc.add_account("google-antigravity", "G")
        specs._state.catalogs[a.id] = object()  # type: ignore[assignment]
        svc.remove_account(a.slot)
        assert a.id not in specs._state.catalogs

    def test_local_callback_code_goes_only_to_the_slot_that_opened_the_port(
        self, tmp_path: Path
    ) -> None:
        import asyncio

        svc = MySubsService(
            store=FileCredentialStore(tmp_path / "c.json"), router_source=lambda: None
        )
        svc.accounts.path = tmp_path / "accounts.json"
        a = svc.add_account("openai-codex", "A")

        class Flow:
            def start(self, provider: str, request: Any) -> Any:
                return type("S", (), {"started": True})()

            async def result(self, provider: str) -> Any:  # pragma: no cover
                raise AssertionError("a non-owner must not consume the code")

        svc.local_flow = Flow()
        svc.begin(a.slot)
        assert svc.start_local_callback(a.slot, object())
        assert svc.local_owner["openai-codex"] == a.slot
        assert asyncio.run(svc.collect_local_callback("openai-codex")) is None


def test_the_error_banner_survives_hostile_labels(tmp_path: Path) -> None:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from litellm_mysubs.ui import mount

    svc = MySubsService(
        store=FileCredentialStore(tmp_path / "c.json"), router_source=lambda: None
    )
    svc.accounts.path = tmp_path / "accounts.json"
    acct = svc.add_account("anthropic", "a#b&c%d")
    app = FastAPI()
    mount(app, svc, guard=None)
    client = TestClient(app)
    r = client.post(
        f"/mysubs/accounts/{acct.slot}/remove", data={"confirm": "no"}, follow_redirects=False
    )
    loc = r.headers["location"]
    query = loc.split("?", 1)[1].split("#", 1)[0]
    assert query.count("&") == 1  # only our own card= separator
    assert "%23" not in loc or "#" not in query


class TestNativeRoutesAreLeftAlone:
    async def test_an_unmarked_name_with_its_own_api_base_never_reaches_our_transport(
        self, store: Any  # noqa: F811 - pytest fixture imported above
    ) -> None:
        transport = FakeTransport(codex_events(text="ok"))
        plugin.configure(store=store, transport=transport)
        router = litellm.Router(
            model_list=[
                {
                    "model_name": "mysubs/codex/native",
                    "litellm_params": {
                        "model": "openai/gpt-x",
                        "api_base": "http://127.0.0.1:9/v1",
                        "api_key": "operator-key",
                    },
                    "model_info": {"id": "native", "mysubs_account_id": "work"},
                }
            ]
        )
        plugin.install()
        with pytest.raises(openai.APIError):  # the connection to the unreachable base fails
            await router.acompletion(
                model="mysubs/codex/native", messages=[{"role": "user", "content": "x"}]
            )
        assert transport.specs == []
        _ = json
