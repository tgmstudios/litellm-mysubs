"""Two accounts of one provider on the request path: each request carries its own credential.

Against a real LiteLLM Router, with the plugin installed and a transport double that only
records what would have gone upstream. Every credential here is a fake string.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import litellm
import pytest

from litellm_mysubs import plugin, specs
from litellm_mysubs.credentials import oauth
from litellm_mysubs.credentials.file_store import FileCredentialStore
from litellm_mysubs.credentials.store import Credential

from .test_plugin import FakeTransport, codex_events, gemini_events

FAR = time.time() + 10 * 3600
MSG = [{"role": "user", "content": "hi"}]


def _cred(provider: str, token: str, project: str = "") -> Credential:
    return Credential(
        provider=provider,  # type: ignore[arg-type]
        access_token=token,
        refresh_token="rt-" + token,
        expires_at=FAR,
        project_id=project,
    )


def _deployment(name: str, wire: str, provider: str, account: str | None) -> dict[str, Any]:
    info: dict[str, Any] = {"id": name, "mysubs_provider": provider, "managed_by": "mysubs"}
    if account:
        info["mysubs_account_id"] = account
    return {
        "model_name": name,
        "litellm_params": {"model": wire, "custom_llm_provider": wire.split("/")[0]},
        "model_info": info,
    }


@pytest.fixture(autouse=True)
def clean() -> Iterable[None]:
    plugin.uninstall()
    specs._state.signatures.clear()
    yield
    plugin.uninstall()


@pytest.fixture
def store(tmp_path: Path) -> FileCredentialStore:
    s = FileCredentialStore(tmp_path / "credentials.json")
    s.set("openai-codex", _cred("openai-codex", "tok-A"))
    s.set("openai-codex@work", _cred("openai-codex", "tok-B"))
    s.set("google-antigravity", _cred("google-antigravity", "g-A", "proj-A"))
    s.set("google-antigravity@two", _cred("google-antigravity", "g-B", "proj-B"))
    s.set("anthropic", _cred("anthropic", "c-A"))
    s.set("anthropic@team", _cred("anthropic", "c-B"))
    return s


def _router() -> Any:
    return litellm.Router(
        model_list=[
            _deployment("mysubs/codex/m", "openai/m", "openai-codex", None),
            _deployment("mysubs/codex/work/m", "openai/m", "openai-codex", "work"),
            _deployment(
                "mysubs/antigravity/gemini-2.5-pro",
                "gemini/gemini-2.5-pro",
                "google-antigravity",
                None,
            ),
            _deployment(
                "mysubs/antigravity/two/gemini-2.5-pro",
                "gemini/gemini-2.5-pro",
                "google-antigravity",
                "two",
            ),
            _deployment("mysubs/claudecode/c", "anthropic/c", "anthropic", None),
            _deployment("mysubs/claudecode/team/c", "anthropic/c", "anthropic", "team"),
        ]
    )


def _by_model(transport: FakeTransport) -> dict[str, Any]:
    return {spec.model: spec for spec in transport.specs}


class TestConcurrentSameProviderRequests:
    async def test_two_codex_requests_carry_their_own_bearer(
        self, store: FileCredentialStore
    ) -> None:
        transport = FakeTransport(codex_events(text="ok"), delay=0.05)
        plugin.configure(store=store, transport=transport)
        router = _router()
        plugin.install()

        await asyncio.gather(
            router.acompletion(model="mysubs/codex/m", messages=MSG),
            router.acompletion(model="mysubs/codex/work/m", messages=MSG),
        )

        specs_by_model = _by_model(transport)
        assert specs_by_model["mysubs/codex/m"].headers["Authorization"] == "Bearer tok-A"
        assert specs_by_model["mysubs/codex/work/m"].headers["Authorization"] == "Bearer tok-B"
        assert len(transport.specs) == 2

    async def test_two_antigravity_requests_use_their_own_bearer_and_project(
        self, store: FileCredentialStore
    ) -> None:
        transport = FakeTransport(gemini_events(text="ok"), delay=0.05)
        plugin.configure(store=store, transport=transport)
        router = _router()
        plugin.install()

        await asyncio.gather(
            router.acompletion(model="mysubs/antigravity/gemini-2.5-pro", messages=MSG),
            router.acompletion(model="mysubs/antigravity/two/gemini-2.5-pro", messages=MSG),
        )

        got = _by_model(transport)
        a, b = (
            got["mysubs/antigravity/gemini-2.5-pro"],
            got["mysubs/antigravity/two/gemini-2.5-pro"],
        )
        assert (a.headers["Authorization"], a.body["project"]) == ("Bearer g-A", "proj-A")
        assert (b.headers["Authorization"], b.body["project"]) == ("Bearer g-B", "proj-B")

    async def test_two_claude_deployments_each_get_their_own_token(
        self, store: FileCredentialStore
    ) -> None:
        plugin.configure(store=store, transport=FakeTransport())
        router = _router()
        plugin.install()

        await asyncio.gather(
            router.acompletion(model="mysubs/claudecode/c", messages=MSG, mock_response="ok"),
            router.acompletion(
                model="mysubs/claudecode/team/c", messages=MSG, mock_response="ok"
            ),
        )

        keys = {d["model_name"]: d["litellm_params"].get("api_key") for d in router.model_list}
        assert keys["mysubs/claudecode/c"] == "c-A"
        assert keys["mysubs/claudecode/team/c"] == "c-B"
        assert len(router.model_list) == 6  # no clone per token

    async def test_the_responses_route_also_picks_the_account_from_the_deployment(
        self, store: FileCredentialStore
    ) -> None:
        transport = FakeTransport(codex_events(text="ok"))
        plugin.configure(store=store, transport=transport)
        router = _router()
        plugin.install()
        plugin.bind_responses_route(router)

        await router.aresponses(model="mysubs/codex/work/m", input="hi")

        assert transport.specs[0].headers["Authorization"] == "Bearer tok-B"

    async def test_the_messages_route_also_picks_the_account_from_the_deployment(
        self, store: FileCredentialStore
    ) -> None:
        transport = FakeTransport(codex_events(text="ok"))
        plugin.configure(store=store, transport=transport)
        router = _router()
        plugin.install()
        plugin.bind_messages_route(router)

        await router.aanthropic_messages(
            model="mysubs/codex/work/m", messages=MSG, max_tokens=16
        )

        assert transport.specs[0].headers["Authorization"] == "Bearer tok-B"


class TestTheCallerCannotChooseTheAccount:
    async def test_request_data_never_overrides_the_deployments_account(
        self, store: FileCredentialStore
    ) -> None:
        transport = FakeTransport(codex_events(text="ok"))
        plugin.configure(store=store, transport=transport)
        router = _router()
        plugin.install()

        await router.acompletion(
            model="mysubs/codex/m",
            messages=MSG,
            metadata={"mysubs_account_id": "work"},
            mysubs_account_id="work",
        )

        assert transport.specs[0].headers["Authorization"] == "Bearer tok-A"

    async def test_an_account_missing_from_the_store_fails_closed_without_falling_back(
        self, tmp_path: Path
    ) -> None:
        only_default = FileCredentialStore(tmp_path / "credentials.json")
        only_default.set("openai-codex", _cred("openai-codex", "tok-A"))
        transport = FakeTransport(codex_events(text="ok"))
        plugin.configure(store=only_default, transport=transport)
        router = _router()
        plugin.install()

        with pytest.raises(litellm.exceptions.AuthenticationError):
            await router.acompletion(model="mysubs/codex/work/m", messages=MSG)

        assert transport.specs == []  # the default account's token was never used


class TestRefreshAfterA401IsPerAccount:
    async def test_the_transport_refresh_callback_renews_only_its_slot(
        self, store: FileCredentialStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        plugin.configure(store=store, transport=FakeTransport())
        renewed: list[str] = []

        class _Client:
            async def __aenter__(self) -> _Client:
                return self

            async def __aexit__(self, *_: Any) -> None:
                return None

        async def fake_refresh(
            credential: Credential, *, client: Any, store: Any = None
        ) -> Credential:
            renewed.append(credential.access_token)
            return credential.with_access_token("rotated-" + credential.access_token, FAR)

        monkeypatch.setattr(oauth, "refresh", fake_refresh)
        monkeypatch.setattr(specs.httpx, "AsyncClient", _Client)

        token = await specs._refresh("codex", "work")

        assert token == "rotated-tok-B"
        assert renewed == ["tok-B"]
        assert store.get("openai-codex").access_token == "tok-A"  # type: ignore[union-attr]
        assert store.get("openai-codex@work").access_token == "rotated-tok-B"  # type: ignore[union-attr]


class TestConversationStateIsPerAccount:
    def test_the_same_conversation_gets_a_session_per_account(self) -> None:
        extra: dict[str, Any] = {}
        a = specs._antigravity_session("g", MSG, extra, "default")
        b = specs._antigravity_session("g", MSG, extra, "two")
        assert a is specs._antigravity_session("g", MSG, extra, "default")
        assert a is not b

    async def test_codex_session_identity_differs_per_account_and_is_unchanged_for_default(
        self, store: FileCredentialStore
    ) -> None:
        plugin.configure(store=store, transport=FakeTransport())
        a = await specs._codex_spec("m", MSG, {}, "default")
        b = await specs._codex_spec("m", MSG, {}, "work")
        legacy = await specs._codex_spec("m", MSG, {})
        assert a.body["prompt_cache_key"] == legacy.body["prompt_cache_key"]
        assert a.body["prompt_cache_key"] != b.body["prompt_cache_key"]
        assert a.account == "default" and b.account == "work"
