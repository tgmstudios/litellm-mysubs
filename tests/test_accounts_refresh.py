"""Refreshing several accounts of one provider: separate locks, separate outcomes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from litellm_mysubs.credentials import oauth
from litellm_mysubs.credentials import refresher as module
from litellm_mysubs.credentials.file_store import FileCredentialStore
from litellm_mysubs.credentials.refresher import BackgroundRefresher, fresh, lock_target
from litellm_mysubs.credentials.store import Credential

NOW = 1_700_000_000.0


class _Client:
    async def __aenter__(self) -> _Client:
        return self

    async def __aexit__(self, *_: Any) -> None:
        return None


def _cred(token: str, expires_at: float) -> Credential:
    return Credential(
        provider="openai-codex", access_token=token, refresh_token="rt-" + token,
        expires_at=expires_at,
    )


@pytest.fixture
def store(tmp_path: Path) -> FileCredentialStore:
    s = FileCredentialStore(tmp_path / "credentials.json")
    s.set("openai-codex", _cred("A", NOW + 60))
    s.set("openai-codex@b", _cred("B", NOW + 60))
    return s


def test_each_slot_has_its_own_lock_file(store: FileCredentialStore) -> None:
    targets = {lock_target(store, s) for s in ("openai-codex", "openai-codex@b")}
    assert len(targets) == 2


async def test_the_sweep_renews_every_slot_and_each_keeps_its_own_token(
    store: FileCredentialStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def fake_refresh(credential: Credential, *, client: Any, store: Any = None) -> Credential:
        return credential.with_access_token("new-" + credential.access_token, NOW + 7200)

    monkeypatch.setattr(oauth, "refresh", fake_refresh)
    reports = await BackgroundRefresher(store, client_factory=_Client).sweep(now=NOW)
    by_slot = {r.provider: r for r in reports}
    assert by_slot["openai-codex"].renewed and by_slot["openai-codex@b"].renewed
    assert store.get("openai-codex").access_token == "new-A"  # type: ignore[union-attr]
    assert store.get("openai-codex@b").access_token == "new-B"  # type: ignore[union-attr]


async def test_a_dead_grant_on_b_never_deletes_a(
    store: FileCredentialStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def fake_refresh(credential: Credential, *, client: Any, store: Any = None) -> Credential:
        if credential.access_token == "B":
            raise oauth.OAuthError("openai-codex", "invalid_grant: revoked")
        return credential.with_access_token("new-A", NOW + 7200)

    monkeypatch.setattr(oauth, "refresh", fake_refresh)
    reports = await BackgroundRefresher(store, client_factory=_Client).sweep(now=NOW)
    by_slot = {r.provider: r for r in reports}
    assert by_slot["openai-codex"].renewed
    assert not by_slot["openai-codex@b"].renewed
    assert store.get("openai-codex@b") is None  # the dead one is dropped...
    assert store.get("openai-codex").access_token == "new-A"  # type: ignore[union-attr]


async def test_the_request_path_renews_only_the_slot_it_serves(
    store: FileCredentialStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []

    async def fake_refresh(credential: Credential, *, client: Any, store: Any = None) -> Credential:
        calls.append(credential.access_token)
        return credential.with_access_token("new-" + credential.access_token, NOW + 99999999999)

    monkeypatch.setattr(oauth, "refresh", fake_refresh)
    monkeypatch.setattr(module.time, "time", lambda: NOW)
    got = await fresh(store, "openai-codex@b", client_factory=_Client)  # type: ignore[arg-type]
    assert got is not None and got.access_token == "new-B"
    assert calls == ["B"]
    assert store.get("openai-codex").access_token == "A"  # type: ignore[union-attr]
