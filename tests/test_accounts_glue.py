"""Glue: patching with only an added account, and attributing usage headers to an account."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from litellm_mysubs.bootstrap import Bootstrap
from litellm_mysubs.callback import MySubs
from litellm_mysubs.credentials.file_store import FileCredentialStore
from litellm_mysubs.credentials.store import Credential
from litellm_mysubs.ui import install as ui_install
from litellm_mysubs.ui.service import MySubsService


def test_the_patch_applies_when_only_an_added_account_is_connected(tmp_path: Path) -> None:
    store = FileCredentialStore(tmp_path / "credentials.json")
    store.set(
        "openai-codex@work", Credential(provider="openai-codex", access_token="tok")
    )
    assert Bootstrap().should_patch(store) is True


def test_nothing_connected_still_means_no_patch(tmp_path: Path) -> None:
    assert Bootstrap().should_patch(FileCredentialStore(tmp_path / "credentials.json")) is False


@pytest.fixture
def service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> MySubsService:
    svc = MySubsService(
        store=FileCredentialStore(tmp_path / "credentials.json"), router_source=lambda: None
    )
    monkeypatch.setattr(ui_install, "_SERVICE", svc)
    return svc


def _observe(model: str) -> None:
    response = SimpleNamespace(
        _hidden_params={"additional_headers": {"x-codex-primary-used-percent": "33"}}
    )
    MySubs(store=object())._observe({"model": model}, response)


def test_usage_headers_of_an_added_account_land_on_its_slot(service: MySubsService) -> None:
    account = service.add_account("openai-codex", "Work")
    _observe(f"mysubs/codex/{account.id}/gpt-5.5")
    assert service.usage[account.slot].windows[0].used_percent == 33
    assert "openai-codex" not in service.usage


def test_usage_headers_of_a_default_model_keep_landing_on_the_default(
    service: MySubsService,
) -> None:
    service.add_account("openai-codex", "Work")
    _observe("mysubs/codex/gpt-5.5")
    assert "openai-codex" in service.usage
