"""Model names, deployment metadata and persisted selections for several accounts."""

from __future__ import annotations

import json
from pathlib import Path

from litellm_mysubs.catalog.deployments import (
    PUBLIC_PREFIX,
    account_prefix,
    to_deployment,
)
from litellm_mysubs.catalog.discovery import DiscoveredModel
from litellm_mysubs.catalog.selection import SelectionStore


def _model(name: str = "gpt-5.5") -> DiscoveredModel:
    return DiscoveredModel(
        wire_name=name, suggested_name=name, family="openai", verified=True
    )


class TestDeploymentNames:
    def test_the_default_account_keeps_every_public_name_and_gets_no_extra_metadata(self) -> None:
        d = to_deployment(_model(), "openai-codex")
        assert d["model_name"] == "mysubs/codex/gpt-5.5"
        assert "mysubs_account_id" not in d["model_info"]
        assert d == to_deployment(_model(), "openai-codex", "default")

    def test_another_account_is_namespaced_in_the_public_name_only(self) -> None:
        d = to_deployment(_model(), "openai-codex", "work")
        assert d["model_name"] == "mysubs/codex/work/gpt-5.5"
        assert d["litellm_params"]["model"] == "openai/gpt-5.5"  # wire name untouched
        assert d["model_info"]["mysubs_account_id"] == "work"
        assert d["model_info"]["mysubs_provider"] == "openai-codex"

    def test_all_three_providers_namespace_the_same_way(self) -> None:
        for provider, prefix in PUBLIC_PREFIX.items():
            assert account_prefix(provider, "b") == f"{prefix}b/"
            assert account_prefix(provider, "default") == prefix

    def test_naming_is_idempotent_for_an_already_prefixed_name(self) -> None:
        once = to_deployment(_model("mysubs/codex/work/gpt-5.5"), "openai-codex", "work")
        assert once["model_name"] == "mysubs/codex/work/gpt-5.5"


class TestSelectionsPerAccount:
    def _deps(self, account: str) -> list[dict]:
        return [to_deployment(_model(), "openai-codex", account)]

    def test_two_accounts_of_a_provider_persist_side_by_side(self, tmp_path: Path) -> None:
        store = SelectionStore(tmp_path / "models.json")
        store.save("openai-codex", self._deps("default"))
        store.save("openai-codex@b", self._deps("b"))
        again = SelectionStore(tmp_path / "models.json").all()
        assert [(s.provider, s.account) for s in again] == [
            ("openai-codex", "default"),
            ("openai-codex", "b"),
        ]
        assert again[1].deployments[0]["model_name"] == "mysubs/codex/b/gpt-5.5"

    def test_dropping_one_account_keeps_the_other(self, tmp_path: Path) -> None:
        store = SelectionStore(tmp_path / "models.json")
        store.save("openai-codex", self._deps("default"))
        store.save("openai-codex@b", self._deps("b"))
        store.drop("openai-codex@b")
        assert [s.account for s in store.all()] == ["default"]

    def test_saving_one_account_does_not_touch_the_default_entry(self, tmp_path: Path) -> None:
        path = tmp_path / "models.json"
        store = SelectionStore(path)
        store.save("openai-codex", self._deps("default"))
        legacy = json.loads(path.read_text())["providers"]["openai-codex"]
        store.save("google-antigravity@x", [to_deployment(_model("g"), "google-antigravity", "x")])
        assert json.loads(path.read_text())["providers"]["openai-codex"] == legacy

    def test_a_forged_slot_key_in_the_file_is_ignored(self, tmp_path: Path) -> None:
        path = tmp_path / "models.json"
        path.write_text(
            json.dumps(
                {
                    "version": 1,
                    "providers": {"openai-codex@../x": [{"model_name": "m", "litellm_params": {}}]},
                }
            )
        )
        assert SelectionStore(path).all() == []
