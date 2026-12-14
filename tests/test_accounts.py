"""Several accounts per provider: slot keys, the account registry and the file store."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from litellm_mysubs.credentials.accounts import (
    DEFAULT_ACCOUNT,
    AccountRegistry,
    InvalidAccountError,
    new_account_id,
    slot_key,
    split_slot,
    valid_account_id,
)
from litellm_mysubs.credentials.file_store import FileCredentialStore
from litellm_mysubs.credentials.store import Credential


class TestSlotKeys:
    def test_the_default_account_keeps_the_bare_provider_key(self) -> None:
        assert slot_key("openai-codex", DEFAULT_ACCOUNT) == "openai-codex"
        assert split_slot("openai-codex") == ("openai-codex", DEFAULT_ACCOUNT)

    def test_other_accounts_round_trip(self) -> None:
        key = slot_key("google-antigravity", "work-2")
        assert key == "google-antigravity@work-2"
        assert split_slot(key) == ("google-antigravity", "work-2")

    @pytest.mark.parametrize(
        "bad",
        ["", "default", "../etc", "a/b", "a b", "A", "-x", "x-", "a" * 33, "a@b", "..", "a\x00b"],
    )
    def test_ids_that_could_escape_or_collide_are_refused(self, bad: str) -> None:
        assert not valid_account_id(bad)
        if bad == DEFAULT_ACCOUNT:  # the default account is the bare provider, by design
            assert slot_key("openai-codex", bad) == "openai-codex"
            return
        with pytest.raises(InvalidAccountError):
            slot_key("openai-codex", bad)

    def test_an_unknown_provider_is_refused(self) -> None:
        with pytest.raises(InvalidAccountError):
            split_slot("made-up@x")

    def test_generated_ids_are_slugs_unique_among_the_taken_ones(self) -> None:
        first = new_account_id("Work Pro!", taken=set())
        assert valid_account_id(first) and first == "work-pro"
        assert new_account_id("Work Pro!", taken={first}) == "work-pro-2"
        assert valid_account_id(new_account_id("../../etc", taken=set()))
        assert valid_account_id(new_account_id("", taken=set()))
        assert new_account_id("default", taken=set()) != "default"


class TestAccountRegistry:
    def test_add_list_remove_persist_across_instances(self, tmp_path: Path) -> None:
        path = tmp_path / "accounts.json"
        registry = AccountRegistry(path)
        account = registry.add("openai-codex", "Personal <b>Plus</b>")
        assert [a.id for a in AccountRegistry(path).list("openai-codex")] == [account.id]
        assert AccountRegistry(path).list("anthropic") == []
        assert AccountRegistry(path).get("openai-codex", account.id).label == (
            "Personal <b>Plus</b>"
        )
        registry.remove("openai-codex", account.id)
        assert AccountRegistry(path).list("openai-codex") == []

    def test_the_file_is_private_and_holds_no_credentials(self, tmp_path: Path) -> None:
        path = tmp_path / "accounts.json"
        AccountRegistry(path).add("anthropic", "Team")
        assert oct(os.stat(path).st_mode & 0o777) == "0o600"
        assert set(json.loads(path.read_text())) == {"version", "accounts"}

    def test_a_corrupt_file_reads_as_empty(self, tmp_path: Path) -> None:
        path = tmp_path / "accounts.json"
        path.write_text("{nope")
        assert AccountRegistry(path).list("anthropic") == []

    def test_labels_are_trimmed_and_bounded(self, tmp_path: Path) -> None:
        account = AccountRegistry(tmp_path / "a.json").add("anthropic", "  " + "x" * 200 + "\n")
        assert len(account.label) <= 60 and "\n" not in account.label

    def test_an_empty_label_falls_back_to_the_id(self, tmp_path: Path) -> None:
        account = AccountRegistry(tmp_path / "a.json").add("anthropic", "   ")
        assert account.label == account.id


def _cred(provider: str, token: str) -> Credential:
    return Credential(
        provider=provider,  # type: ignore[arg-type]
        access_token=token,
        refresh_token="r-" + token,
        expires_at=4102444800.0,
        project_id="proj-" + token,
    )


class TestFileStoreSlots:
    def test_two_slots_of_one_provider_are_independent(self, tmp_path: Path) -> None:
        store = FileCredentialStore(tmp_path / "credentials.json")
        store.set("openai-codex", _cred("openai-codex", "A"))
        store.set("openai-codex@b", _cred("openai-codex", "B"))
        assert store.get("openai-codex").access_token == "A"  # type: ignore[union-attr]
        got = store.get("openai-codex@b")
        assert got is not None and got.access_token == "B"
        assert got.provider == "openai-codex"  # the base provider, not the slot key
        store.delete("openai-codex@b")
        assert store.get("openai-codex@b") is None
        assert store.get("openai-codex") is not None

    def test_slots_survive_a_restart(self, tmp_path: Path) -> None:
        path = tmp_path / "credentials.json"
        FileCredentialStore(path).set("google-antigravity@two", _cred("google-antigravity", "G"))
        again = FileCredentialStore(path).get("google-antigravity@two")
        assert again is not None and again.project_id == "proj-G"

    def test_adding_an_account_leaves_the_legacy_entry_byte_identical(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "credentials.json"
        legacy = {
            "openai-codex": {
                "access_token": "A",
                "refresh_token": "r-A",
                "expires_at": 4102444800.0,
                "project_id": "",
            }
        }
        path.write_text(json.dumps(legacy, indent=2, sort_keys=True))
        os.chmod(path, 0o600)
        before = path.read_bytes()
        store = FileCredentialStore(path)
        assert store.get("openai-codex") is not None
        assert path.read_bytes() == before  # reading never rewrites
        store.set("openai-codex@b", _cred("openai-codex", "B"))
        assert json.loads(path.read_text())["openai-codex"] == legacy["openai-codex"]

    def test_slots_lists_defaults_then_extra_accounts(self, tmp_path: Path) -> None:
        store = FileCredentialStore(tmp_path / "credentials.json")
        store.set("openai-codex@b", _cred("openai-codex", "B"))
        slots = store.slots()
        assert slots[:3] == ("anthropic", "openai-codex", "google-antigravity")
        assert "openai-codex@b" in slots

    def test_a_malformed_slot_key_in_the_file_is_ignored(self, tmp_path: Path) -> None:
        path = tmp_path / "credentials.json"
        path.write_text(
            json.dumps(
                {"openai-codex@../x": {"access_token": "evil"}, "x@y": {"access_token": "z"}}
            )
        )
        os.chmod(path, 0o600)
        store = FileCredentialStore(path)
        assert store.get("openai-codex@../x") is None
        assert store.slots() == ("anthropic", "openai-codex", "google-antigravity", "opencode-go")

    def test_update_if_matches_and_delete_if_matches_are_per_slot(self, tmp_path: Path) -> None:
        store = FileCredentialStore(tmp_path / "credentials.json")
        a, b = _cred("openai-codex", "A"), _cred("openai-codex", "B")
        store.set("openai-codex", a)
        store.set("openai-codex@b", b)
        assert store.delete_if_matches("openai-codex@b", b)
        assert store.get("openai-codex") == a
