"""Accounts: several subscriptions of the same provider in one proxy.

An account is ``(provider, account_id)``. The ``default`` account is the one that has always
existed: its storage key is the bare provider id, so every file, key and public model name
written by earlier versions keeps working untouched. Any other account lives under the
*slot key* ``provider@account_id``.

Slot keys travel where a provider id used to travel — the credential store, the selection
store, pending OAuth, discovered models, the usage cache, the refresh locks — so each of
those layers is isolated per account without a parallel data structure. `split_slot` gives
the base provider back wherever the wire or OAuth needs it.

The account **id** is a machine slug (``[a-z0-9-]``); the **label** is free text for people,
kept apart in a non-secret ``accounts.json`` and always escaped when rendered.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from .store import PROVIDER_IDS, ProviderId

DEFAULT_ACCOUNT: Final = "default"

#: A slot key: the provider id for the default account, ``provider@id`` otherwise.
SlotKey = str

#: Lowercase letters, digits and inner hyphens; 1-32 chars. No dots, slashes or ``@``: the id
#: becomes part of a model name, a file name for the refresh lock and an URL path segment.
_ID_RE: Final = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,30}[a-z0-9])?$")

LABEL_MAX: Final = 60


class InvalidAccountError(ValueError):
    """An account id or slot key that is not acceptable."""


def valid_account_id(account: str) -> bool:
    """Whether ``account`` can name a *non-default* account."""
    return bool(_ID_RE.fullmatch(account)) and account != DEFAULT_ACCOUNT


def slot_key(provider: str, account: str = DEFAULT_ACCOUNT) -> SlotKey:
    if provider not in PROVIDER_IDS:
        raise InvalidAccountError(f"unknown provider: {provider!r}")
    if account == DEFAULT_ACCOUNT:
        return provider
    if not valid_account_id(account):
        raise InvalidAccountError(f"invalid account id: {account!r}")
    return f"{provider}@{account}"


def split_slot(key: str) -> tuple[ProviderId, str]:
    """``(provider, account_id)`` of a slot key. Raises `InvalidAccountError` on anything
    that is not exactly what `slot_key` produces."""
    provider, sep, account = key.partition("@")
    if provider not in PROVIDER_IDS:
        raise InvalidAccountError(f"unknown provider: {provider!r}")
    if not sep:
        return provider, DEFAULT_ACCOUNT  # type: ignore[return-value]
    if not valid_account_id(account):
        raise InvalidAccountError(f"invalid account id: {account!r}")
    return provider, account  # type: ignore[return-value]


def is_slot_key(key: str) -> bool:
    try:
        split_slot(key)
    except InvalidAccountError:
        return False
    return True


def base_provider(key: str) -> ProviderId:
    """The provider behind a slot key (or a bare provider)."""
    return split_slot(key)[0]


def new_account_id(label: str, *, taken: set[str] | frozenset[str]) -> str:
    """A fresh id derived from ``label``: a slug, unique among ``taken``."""
    ascii_label = unicodedata.normalize("NFKD", label).encode("ascii", "ignore").decode()
    slug = re.sub(r"[^a-z0-9]+", "-", ascii_label.lower()).strip("-")[:24].strip("-")
    if not slug or slug == DEFAULT_ACCOUNT:
        slug = "account"
    candidate, n = slug, 1
    while candidate in taken or not valid_account_id(candidate):
        n += 1
        candidate = f"{slug}-{n}"
    return candidate


def clean_label(label: str, fallback: str) -> str:
    """A label with control characters removed and a bounded length. Not HTML-escaped:
    escaping is the renderer's job, at the point of output."""
    text = "".join(ch for ch in label if ch.isprintable()).strip()[:LABEL_MAX].strip()
    return text or fallback


@dataclass(frozen=True, slots=True)
class Account:
    provider: ProviderId
    id: str
    label: str

    @property
    def slot(self) -> SlotKey:
        return slot_key(self.provider, self.id)


DEFAULT_PATH: Final = Path.home() / ".litellm" / "mysubs" / "accounts.json"
_VERSION: Final = 1


class AccountRegistry:
    """The non-secret list of added accounts, in ``accounts.json`` next to the credentials.

    It exists so a card can be shown (and an account named) before it has any credential.
    The default account is implicit and never listed here. Credentials never go in this file.
    """

    def __init__(self, path: Path | str | None = None) -> None:
        self.path = Path(path) if path is not None else DEFAULT_PATH

    def _load(self) -> dict[str, dict[str, str]]:
        try:
            raw = json.loads(self.path.read_text("utf-8") or "{}")
        except (OSError, ValueError):
            return {}
        accounts = raw.get("accounts") if isinstance(raw, dict) else None
        if not isinstance(accounts, dict):
            return {}
        out: dict[str, dict[str, str]] = {}
        for provider, entries in accounts.items():
            if provider not in PROVIDER_IDS or not isinstance(entries, dict):
                continue
            out[provider] = {
                ident: str(entry.get("label", ""))
                for ident, entry in entries.items()
                if valid_account_id(ident) and isinstance(entry, dict)
            }
        return out

    def _write(self, data: dict[str, dict[str, str]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        payload = {
            "version": _VERSION,
            "accounts": {
                p: {i: {"label": label} for i, label in sorted(entries.items())}
                for p, entries in sorted(data.items())
                if entries
            },
        }
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".accounts-")
        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2, sort_keys=True)
            os.replace(tmp, self.path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    def list(self, provider: str) -> list[Account]:
        entries = self._load().get(provider, {})
        return [
            Account(provider=provider, id=i, label=label or i)  # type: ignore[arg-type]
            for i, label in sorted(entries.items())
        ]

    def get(self, provider: str, account: str) -> Account | None:
        return next((a for a in self.list(provider) if a.id == account), None)

    def add(self, provider: str, label: str) -> Account:
        if provider not in PROVIDER_IDS:
            raise InvalidAccountError(f"unknown provider: {provider!r}")
        data = self._load()
        entries = data.setdefault(provider, {})
        ident = new_account_id(label, taken=set(entries))
        entries[ident] = clean_label(label, ident)
        self._write(data)
        return Account(provider=provider, id=ident, label=entries[ident])  # type: ignore[arg-type]

    def remove(self, provider: str, account: str) -> bool:
        data = self._load()
        if data.get(provider, {}).pop(account, None) is None:
            return False
        self._write(data)
        return True
