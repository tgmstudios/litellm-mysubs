"""Dashboard rendering: window resets, OpenCode Go."""

from __future__ import annotations

import time
from types import SimpleNamespace

from litellm_mysubs.catalog.usage import UsageSnapshot, Window
from litellm_mysubs.ui import app


def _card(**extra):
    usage = UsageSnapshot(
        windows=(Window("5h", 42.0, time.time() + 7200), Window("weekly", 10.0)),
        plan="go",
        taken_at=time.time(),
    )
    return SimpleNamespace(usage=usage, **extra)


def test_each_window_reset_rendered_when_present():
    html = app._usage(_card())
    assert html.count('data-kind="reset"') == 1  # weekly has no reset
    assert "resets in 1 h" in html or "resets in 2 h" in html


def test_past_and_unknown_resets():
    now = time.time()
    usage = UsageSnapshot(
        windows=(
            Window("5h", 1.0, now - 600),
            Window("weekly", 2.0),
            Window("monthly", 3.0, now + 9e4),
        ),
        taken_at=now,
    )
    html = app._usage(SimpleNamespace(usage=usage))
    assert html.count('data-kind="reset"') == 2
    assert "reset time unknown" in html and "resets in 1 days" in html
    assert "plan renews" not in html and "plan expires" not in html


def test_opencode_go_connect_is_key_form():
    assert "API key" in app._CONNECT_KEY
    assert 'name="key"' in app._CONNECT_KEY
    assert app.PROVIDER_LOGO.get("opencode-go", "") == ""


def test_shell_has_local_time_script():
    page = app._shell("")
    assert "time[data-epoch]" in page


def test_go_key_form_submission_all_accounts(tmp_path):
    import re

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from litellm_mysubs.credentials.file_store import FileCredentialStore
    from litellm_mysubs.ui import mount
    from litellm_mysubs.ui.service import MySubsService

    service = MySubsService(
        store=FileCredentialStore(tmp_path / "c.json"), router_source=lambda: None
    )
    api = FastAPI()
    mount(api, service, guard=None)
    client = TestClient(api)
    # the page renders (no OAuth callback KeyError for opencode-go)
    assert client.get("/mysubs/").status_code == 200
    r = client.post("/mysubs/accounts/opencode-go", data={"label": "Work"}, follow_redirects=False)
    assert r.status_code == 303
    (acct,) = service.accounts.list("opencode-go")
    for slot, key in (("opencode-go", "sk-default"), (f"opencode-go@{acct.id}", "sk-work")):
        page = client.get("/mysubs/").text
        m = re.search(rf'action="([^"]*/key/{re.escape(slot)})"', page)
        assert m, slot
        r = client.post(m.group(1), data={"key": f"  {key}  "}, follow_redirects=False)
        assert r.status_code == 303 and key not in r.headers["location"]
        assert service.store.get(slot).access_token == key
    page = client.get("/mysubs/").text
    assert "sk-default" not in page and "sk-work" not in page
    # secret never echoed on failure; non-Go providers refused; unknown slot 404
    r = client.post("/mysubs/key/opencode-go", data={"key": "bad key"}, follow_redirects=False)
    assert "bad" not in r.headers["location"]
    r = client.post("/mysubs/key/anthropic", data={"key": "x"}, follow_redirects=False)
    assert service.store.get("anthropic") is None
    assert client.post("/mysubs/key/opencode-go@nope", data={"key": "x"}).status_code == 404
