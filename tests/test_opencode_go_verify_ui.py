"""Verify/Recheck route and button through the real form + TestClient; transport mocked."""

from __future__ import annotations

from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from litellm_mysubs.catalog.discovery import DiscoveredModel
from litellm_mysubs.credentials.file_store import FileCredentialStore
from litellm_mysubs.credentials.store import Credential
from litellm_mysubs.ui.app import build_app
from litellm_mysubs.ui.service import MySubsService


def _client(tmp_path: Any, status: int, calls: list[Any]) -> tuple[TestClient, MySubsService]:
    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(status, json={})

    svc = MySubsService(
        store=FileCredentialStore(tmp_path / "credentials.json"),
        router_source=lambda: None,
        client_factory=lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        verification_path=tmp_path / "verification.json",
    )
    svc.store.set("opencode-go", Credential(provider="opencode-go", access_token="k"))
    svc.discovered["opencode-go"] = [DiscoveredModel("glm-5", "glm-5", False, "listed; not probed")]
    return TestClient(build_app(svc, guard=None), follow_redirects=False), svc


def test_button_rendered_unnested_and_no_auto_probe(tmp_path: Any) -> None:
    calls: list[Any] = []
    c, _ = _client(tmp_path, 200, calls)
    page = c.get("/").text
    assert "Verify</button>" in page and "/verify/opencode-go" in page
    assert "billable" in page
    apply_form = page.split("/apply/opencode-go")[1].split("</form>")[0]
    assert "<form" not in apply_form
    assert [r for r in calls if r.method == "POST"] == []


def test_submit_without_confirmation_makes_no_request(tmp_path: Any) -> None:
    calls: list[Any] = []
    c, _ = _client(tmp_path, 200, calls)
    r = c.post("/verify/opencode-go", data={"wire": "glm-5"})
    assert r.status_code == 303 and "billable" in r.headers["location"].replace("%20", " ")
    assert [r for r in calls if r.method == "POST"] == []


@pytest.mark.parametrize(
    ("status", "text"),
    [(200, "verified"), (404, "not served"), (401, "unverified: could not verify")],
)
def test_confirmed_verify_shows_verdict(tmp_path: Any, status: int, text: str) -> None:
    calls: list[Any] = []
    c, _ = _client(tmp_path, status, calls)
    r = c.post("/verify/opencode-go", data={"wire": "glm-5", "confirm": "billable"})
    assert r.status_code == 303
    assert len([r for r in calls if r.method == "POST"]) == 1
    page = c.get("/").text
    assert text in page
    assert "Recheck</button>" in page


def test_duplicate_inflight_refused(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[Any] = []
    c, svc = _client(tmp_path, 200, calls)

    async def slow(slot: str, wire: str) -> Any:
        r2 = c.post("/verify/opencode-go", data={"wire": wire, "confirm": "billable"})
        assert "in%20progress" in r2.headers["location"]
        return svc.discovered[slot][0]

    monkeypatch.setattr(MySubsService, "verify_model", lambda self, s, w: slow(s, w))
    r = c.post("/verify/opencode-go", data={"wire": "glm-5", "confirm": "billable"})
    assert r.status_code == 303


def test_non_go_slot_rejected(tmp_path: Any) -> None:
    calls: list[Any] = []
    c, _ = _client(tmp_path, 200, calls)
    r = c.post("/verify/anthropic", data={"wire": "x", "confirm": "billable"})
    assert r.status_code in (303, 404) and calls == []
