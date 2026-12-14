"""Regression for the stale-catalog defects found on 2026-12-13 (tgm fork)."""

from litellm_mysubs.catalog.discovery import CURATED_ANTHROPIC
from litellm_mysubs.wire.codex import CLIENT_VERSION


def _v(text: str) -> tuple[int, ...]:
    return tuple(int(p) for p in text.split("."))


def test_codex_client_version_reaches_the_gate_of_gpt_6_3_astra() -> None:
    # The account catalog hides `gpt-6.3-astra` (minimal_client_version 0.177.0) below this.
    assert _v(CLIENT_VERSION) >= (0, 177, 0)


def test_curated_anthropic_has_the_measured_current_models() -> None:
    for wire in ("claude-opus-4-7", "claude-sonnet-5-5", "claude-haiku-5-5"):
        assert wire in CURATED_ANTHROPIC
    assert len(set(CURATED_ANTHROPIC)) == len(CURATED_ANTHROPIC)
