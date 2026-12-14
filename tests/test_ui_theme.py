"""The dashboard theme: structure and accessibility hooks, not pixels."""

from __future__ import annotations

from litellm_mysubs.ui import app as ui_app


def _page() -> str:
    return ui_app._shell("<p>x</p>")


def test_both_themes_and_manual_switch() -> None:
    page = _page()
    assert "html.dark{" in page
    assert 'id="theme-toggle"' in page
    assert "aria-pressed" in page
    assert "mysubs-theme" in page
    assert "color-scheme:dark" in page


def test_responsive_and_accessible_css() -> None:
    page = _page()
    assert 'name="viewport"' in page
    assert "@media (max-width:640px)" in page
    assert "prefers-reduced-motion" in page
    assert ":focus-visible" in page
    assert "forced-colors" in page


def test_usage_meter_is_a_labelled_progressbar() -> None:
    bar = ui_app._BAR.format(label="5h", pct="95", tone="hot", resets="resets soon")
    assert 'role="progressbar"' in bar
    assert 'aria-valuenow="95"' in bar
    assert 'class="bar hot"' in bar


def test_countdown_and_reset_warning_hooks_survive() -> None:
    page = _page()
    assert "time[data-epoch]" in page
    assert ".when.warn" in page
