from litellm_mysubs.catalog.usage import (
    _epoch_value,
    from_anthropic_headers,
    from_codex_headers,
    from_codex_usage,
)


def test_epoch_value_strict():
    assert _epoch_value("2026-09-23T02:30:06Z") == 1790130606.0
    assert _epoch_value(1790130606000) == 1790130606.0
    for bad in (None, True, 0, -5, "", "x", float("nan"), "2026-09-23T02:30:06"):
        assert _epoch_value(bad) is None


def test_codex_reset_after_fallback():
    snap = from_codex_usage(
        {
            "plan_type": "plus",
            "rate_limit": {"primary_window": {"used_percent": 3, "reset_after_seconds": 600}},
        },
        now=1000.0,
    )
    assert snap.windows[0].resets_at == 1600.0


def test_no_reset_invented():
    snap = from_codex_usage({"rate_limit": {"primary_window": {"used_percent": 1}}}, now=1.0)
    assert snap.windows[0].resets_at == 0.0


def test_headers_reset():
    h = {"x-codex-primary-used-percent": "1", "x-codex-primary-reset-after-seconds": "60"}
    assert from_codex_headers(h, now=100.0).windows[0].resets_at == 160.0
    a = {"anthropic-ratelimit-unified-5h-utilization": "0.1",
         "anthropic-ratelimit-unified-5h-reset": "2026-09-23T02:30:06Z"}
    assert from_anthropic_headers(a, now=1.0).windows[0].resets_at == 1790130606.0
