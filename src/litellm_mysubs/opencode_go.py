"""OpenCode Go: an API-key subscription served over OpenAI-compatible HTTP.

Unlike the other three providers there is no OAuth, no refresh and no custom wire: the
credential is the Go API key (`Credential.access_token`, no expiry), and LiteLLM's own
OpenAI client does the talking. What this module owns is what Go adds to that:

* the endpoints (`BASE_URL`, `MODELS_URL`, `USAGE_URL`);
* the identity Go asks a client to send — its own `User-Agent` and a stable
  `x-opencode-session` per conversation, "so we can optimize routing and prompt caching"
  (https://opencode.ai/docs/go/);
* the kwargs the plugin hands LiteLLM for a Go deployment (`delegate_kwargs`).

The usage endpoint parser is in `catalog/opencode_go_usage.py`.
"""

from __future__ import annotations

from typing import Any, Final

from . import __version__
from .wire import codex

PROVIDER: Final = "opencode-go"
BASE_URL: Final = "https://opencode.ai/inference/go/v1"
MODELS_URL: Final = f"{BASE_URL}/models"
USAGE_URL: Final = f"{BASE_URL}/usage"
SESSION_HEADER: Final = "x-opencode-session"
#: Go asks for the client's own user agent, not a generic SDK/HTTP-library one.
USER_AGENT: Final = f"litellm-mysubs/{__version__}"


def session_id(model: str, messages: list[Any], extra: dict[str, Any]) -> str:
    """Stable per-conversation id: the client's own key, else derived from the turn.

    Same derivation as Codex (`codex.session_key`), bounded to the 64 characters
    backends accept, so one conversation keeps one id across its requests.
    """
    key = codex.session_key(model, messages, extra.get("tools"), extra)
    return codex.normalize_session_id(key) or key


def headers(session: str) -> dict[str, str]:
    return {"User-Agent": USER_AGENT, SESSION_HEADER: session}


def delegate_kwargs(kwargs: dict[str, Any], token: str) -> dict[str, Any]:
    """Kwargs for LiteLLM's native OpenAI client on a Go deployment.

    `api_key` goes in the kwargs and `plugin._credential_onto_deployments` moves it onto
    the deployment; `api_base` is already there (`catalog/deployments.py`). Caller headers
    are kept and win over ours, except the session header when the client sent none.
    """
    out = dict(kwargs)
    out["api_key"] = token
    session = session_id(str(kwargs.get("model") or ""), kwargs.get("messages") or [], kwargs)
    mine = headers(session)
    given = {str(k): v for k, v in (kwargs.get("extra_headers") or {}).items()}
    lowered = {k.lower() for k in given}
    out["extra_headers"] = {**{k: v for k, v in mine.items() if k.lower() not in lowered}, **given}
    return out
