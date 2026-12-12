# Multiple accounts per provider (+ read-only usage API)

Scope: several subscriptions of the same provider (Claude Code, Codex, Antigravity) in one
proxy, each with its own credential, OAuth state, model selection and request routing.
Out of scope: per-user RBAC/ownership, rotation/load-balancing/fallback between accounts,
new auth mechanisms, importing native ChatGPT credentials, upstream hardening fixes.

## Design

* An account is `(provider, account_id)`. `account_id == "default"` is the legacy slot and
  keeps every existing path, key and public model name unchanged.
* A "slot key" is `provider` for the default account and `provider@account_id` for others.
  Slot keys are passed where a provider key was passed before (credential store, selection
  store, pending OAuth, discovered models, usage cache, refresh locks), so each layer is
  isolated per slot without parallel data structures. The base provider is recovered with
  `split_slot` where the wire/OAuth needs it.
* `account_id` is a lowercase slug (`[a-z0-9-]`, <= 32 chars, never `default`, never
  user-supplied path material). Labels are free text kept separately in a non-secret
  `accounts.json` and always HTML-escaped.
* Credentials: same `credentials.json`, extra top-level keys `provider@id` (default entries
  are not rewritten by reads). Selections: same `models.json`, extra keys in `providers`
  (older versions ignore unknown keys).
* Public model names: default unchanged (`mysubs/codex/<model>`); others
  `mysubs/codex/<account-id>/<model>`. Deployments carry `model_info.mysubs_account_id`
  (non-default only). The request path reads the account **from the matched deployment**,
  never from request data.
* Request path: `dispatch*`/specs/transport take an explicit `account` argument (no
  ContextVar leakage across streaming generators). Session/signature/native-turn caches are
  namespaced by slot.
* UI: one card per default provider plus one card per added account; "Add account" form
  per provider; connect / paste / discover / apply / refresh / disconnect / remove each work
  on one slot. Removal requires explicit confirmation.

## Usage API (separate commit)

`GET /mysubs/api/usage`: schema_version 1, per-account windows from the existing
`UsageSnapshot`; cached with a 60 s TTL, coalesced under one lock, per-account error
isolation, sanitized status. Auth: existing admin (cookie / admin key) **or** the optional
`MYSUBS_USAGE_API_KEY` bearer (constant-time compare), valid for this one GET route only.

## Test plan (RED -> GREEN vertical slices)

1. slot keys + file store round-trip, legacy bytes untouched
2. selection store + deployments (names, metadata)
3. service flows per slot (begin/complete/discover/apply/disconnect/reapply)
4. request path: two concurrent same-provider requests use their own bearer/project
5. refresher: failure of B does not delete A
6. UI routes/HTML, label XSS, id traversal
7. usage API
