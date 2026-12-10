# Clean up wiring: backend data surface

Status: wired in v0.0.2. Every command below calls the real
`falcon serve` at `127.0.0.1:8080` or reads the local
falcon-history stores. The stubs from Clean up are gone; the
command names and struct shapes did not change, so the pages
code against the same interface.

## Real `falcon serve` facts (verified from the falcon repo)

- Default bind: `127.0.0.1:8080`, localhost only. Config in
  `~/.config/falcon/config.toml` (`[api] host`, `port`,
  `admin_token`); CLI override `falcon serve --host --port`.
- Default model dir: `~/.local/share/falcon/models`.
- Auth: read and generation endpoints need no token. Admin
  endpoints (`POST /models/load`, `POST /models/unload`,
  `/v1/keys`) need `Authorization: Bearer <admin token>`. When
  unset, the server generates a random token at startup, prints
  it once to stderr, and keeps it in memory only. The GUI gets
  the token from the server it spawns (`src-tauri/src/backend.rs`
  reads the stderr line) or from config when it connects to a
  server the user started. The token is never written to disk
  and never sent to the frontend.
- Route table (`crates/falcon-api/src/routes.rs`):
  `GET /health`, `GET /v1/models`, `POST /v1/completions`,
  `POST /v1/chat/completions` (SSE when `stream: true`),
  `POST /v1/embeddings`, `POST /models/load`,
  `POST /models/unload`, `GET /v1/keys`, `POST /v1/keys`,
  `POST /v1/keys/{id}/revoke`, `GET /hardware`, `GET /runtime`,
  `GET /metrics`.
- Response shapes that matter here: `/v1/models` returns
  `{object: "list", data: [{id, object: "model", owned_by:
  "falcon", state: "loaded"|"registered"}]}`. The live server
  says `"registered"` for on-disk models, not `"disk"`; the GUI
  maps `"loaded"` to `"loaded"` and anything else to `"disk"`.
  `/runtime` returns the loaded model (`name`, `backend`,
  `context_tokens`), the model dir, memory budget, scheduler
  counts, and `uptime_secs`; `/metrics` returns
  request/generation/token counters plus `rss_bytes` and
  `open_fds`, but no token rate; `/v1/keys` returns metadata
  only (`id`, `name`, `prefix`, `created_unix`, `expires_unix`,
  `status`), never secrets.
- No HTTP endpoint exists for conversations, projects, runs, or
  missions. Conversations, projects, and runs live in local
  falcon-history JSON files under the data dir; missions live in
  `[missions.*]` in the falcon config. The GUI reads those local
  stores, it does not add server routes for them.
- No MCP code exists in the falcon repo at all. The MCP list
  stays honestly empty; the GUI does not invent an endpoint.

## Tauri command surface (`src-tauri/src/api.rs` + `commands.rs`)

| Command | v0.0.2 behaviour |
| --- | --- |
| `falcon_get_status` | `GET /health`, `connected` true when the server answers |
| `falcon_list_models` | `GET /v1/models` plus registry.toml for path, format, size, quant. Server down: `connected: false` but still lists registry models with state `"disk"` |
| `falcon_get_runtime` | `GET /runtime` |
| `falcon_get_hardware` | `GET /hardware` |
| `falcon_get_metrics` | `GET /metrics` (`tok_per_sec` is None, the server reports no rate) |
| `falcon_list_conversations` | local falcon-history store, per-account dir when signed in (`tokens` is 0, the store records no token counts) |
| `falcon_list_projects` | local falcon-history store, per-account dir |
| `falcon_list_missions` | `[missions.*]` in config, empty when the section is absent |
| `falcon_list_mcp_servers` | honestly empty, no MCP backend exists |
| `falcon_list_api_keys` | `GET /v1/keys` with admin bearer |
| `falcon_list_runs` | local `runs.jsonl`, newest first, `source` from the `kind` field |
| `falcon_get_storage` | model dir plus disk stat |
| `falcon_send_chat` | `POST /v1/chat/completions`, non-streaming; takes `conversation_id`, persists the exchange to the per-account conversation store |
| `falcon_send_chat_stream` | `POST /v1/chat/completions` with `stream: true`, SSE deltas over a Tauri Channel, `"[DONE]"` at the end, persists on completion |
| `falcon_load_model` | `backend::load_model`, default context 4096 |
| `falcon_unload_model` | `backend::unload_model` |
| `falcon_create_api_key` | `POST /v1/keys`, returns metadata plus the secret once |
| `falcon_revoke_api_key` | `POST /v1/keys/{id}/revoke` |

`capabilities/default.json` needed no change: it grants
`core:default` only, a broad default that does not list
commands by name.

## Backend lifecycle (`src-tauri/src/backend.rs`)

- `falcon_backend_ensure`: `GET /health` first. If a server
  answers, the GUI connects to it and never owns it. Otherwise
  it spawns `falcon serve` as a child, reads the admin token
  from stderr, and polls `/health` up to 30 s.
- `falcon_backend_load_last_or_default`: loads the account's
  last-used model, else its default model, else nothing.
  Fixed context 4096; no per-model context is stored yet.
- `falcon_backend_shutdown` and the app exit hook in `lib.rs`:
  unload the model, then stop the server, but only when this
  app spawned it. A server the user started is left alone.
- Last/default model choice is stored per account in
  `<account dir>/prefs.json`.

## Accounts (`src-tauri/src/accounts.rs`)

- Store: `~/.config/rs.falcon.desktop/accounts/accounts.json`
  (dir 0700, file 0600). Passwords only as Argon2id PHC
  strings, never plaintext.
- Per-account data lives in
  `~/.local/share/falcon/accounts/<username>/`. API keys and
  the admin token stay system-wide, not per account.

## Terminal (`src-tauri/src/terminal.rs`)

- `falcon_terminal_run` spawns `/bin/bash -c <command>` as the
  user's own user, cwd `$HOME`, stdout/stderr piped, output
  polled by the frontend. `falcon_terminal_kill` stops the
  direct child; grandchildren are best-effort only (no
  process-group kill in std). History lives in the account's
  data dir. The frontend asks before running by default;
  auto-run is session-only and never applies to destructive
  commands.

## Frontend seam (`frontend/dist/falcon-data.js`)

`window.FalconData`, loaded by one script tag right after
`tauri-bridge.js` in `index.html`. It invokes the commands via
`window.__TAURI__.core.invoke` when present and falls back to
identical stub shapes in a plain browser. All methods return
Promises. Page workers code against exactly this interface:

- `FalconData.connection.getStatus()`
- `FalconData.models.list()`, `.load(model, contextTokens)`, `.unload(model)`
- `FalconData.runtime.getStatus()`
- `FalconData.hardware.getInfo()`
- `FalconData.metrics.getSnapshot()`
- `FalconData.conversations.list()`
- `FalconData.projects.list()`
- `FalconData.missions.list()`
- `FalconData.mcp.listServers()`
- `FalconData.apiKeys.list()`, `.create(name, expiresDays)`, `.revoke(id)`
- `FalconData.activity.listRuns()`
- `FalconData.storage.getModelsDir()`
- `FalconData.chat.send({model, messages, conversationId})`
- `FalconData.chat.sendStream({model, messages, conversationId, onDelta})`

## Data-shape fixes applied in v0.0.2

- Snake case passthrough: the frontend reads both spellings
  via `pick()` helpers; the server and Rust both use snake case.
- `ApiKey`: server `created_unix`/`expires_unix` map to
  `created_at`/`expires_at` in the struct.
- Activity table: the `Task / Source` column is now `Source`,
  filled from `runs.jsonl` `kind` (`run`, `chat`, `api`).
  The Model column already existed.
- Models page: Type and Quant filter buttons cycle through the
  values actually present, then back to All.
- Updates Available tab stays 0 with an honest tooltip:
  update checks need pull-source recording, not available yet.
- Rail Clear History is re-hooked to the shared confirm dialog.
  It clears the visible rail and table only; the conversation
  files stay on disk because no delete-conversation command
  exists yet.

## Known gaps after v0.0.2

- `falcon serve` has no sampling flags, so chat uses server
  defaults; `falcon_send_chat` does not expose them.
- `check-updates` needs pull-source recording for real model
  update checks; the tab stays 0.
- Model load uses a fixed 4096 context; no per-model context
  is stored in prefs.
- Clear-history disk deletion needs a delete-conversation
  command (blocked on the `lib.rs` freeze during v0.0.2).
- Terminal kill is direct-child only; a runaway grandchild
  needs a process-group kill, which std does not provide.
- The app spawns `falcon serve` from `~/.local/bin/falcon`
  first. That binary must be the Dec 7 CLI-update build
  (14,508,992 B) or newer: the Dec 5 install has no
  `/v1/keys` routes, so key create/revoke answer 404
  "unknown route" against it. The Dec 5 binary is kept at
  `~/.local/bin/falcon-dec5-backup` on this VM only.
- Killing the app with SIGTERM (pkill) does not run the
  exit hook, so an owned server is left running as an
  orphan. A clean window close stops it (proven with a
  window manager). A SIGTERM handler would need a signal
  dependency; not added in v0.0.2.

## Integration bugs found live and fixed in v0.0.2

- `falcon-data.js` passed `Promise.reject(...)` eagerly as
  the fallback for load/unload/key create/revoke. The
  rejected promise was created on every call and reported
  as an unhandled rejection even when the real invoke
  succeeded. Fallbacks are lazy now (`notConnected()`).
- `chat.sendStream` checked `window.__TAURI__.ipc.Channel`,
  which does not exist in Tauri 2, so every stream fell
  back to a single non-streaming send. It now uses
  `window.__TAURI__.core.Channel`.
- `terminal.js` passed `run_id` (snake case) to
  `falcon_terminal_output` and `falcon_terminal_kill`.
  Tauri 2 wants camelCase argument keys (`runId`), so
  output polling and kill both failed silently until
  fixed. Response fields stay snake case; only the
  argument keys are camelCase.
