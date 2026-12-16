# FALCON.rs - CONFIGURATION

The config file is TOML, optional, and validated at startup: a
bad file is a startup error, never a silent fallback to
defaults. Unknown keys are rejected and named with their full
dotted path (for example `unknown config key 'api.prot'`), so a
typo cannot silently keep a default. If a config written for an
older version now fails this way, fix the spelling or remove
the key it names. An example with every key is in
`docs/EXAMPLE_CONFIG.toml`; copy it to use it:

```bash
cp docs/EXAMPLE_CONFIG.toml ~/.config/falcon/config.toml
falcon doctor
```

## Where it is read from

- `--config <path>` on the command line (required when given:
  a missing or invalid file is an error).
- Otherwise `~/.config/falcon/config.toml` when it exists.
- Otherwise built-in defaults. No config file is needed to run.

## Keys

### `model_dir` and `data_dir`

`data_dir` is the directory for runtime data (run history and
API keys). Default: `~/.local/share/falcon`.

`model_dir` is the directory where local GGUF models are
discovered. When `model_dir` is not set, it is derived as
`<data_dir>/models`. With neither key set that is the
historical default `~/.local/share/falcon/models`, so existing
installs see no change. The model registry file lives in
`data_dir` (`registry.toml` next to the default `models`
directory) and stores metadata only, never model weights.

```toml
data_dir = "~/falcon-data"
# model_dir is derived as ~/falcon-data/models here.
# Set it explicitly to keep models somewhere else:
# model_dir = "~/models"
```

Path values may start with `~` or `~/`, meaning your home
directory; this applies to `model_dir`, `data_dir`, and a
mission `model` that is a path. The `~user` form is not
expanded. Absolute and relative paths are used as written.

Migration note: before this derivation existed, setting only
`data_dir` left `model_dir` at
`~/.local/share/falcon/models`. A config that sets a custom
`data_dir` and no `model_dir` now looks for models under
`<data_dir>/models` instead; no files are moved. To keep the
old location, set `model_dir` explicitly.

### `[api]`

```toml
[api]
host = "127.0.0.1"
port = 8080
# admin_token = "a-long-random-token-here"
```

- `host`: bind address. Default `127.0.0.1` (localhost only).
  Do not set `0.0.0.0` unless you understand the exposure: the
  server has no TLS and no per-client identity (see D-06).
- `port`: 1-65535. Default 8080. `0` is rejected.
- `admin_token`: bearer token for `POST /models/load` and
  `POST /models/unload`. When unset, the server generates a
  random token at startup (24 bytes from `/dev/urandom`, hex),
  prints it once to stderr, and keeps it in memory only. It is
  never written to disk by the server. Read endpoints (`/health`,
  `/v1/models`, `/hardware`, `/runtime`, `/metrics`) and
  generation endpoints (`/v1/completions`,
  `/v1/chat/completions`) need no token.

CLI overrides: `falcon serve --host 127.0.0.1 --port 9090`
overrides the file for that run.

### `[api.sampling]`

Server-wide sampling defaults for `POST /v1/completions` and
`POST /v1/chat/completions`. Every key is optional; a field a
request names always wins, and an unset key keeps the engine
default.

```toml
[api.sampling]
temperature = 0.7
top_k = 40
top_p = 0.9
min_p = 0.0
repeat_penalty = 1.1
# seed = 42
max_tokens = 128
```

- `temperature`: 0.0-2.0 (0 = greedy). Engine default 0.7.
- `top_k`: 0-100 (0 disables it). Engine default 40.
- `top_p`: (0.0, 1.0]. Engine default 0.9.
- `min_p`: 0.0-1.0 (0 disables it). Engine default 0.
- `repeat_penalty`: greater than 0 (1.0 disables it). Engine
  default 1.1.
- `seed`: sampler seed. A set seed makes runs repeatable for
  the same model and prompt; greedy decoding ignores it.
- `max_tokens`: greater than 0. Engine default 128.
- `batch_threads`: threads for prompt processing. Unset keeps
  the backend default.

An out-of-range value is a startup error naming the key, for
example `api.sampling.temperature`.

The same values can be set for one run with flags:
`falcon serve --temperature 0.2 --top-k 20 --top-p 0.95
--min-p 0.05 --repeat-penalty 1.05 --seed 7 --max-tokens 256`.
A flag overrides the matching config key for that run.

### `[memory]`

```toml
[memory]
# max_ram_bytes = 8589934592
# max_vram_bytes = 4294967296
os_headroom_bytes = 1073741824
```

- `max_ram_bytes`: optional hard cap on RAM FALCON may reserve,
  in bytes. Must be greater than `os_headroom_bytes` when set.
  `None` (the default) means no explicit cap beyond the OS
  headroom rule.
- `max_vram_bytes`: optional hard cap on VRAM, in bytes. Only
  enforced when the total VRAM is known; an integrated GPU with
  unknown VRAM is never capped by a guessed number.
- `os_headroom_bytes`: RAM kept free for the OS, in bytes. Must
  be greater than 0. Default 1 GiB. The effective headroom is
  the larger of this value and 10% of total RAM.

A load that does not fit the budget is refused before the
backend sees the model, with a clear error (`falcon memory
estimate --model <path>` shows what a load would need; it is an
estimate, not a measurement).

### `[gpu]`

```toml
[gpu]
# default_layers = 12
```

Default layers to offload when a load does not name a count.
Unset means CPU-only unless the caller asks (`--gpu-layers` on
the CLI, `gpu_layers` in the API). `0` forces CPU-only. A
positive value offloads that many layers when the build and the
machine support it, and falls back to CPU with a warning when
they do not. The conservative starting point on an integrated
GPU is half the model's layers; a discrete GPU with known
dedicated VRAM takes all of them. See D-12 in
`docs/TECHNICAL_DECISIONS.md`.

### `[logging]`

```toml
[logging]
level = "info"
```

One of `trace`, `debug`, `info`, `warn`, `error`
(case-insensitive). Default `info`. Unknown values are
rejected at startup.

### `[telemetry]`

```toml
[telemetry]
enabled = true
```

Metrics and diagnostics (Phase 11): in-memory counters and
timing stats exposed on `GET /metrics`, plus bounded 32-entry
ring buffers for recent errors and backend selections. No
persistence, no external service, no phone-home. `false`
records nothing at all. `GET /metrics` also reports the live
RSS and open file descriptor count, so a leak across repeated
loads shows up there (Phase 12).

### `[missions]`

A mission is a named task-to-model routing: a model, an
optional system prompt, and sampling defaults. See D-23 in
`docs/TECHNICAL_DECISIONS.md`.

```toml
[missions.code]
model = "qwen2.5-0.5b-instruct-q4_k_m"   # a registered model name, or a path to a .gguf file
system = "You write Rust."               # optional system prompt
context = 4096                           # optional, default 4096
temperature = 0.7                        # optional, default 0.7
top_p = 0.9                              # optional, default 0.9
max_tokens = 128                         # optional, default 128
role = "coder"                           # optional: chat, coder, embeddings, custom
can_delegate_to = []                     # optional missions this one may delegate to
priority = "normal"                      # optional: low, normal, high, critical
```

`falcon mission list/show/run` and `falcon chat --mission <name>`
use a mission. A mission `model` that starts with `~/` is
expanded against your home directory. The model is resolved at
run time: an existing
path wins, then a registered model name, then
`<model_dir>/<name>[.gguf]`. An explicit CLI flag wins over the
mission value, which wins over the built-in default.

## Managing the config from the CLI

`falcon config list` prints the effective config and the file it
came from. `falcon config get <key>` / `falcon config set <key>
<value>` read and write single keys (`model_dir`, `api.host`,
`api.port`, `api.admin_token`, `memory.max_ram_bytes`,
`memory.max_vram_bytes`, `memory.os_headroom_bytes`,
`gpu.default_layers`, `logging.level`, `telemetry.enabled`).
`set` validates the key and the value before writing, so a bad
value never reaches disk; it rewrites the whole file, so
hand-written comments do not survive a `set`. The rewrite also
writes the effective `model_dir` and `data_dir` explicitly
(with any `~` expanded), so after a `set` the model directory
no longer follows later `data_dir` edits until you remove the
`model_dir` line again. `set <key> unset`
clears an optional key. `falcon config reset` deletes the file
and restores defaults. `get api.admin_token` prints `<set>` or
`unset`, never the token value.

Named API keys (D-21) are not config keys: they live in
`~/.local/share/falcon/api_keys.json` and are managed with
`falcon apikeys generate/list/revoke/delete`.

## Validation errors

`falcon doctor` reports config problems with the file, the key,
and the reason, for example `api.port must be 1..=65535`,
`logging.level: unknown log level 'loud'`, or
`unknown config key 'api.prot'`. Fix the key it names; there is
no fallback to defaults for a file that exists but is invalid.
