# FALCON.rs - CLI comparison with llama.cpp and Ollama

Date: 2026-12-05, updated 2026-12-07 (CLI update: ps, REPL, history, bench, API keys, completions and more). FALCON at Phase 12, remote main `7ba3d9a8`, plus the CLI update of 2026-12-07 (unpushed at the time of this edit).

This compares what a user can do from the terminal (and over HTTP)
with three tools that overlap: llama.cpp (the engine FALCON uses as
a backend), Ollama (the friendly local model runner), and FALCON
(the orchestrator). It is a command surface comparison, not a
speed comparison. No speed numbers are claimed here.

FALCON facts below were verified in `apps/falcon-cli/src/main.rs`,
`crates/falcon-api/src/routes.rs` and `crates/falcon-api/src/handlers.rs`,
`README.md`, `docs/CONFIGURATION.md`, and `docs/PHASE_9_REPORT.md`.
llama.cpp and Ollama facts come from the sources listed at the end;
where two sources disagree, the doc says so instead of picking one
silently.

## FALCON surface, as it stands

CLI: `doctor`, `hardware [--json]`, `backends [select]`, `run`,
`chat`, `repl`, `bench`, `tokenize`, `embed`, `models list/inspect/load/unload/remove`,
`pull <owner/repo/file.gguf>` (D-16, resume per D-31), `memory estimate/status`,
`scheduler status`, `serve [--host --port]`, `ps`, `remote load/unload`,
`restart`, `conversations list/show/export/star/delete`, `activity`,
`mission list/show/run`, `mcp list/add/remove/enable/disable/ping/tools`,
`apikeys generate/list/revoke/delete`, `project create/list/show/delete`,
`completions <shell>`, `config list/get/set/reset`, `check-updates`,
`list [--state --quant --arch]`, plus short aliases
`load`, `unload`, `list` (`ls`), `inspect` (`info`), `estimate`,
`mem`, `sched`, `rm` (D-15). Global `--config`, `--version`, `--help`.
No subcommand prints help.

API (`falcon serve`, default `127.0.0.1:8080`): `GET /health`,
`GET /v1/models`, `POST /v1/completions`, `POST /v1/chat/completions`,
`POST /v1/embeddings`, `POST /models/load`, `POST /models/unload`,
`GET /v1/keys`, `POST /v1/keys`, `POST /v1/keys/{id}/revoke`,
`GET /hardware`, `GET /runtime`, `GET /metrics`. Streaming is SSE.
Admin endpoints need the per-install bearer token (D-06) or a named
API key (D-21); read and generation endpoints need none. Chat
completions accept `tools` and `response_format: {"type": "json_object"}` (D-29).

Things FALCON has that neither competitor has: memory budgets with
enforced reservations (`memory estimate/status`), a workload
scheduler with priorities, aging, leases and eviction
(`scheduler status`, live inside the API), a per-generation timing
split (`run/chat --timing`, `GET /metrics`), an install check
(`doctor`), a backend selector (`backends select`), and a
load/unload API for swapping models without restarting the server.

## Table 1: llama.cpp

Status means: covered (FALCON does this), partial (FALCON does
part of it), missing (FALCON has no equivalent).

| Capability | llama.cpp command | FALCON equivalent | Status |
|---|---|---|---|
| Download a model from Hugging Face | `llama-cli -hf user/repo:Q4_K_M`, `--hf-repo` / `--hf-file`, `llama-server -hf ...` | `falcon pull owner/repo/file.gguf` (or `--file` with a bare repo; `--force` re-downloads; `HF_TOKEN` for gated repos) | covered |
| List downloaded models | `llama-cli --cache-list`, `LLAMA_CACHE` sets the cache dir | `falcon list` (or `models list`) | covered |
| Inspect a model file | `llama-gguf` (metadata, architecture) | `falcon inspect <name>` (format, size, arch, quant, context, layers) | covered |
| One-shot generation | `llama-cli -m model.gguf -p "..."` | `falcon run --model ... --prompt ...` | covered |
| Interactive chat | `llama-cli -m model.gguf -cnv`, slash commands `/exit /regen /clear /read` | `falcon repl --model ...` loads once and chats until `/quit`; `/help /save /clear /model`, Ctrl-C cancels a reply (D-18). `falcon chat` stays one-shot | covered |
| Chat template | `llama-cli --jinja` (required for correct output) | `falcon chat` renders the model's own template, invents none | covered |
| Sampling flags | `--temp --top-k --top-p --min-p --repeat-penalty --repeat-last-n -s` (seed), mirostat, grammar | `--temperature --top-k --top-p --min-p --repeat-penalty --stop --timeout-secs --max-tokens --seed --threads --flash-attn` (D-26); mirostat and grammar (other than JSON mode) still missing | partial |
| Prompt from a file | `llama-cli -f prompt.txt` | `run --prompt-file` / `chat --user-file`, `-` reads stdin (D-26) | covered |
| Threads and batch | `-t/--threads -tb/--threads-batch -b/--batch-size -ub/--ubatch-size` | `--threads` on `run`/`chat` (D-26); batch size still missing; `--batch` exists only in `memory estimate` | partial |
| GPU offload | `-ngl/--n-gpu-layers`, `--device`, `--split-mode`, `--tensor-split`, `--main-gpu` | `--gpu-layers`, `[gpu] default_layers` in config | partial |
| List GPU devices | `llama-server --list-devices` | `falcon hardware` (GPUs, driver, VRAM, Vulkan loader) | covered |
| Flash attention, KV cache quant | `-fa/--flash-attn`, `--cache-type-k/v` | `--flash-attn` on `run`/`chat` (D-26); KV cache quant still missing | partial |
| Context handling | `-c/--ctx-size`, `--keep`, `--no-context-shift`, `--rope-scaling` | `--context` only | partial |
| Serve an HTTP API | `llama-server -m model.gguf [--host --port]` | `falcon serve [--host --port]` | covered |
| OpenAI-compatible API | `POST /v1/chat/completions`, `/v1/completions`, `/v1/models`, `/v1/embeddings`, `/v1/responses`, `/v1/rerank` | `POST /v1/chat/completions`, `/v1/completions`, `GET /v1/models`, `POST /v1/embeddings`; `/v1/responses` and `/v1/rerank` still missing | partial |
| Anthropic-compatible API | `POST /v1/messages` | none | missing |
| Native completion API | `POST /completion`, `/tokenize`, `/detokenize`, `/apply-template`, `/infill` | none over HTTP; `falcon tokenize` exists on the CLI (D-28) | missing |
| Embeddings | `POST /v1/embeddings`, `llama-embedding`, `llama-server --embeddings` | `POST /v1/embeddings` and `falcon embed` (D-25) | covered |
| Reranking | `POST /v1/rerank` | none | missing |
| Tool calling, JSON mode, grammar | `llama-server` accepts `tools`, `response_format`, grammar | `tools` and `response_format: {"type": "json_object"}` on chat completions, grammar-constrained (D-29); `json_schema` rejected | covered |
| Parallel slots | `llama-server -np N` | none; one generation per model, D-11 fail-fast | missing |
| Server introspection | `GET /props`, `GET /slots`, `GET /metrics` (Prometheus, needs `--metrics`), `GET /health` | `GET /hardware`, `GET /runtime` (loaded model, queue, memory), `GET /metrics` (JSON, not Prometheus), `GET /health`; `falcon ps` reads them from the CLI (D-17) | partial |
| Load/unload models over HTTP | none; the server serves the model it started with | `POST /models/load`, `POST /models/unload` | covered |
| Auth | `llama-server --api-key` (all endpoints) | bearer token for admin endpoints only (D-06), plus named API keys (D-21) | partial |
| Built-in web UI | `llama-server` serves SimpleChat on `/` (`--no-webui` to turn it off) | none; the GUI is a separate planned project | missing |
| Benchmarks | `llama-bench -m model.gguf -p 512 -n 128` (prompt processing and generation, flag sweeps) | `falcon bench` (fixed prompt, warmup, pp/tg split, table and JSON; D-20) | covered |
| Quantize a model | `llama-quantize in.gguf out.gguf Q4_K_M`, `llama-imatrix` for importance matrices | none | missing |
| Measure quantization quality | `llama-perplexity -m model.gguf -f corpus` | none | missing |
| Split, hash, convert models | `llama-gguf-split`, `llama-gguf-hash`, `convert_hf_to_gguf.py` | none | missing |
| Fit a model to memory | `llama fit-params` (recommended context and layer split) | `falcon memory estimate` (RAM/VRAM need, budget check) | covered |
| Shell completions | `llama-cli --completion-bash` | `falcon completions <bash\|zsh\|fish\|powershell\|elvish>` (D-27) | covered |
| Version | `llama-cli --version` | `falcon --version` | covered |
| Config file | `~/.config/llama.cpp/config.toml`, `LLAMA_ARG_*` env vars | `~/.config/falcon/config.toml`, `--config`, validated by `doctor` | covered |
| Logs | server logs to stdout | `falcon serve` logs to stderr via tracing | covered |

Port note: the official llama.cpp API docs say the server listens
on `http://localhost:8080`, while a cheat sheet verified on build
b12020 says current builds default to port 9931. Treat the port as
build-dependent and pass `--port` explicitly.

## Table 2: Ollama

| Capability | Ollama command | FALCON equivalent | Status |
|---|---|---|---|
| Download a model | `ollama pull llama3.2` (re-pull updates it) | `falcon pull owner/repo/file.gguf` (`--force` re-downloads; `HF_TOKEN` for gated repos) | covered |
| List local models | `ollama list` / `ollama ls` | `falcon list` (or `models list`) | covered |
| Show model details | `ollama show <model>` (`--parameters --modelfile --template --system --license`) | `falcon inspect <name>` (metadata only; no template, parameters, or license) | partial |
| Remove a model | `ollama rm <model>` | `falcon rm <name>` (D-22); refuses while loaded | covered |
| Copy a model under a new name | `ollama cp <source> <dest>` | none | missing |
| Create a model from a Modelfile | `ollama create <name> -f Modelfile` | none; no Modelfile concept | missing |
| Push a model to a registry | `ollama push <name>` (ollama.com) | none; no registry | missing |
| Run and chat | `ollama run <model>` (pulls first if missing, interactive REPL), `ollama run <model> "prompt"` | `falcon run` (one-shot), `falcon chat` (one-shot), `falcon repl` (interactive, D-18) | covered |
| Interactive chat | `ollama run` REPL (`/bye`, `/set`, `/show`) | `falcon repl` (`/quit`, `/save`, `/clear`, `/model`) | covered |
| Sampling and runtime options | `ollama run --think --format json --keepalive 5m --verbose`, per-request `options` object | `--temperature --top-k --top-p --min-p --repeat-penalty --stop --timeout-secs --max-tokens --seed --threads --flash-attn` (D-26); `--format json` via `response_format` on the API (D-29) | partial |
| List running models | `ollama ps` (size, processor, context, until) | `falcon ps` (D-17) | covered |
| Stop (unload) a running model | `ollama stop <model>` | `falcon remote unload` and `falcon restart` (D-17) | covered |
| Serve | `ollama serve` (alias `start`, default port 11434) | `falcon serve` (default `127.0.0.1:8080`) | covered |
| Native API | `POST /api/generate`, `/api/chat`, `/api/embed`, `GET /api/tags`, `GET /api/ps`, `POST /api/show`, `POST /api/pull`, `POST /api/push`, `POST /api/create`, `POST /api/copy`, `DELETE /api/delete`, `GET /api/version` | `POST /v1/completions`, `POST /v1/chat/completions`, `POST /v1/embeddings`, `GET /v1/models`, `POST /models/load`, `POST /models/unload`, `GET/POST /v1/keys` | partial |
| Embeddings | `POST /api/embed` (`/api/embeddings` legacy), `POST /v1/embeddings` | `POST /v1/embeddings` and `falcon embed` (D-25) | covered |
| OpenAI-compatible API | `POST /v1/chat/completions`, `/v1/completions`, `/v1/models`, `/v1/models/{model}`, `/v1/embeddings`, `/v1/responses` | `POST /v1/chat/completions`, `/v1/completions`, `GET /v1/models`, `POST /v1/embeddings`; `/v1/responses` still missing | partial |
| Anthropic-compatible API | `POST /v1/messages` | none | missing |
| Tool calling | `/api/chat` accepts `tools` | `tools` on chat completions (D-29) | covered |
| Streaming | native API streams by default, OpenAI SSE | SSE on completions and chat completions | covered |
| Keepalive (unload timer) | `--keepalive`, `ps` shows UNTIL | scheduler leases expire, but no keepalive setting on load | partial |
| Multiple models loaded | yes, several models can stay loaded | one loaded model at a time in the server | partial |
| Hardware and memory reporting | `ollama ps` shows processor (CPU/GPU) and size per model | `falcon hardware`, `falcon mem`, `GET /runtime`, `GET /metrics` | covered |
| Config | env vars (`OLLAMA_HOST`, `OLLAMA_MODELS`, `OLLAMA_CONTEXT_LENGTH`) | TOML config file, `--config`, validated by `doctor` | covered |
| Auth | none; anyone who can reach port 11434 can pull, delete, and run | bearer token for admin endpoints (D-06) | covered |
| Version | `ollama -v` | `falcon --version` | covered |
| Point other tools at it | `ollama launch [APP]` (Claude Code, Codex, OpenCode, and others) | none | missing |
| Logs | `ollama serve` prints logs in the foreground | `falcon serve` logs to stderr via tracing | covered |

## What is still missing

Ranked by value for FALCON's own goals: a local, CPU-first
orchestrator for a ThinkPad, GGUF models, an OpenAI-compatible
API. "Worth adding" means it fits the orchestrator job and a user
would feel its absence daily. "Out of scope" means it belongs to
the engine underneath or to a product FALCON is not.

### Covered in the CLI update of 2026-12-07

All nine items this section listed on 2026-12-05 are now covered (see
`docs/TECHNICAL_DECISIONS.md` D-17 to D-33 for the decisions):

1. `falcon ps` and a server-aware CLI (D-17): `ps`, `remote load/unload`,
   `restart`.
2. Interactive chat (D-18): `falcon repl`, plus conversation history
   (D-19): `chat --save`, `conversations list/show/export/star/delete`,
   `activity`, and projects (D-33): `falcon project`.
3. `falcon bench` (D-20).
4. `falcon rm` (D-22).
5. `POST /v1/embeddings` and `falcon embed` (D-25).
6. Sampling and run flags: `--seed`, `--min-p`, `--threads`,
   `--flash-attn`, plus `--prompt-file` / `--user-file` (D-26).
7. Shell completions (D-27): `falcon completions`.
8. `falcon tokenize` (D-28).
9. Tool calling and JSON mode on the API (D-29).

Also covered in the same update, from the GUI-vs-CLI audit
(`~/workspace/falcon-gui/audit-gui-vs-cli.md`): named API keys (D-21),
missions (D-23), MCP server registry (D-24), config management (D-30),
pull pause/cancel/resume (D-31), list filters and the update check
(D-32).

### Still missing

- Anthropic-compatible `POST /v1/messages`, native completion
  endpoints (`/completion`, `/detokenize`, `/apply-template`,
  `/infill`), reranking (`/v1/rerank`), `/v1/responses`,
  parallel slots, `--think`, keepalive on load. Useful API
  surface, but low value for a local single-user orchestrator;
  revisit if an app needs one.
- Mirostat sampling, KV cache quant, batch-size flags, rope
  scaling, context keep/shift. Engine-level sampling knobs;
  add only with a measured reason.
- `ollama cp`, `ollama create` from a Modelfile, `ollama push`.
  These assume a registry and a naming layer FALCON does not
  have and does not need: local files plus `registry.toml`.
- A built-in web UI. llama-server ships SimpleChat; FALCON's
  GUI is a separate planned project, not a server flag.

Covered since this doc was written: `falcon pull` (D-16).
Hugging Face downloads were gap 1 here; `falcon pull
owner/repo/file.gguf` now downloads to the model dir, shows
progress, verifies the GGUF magic, and registers the model.

### Missing but out of scope

- Quantization, importance matrices, perplexity, GGUF split and
  hash, HF-to-GGUF conversion (`llama-quantize`, `llama-imatrix`,
  `llama-perplexity`, `llama-gguf-split`, `convert_hf_to_gguf.py`).
  These make model files. FALCON consumes GGUF files; making
  them is the engine's tooling, not the orchestrator's job.
- `ollama push`, `ollama create` from a Modelfile, `ollama cp`.
  These assume a registry and a naming layer FALCON does not
  have and does not need: local files plus `registry.toml`.
- TTS, diffusion, multimodal chat, finetuning, speculative
  decoding, RPC serving (`llama-tts`, `llama-diffusion-cli`,
  `llama-mtmd-cli`, `llama-finetune`, `llama-speculative`,
  `llama rpc-server`). Different workloads, not this project.
- `llama-server` extras: `/v1/responses`, `/v1/messages`
  (Anthropic), `/infill`, `/apply-template`, `/rerank`,
  `/lora-adapters`. Useful API surface, but low value for a
  local single-user orchestrator; revisit if an app needs one.
- Multi-GPU tensor split and main-GPU selection
  (`--split-mode`, `--tensor-split`, `--main-gpu`). The
  ThinkPad has one integrated GPU; there is nothing to split.
- Prometheus `/metrics`. FALCON metrics are JSON by design;
  Prometheus is a format choice, not a missing capability.
- A built-in web UI. llama-server ships SimpleChat; FALCON's
  GUI is a separate planned project, not a server flag.

### What FALCON already does better

Worth remembering before adding anything: enforced memory
budgets and reservations, a scheduler with priorities and
leases, per-generation timing splits, `doctor`, backend
selection, and model load/unload over HTTP without restarting
the server. Neither llama.cpp nor Ollama has those, and they
are the reason FALCON exists. New commands should be judged
against that bar: they should orchestrate, not re-implement
the engine.

## Sources

FALCON (read 2026-12-05): `apps/falcon-cli/src/main.rs`,
`crates/falcon-api/src/routes.rs`,
`crates/falcon-api/src/handlers.rs`, `README.md`,
`docs/CONFIGURATION.md`, `docs/PHASE_9_REPORT.md`.

llama.cpp:

- Official API server docs: https://llamacpp.pages.dev/docs/api
- `llama-cli` man page: https://manpages.debian.org/testing/llama.cpp-tools/llama-cli.1.en.html
- llama.cpp cheat sheet (build b12020): https://computingforgeeks.com/llama-cpp-cheat-sheet/
- llama-server endpoints tour: https://mvysny.github.io/llama-server-endpoints/
- llama.cpp tools overview: https://git.hydrar.de/jmarya/knowledge/raw/commit/205c26a2aba322162d4dda1a34305e2c3afedc23/technology/applications/utilities/llama.cpp.md

Ollama:

- CLI reference: https://pkg.go.dev/github.com/ollama/ollama@v0.6.1
- Ollama commands cheat sheet (v0.40.14): https://computingforgeeks.com/ollama-commands-cheat-sheet/
- Ollama API reference (v0.40.17): https://cohorte.co/blog/ollama-api
- Ollama API guide (v0.32): https://lumadock.com/tutorials/ollama-api-guide
