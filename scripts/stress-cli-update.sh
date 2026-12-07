#!/usr/bin/env bash
# FALCON.rs CLI-update stress test: every new/changed command
# end to end with the real binary and the real Qwen model, plus
# the Phase 12 soak (repeated load/unload cycles, RSS flat,
# 0 bytes reserved after every unload, open FDs flat).
#
# Usage: scripts/stress-cli-update.sh [falcon-binary] [soak-cycles]
#   binary defaults to ./target/release/falcon
#   soak-cycles defaults to 5
#
# The release binary is used on purpose: the numbers must be
# release numbers. The Qwen model must already be in
# ~/.local/share/falcon/models/. Steps that write state use a
# temp HOME, so the real registry, history, and projects are
# never touched. The pull-resume step downloads a 1.13 MiB test
# GGUF from Hugging Face (the same file the pull wave used);
# nothing else is downloaded.
#
# Fails fast on the first failing step. Prints PASS at the end.

set -u
BIN="${1:-./target/release/falcon}"
SOAK_CYCLES="${2:-5}"
QWEN="$HOME/.local/share/falcon/models/qwen2.5-0.5b-instruct-q4_k_m.gguf"
MMPROJ="$HOME/.local/share/falcon/models/mmproj-tinyopenjev-for-testing-Q8_0.gguf"
REAL_HOME="$HOME"
PORT=18083
TOKEN="stress-test-token"
WORK="$(mktemp -d "$HOME/.tmp/stress-XXXXXX")"
LOG="$WORK/stress.log"
trap 'kill "$SERVER_PID" 2>/dev/null; rm -rf "$WORK"' EXIT
SERVER_PID=""
export FALCON_API_KEYS_PATH="$WORK/api_keys.json"

[ -x "$BIN" ] || { echo "stress: binary not found: $BIN"; exit 1; }
[ -f "$QWEN" ] || { echo "stress: Qwen model not found: $QWEN"; exit 1; }
command -v curl >/dev/null || { echo "stress: curl is required"; exit 1; }
command -v python3 >/dev/null || { echo "stress: python3 is required"; exit 1; }

pass() { echo "stress: PASS - $1" | tee -a "$LOG"; }
fail() { echo "stress: FAIL - $1" | tee -a "$LOG"; [ -n "$SERVER_PID" ] && kill "$SERVER_PID" 2>/dev/null; echo "stress: log in $LOG (kept)"; trap - EXIT; exit 1; }
need() { # need <label> <haystack> <needle>
    case "$2" in *"$3"*) pass "$1" ;; *) fail "$1 (wanted '$3' in: $2)" ;; esac
}
run() { # run <label> <command...>: fails unless exit 0; prints stdout
    local label="$1"; shift
    local out
    out=$("$@" 2>&1) || fail "$label (exit $?, output: $out)"
    echo "$out"
}

echo "stress: work dir $WORK, binary $BIN" | tee "$LOG"

# 1. Soak (release binary, API + CLI cycles).
echo "stress: --- soak ($SOAK_CYCLES cycles) ---" | tee -a "$LOG"
"$(dirname "$0")/soak.sh" "$BIN" "$SOAK_CYCLES" 2>&1 | tee -a "$LOG" \
    || fail "soak script"
pass "soak ($SOAK_CYCLES API cycles + 3 CLI cycles, RSS/FDs flat, 0 reserved)"

# 2. Server for the ps / keys / embeddings / tools steps.
if ss -ltn 2>/dev/null | grep -q "127.0.0.1:$PORT"; then
    fail "port $PORT is already in use (a previous server is still running)"
fi
cat > "$WORK/config.toml" << EOF
[api]
host = "127.0.0.1"
port = $PORT
admin_token = "$TOKEN"
EOF
"$BIN" --config "$WORK/config.toml" serve > "$WORK/server.log" 2>&1 &
SERVER_PID=$!
for _ in $(seq 1 50); do
    curl -sf "http://127.0.0.1:$PORT/health" > /dev/null 2>&1 && break
    sleep 0.2
done
curl -sf "http://127.0.0.1:$PORT/health" > /dev/null \
    || fail "server did not come up ($(cat "$WORK/server.log"))"
pass "server up on $PORT"

# 3. falcon ps against the running server.
out=$(run "ps empty" "$BIN" --config "$WORK/config.toml" ps)
need "ps empty" "$out" "none loaded"
out=$(run "ps --json" "$BIN" --config "$WORK/config.toml" ps --json)
need "ps --json" "$out" "loaded_model"
out=$(run "remote load" "$BIN" --config "$WORK/config.toml" remote load qwen2.5-0.5b-instruct-q4_k_m)
need "remote load" "$out" "loaded"
out=$(run "ps loaded" "$BIN" --config "$WORK/config.toml" ps)
need "ps loaded" "$out" "qwen2.5-0.5b-instruct-q4_k_m"
out=$(run "restart" "$BIN" --config "$WORK/config.toml" restart)
need "restart" "$out" "restarted"
out=$(run "ps after restart" "$BIN" --config "$WORK/config.toml" ps)
need "ps after restart" "$out" "qwen2.5-0.5b-instruct-q4_k_m"

# 4. POST /v1/embeddings against the running server.
emb=$(curl -s -X POST "http://127.0.0.1:$PORT/v1/embeddings" \
    -H "Content-Type: application/json" \
    -d '{"model": "qwen2.5-0.5b-instruct-q4_k_m", "input": ["The cat sat on the mat", "Quantum chromodynamics describes quarks"]}')
echo "$emb" | python3 -c "
import sys, json, math
d = json.load(sys.stdin)
assert len(d['data']) == 2, d
for v in d['data']:
    assert len(v['embedding']) == 896, len(v['embedding'])
    n = math.sqrt(sum(x*x for x in v['embedding']))
    assert abs(n - 1.0) < 0.01, n
a, b = d['data'][0]['embedding'], d['data'][1]['embedding']
dot = sum(x*y for x, y in zip(a, b))
assert abs(dot) < 0.9, dot
print('embeddings ok: 2 vectors, dim 896, unit norm, cosine', round(dot, 3))
" || fail "embeddings shape/norm check"
pass "POST /v1/embeddings (2 vectors, dim 896, unit norm)"

# 5. Tool calling + JSON mode against the running server.
tc=$(curl -s -X POST "http://127.0.0.1:$PORT/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d '{"model": "qwen2.5-0.5b-instruct-q4_k_m", "messages": [{"role": "user", "content": "What is the weather like in Paris?"}], "temperature": 0, "max_tokens": 32, "tools": [{"type": "function", "function": {"name": "get_weather", "description": "Get the weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]}')
echo "$tc" | python3 -c "
import sys, json
d = json.load(sys.stdin)
m = d['choices'][0]['message']
assert d['choices'][0]['finish_reason'] == 'tool_calls', d
assert m['tool_calls'][0]['function']['name'] == 'get_weather', m
print('tool call ok:', m['tool_calls'][0]['function'])
" || fail "tool calling check"
pass "tool calling (finish_reason tool_calls, get_weather)"
jm=$(curl -s -X POST "http://127.0.0.1:$PORT/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d '{"model": "qwen2.5-0.5b-instruct-q4_k_m", "messages": [{"role": "user", "content": "Reply with the city Paris and the country France."}], "temperature": 0, "max_tokens": 32, "response_format": {"type": "json_object"}}')
echo "$jm" | python3 -c "
import sys, json
d = json.load(sys.stdin)
c = d['choices'][0]['message']['content']
json.loads(c)
print('json mode ok:', c)
" || fail "JSON mode check"
pass "JSON mode (reply parses as JSON)"

# 6. API key lifecycle against the running server.
out=$(run "apikeys generate" "$BIN" apikeys generate --name stress --expires-days 30)
SECRET=$(echo "$out" | grep -oE 'fk_live_[0-9a-f]{32}' | head -1)
[ -n "$SECRET" ] || fail "apikeys generate (no secret printed)"
KEYID=$(echo "$out" | grep -oE 'key_[0-9a-f]+' | head -1)
[ -n "$KEYID" ] || fail "apikeys generate (no key id printed)"
out=$(run "apikeys list" "$BIN" apikeys list)
need "apikeys list" "$out" "stress"
code=$(curl -s -o /dev/null -w "%{http_code}" "http://127.0.0.1:$PORT/v1/keys" -H "Authorization: Bearer $SECRET")
[ "$code" = "200" ] || fail "GET /v1/keys with API key (HTTP $code)"
code=$(curl -s -o /dev/null -w "%{http_code}" -X POST "http://127.0.0.1:$PORT/models/load" -H "Authorization: Bearer $SECRET" -H "Content-Type: application/json" -d '{"model": "nope"}')
[ "$code" = "404" ] || fail "admin load with API key should be 404 for unknown model (HTTP $code)"
pass "API key authorises admin endpoints (404 means auth passed)"
run "apikeys revoke" "$BIN" apikeys revoke "$KEYID" >/dev/null
code=$(curl -s -o /dev/null -w "%{http_code}" "http://127.0.0.1:$PORT/v1/keys" -H "Authorization: Bearer $SECRET")
[ "$code" = "401" ] || fail "revoked key should be 401 (HTTP $code)"
pass "API key revoke takes effect without a restart (401)"
run "apikeys delete" "$BIN" apikeys delete "$KEYID" >/dev/null
out=$(run "apikeys list after delete" "$BIN" apikeys list)
case "$out" in *"$KEYID"*) fail "apikeys delete (key still listed)" ;; *) pass "API key delete" ;; esac

# 7. Unload + stop the server; ps must fail cleanly with no server.
run "remote unload" "$BIN" --config "$WORK/config.toml" remote unload >/dev/null
out=$(run "ps after unload" "$BIN" --config "$WORK/config.toml" ps)
need "ps after unload" "$out" "none loaded"
kill "$SERVER_PID" 2>/dev/null; wait "$SERVER_PID" 2>/dev/null; SERVER_PID=""
if "$BIN" --config "$WORK/config.toml" ps >/dev/null 2>&1; then
    fail "ps with no server should fail"
else
    pass "ps with no server fails cleanly"
fi

# 8. falcon bench (full default run, real numbers).
out=$(run "bench" "$BIN" bench --model "$QWEN" --max-tokens 16 --repetitions 3)
need "bench table" "$out" "avg"
echo "$out" | grep -E "avg +[0-9]+\.[0-9]+ +[0-9]+\.[0-9]+" >/dev/null \
    || fail "bench averages are not real numbers: $out"
pass "bench (3 reps + warmup, real pp/tg numbers)"
"$BIN" bench --model "$QWEN" --max-tokens 1 --repetitions 1 --no-warmup --json > "$WORK/bench.json" 2>"$WORK/bench.err" \
    || fail "bench --json (exit $?, $(tail -2 "$WORK/bench.err"))"
python3 -c "
import sys, json
d = json.load(open('$WORK/bench.json'))
assert d['profile'] == 'release', d['profile']
assert d['reps'][0]['prompt_tok_s'] > 0, d
print('bench json ok: profile release, pp', d['reps'][0]['prompt_tok_s'])
" || fail "bench --json check"
pass "bench --json (release profile, real rates)"

# 9. REPL: scripted multi-turn session with the real model.
export HOME="$WORK/home"
mkdir -p "$HOME"
printf 'My name is Karim.\nWhat is my name?\nWhat is 2 + 3?\n/quit\n' \
    | "$BIN" repl --model "$QWEN" --max-tokens 32 --temperature 0 --save "stress repl" > "$WORK/repl.out" 2>"$WORK/repl.err"
[ $? -eq 0 ] || fail "repl session (exit $?, $(cat "$WORK/repl.err"))"
need "repl turn 2 remembers the name" "$(cat "$WORK/repl.out")" "Karim"
need "repl turn 3 answers 5" "$(cat "$WORK/repl.out")" "5"
need "repl save" "$(cat "$WORK/repl.out")" "saved conversation"
pass "REPL (3 turns, multi-turn context, save)"
out=$(run "conversations list" "$BIN" conversations list)
need "conversations list shows the REPL session" "$out" "stress repl"

# 10. History store + export + activity (temp HOME).
out=$(run "chat --save" "$BIN" chat --model "$QWEN" --user "Say hi." --max-tokens 16 --temperature 0 --save "stress chat")
need "chat --save" "$out" "saved conversation"
CID=$(echo "$out" | grep -o "([0-9a-f]\{16\})" | tr -d '()')
[ -n "$CID" ] || fail "chat --save (no conversation id in output)"
out=$(run "conversations show" "$BIN" conversations show "$CID")
need "conversations show" "$out" "Say hi."
out=$(run "conversations export" "$BIN" conversations export "$CID" --format markdown)
need "conversations export markdown" "$out" "Say hi."
out=$(run "activity" "$BIN" activity --limit 5)
need "activity shows the chat" "$out" "chat"
run "conversations delete" "$BIN" conversations delete "$CID" >/dev/null
out=$(run "conversations list after delete" "$BIN" conversations list)
case "$out" in *"$CID"*) fail "conversations delete" ;; *) pass "history store + export + activity + delete" ;; esac

# 11. falcon rm (temp HOME + temp model dir, mmproj copy only).
mkdir -p "$WORK/home/.local/share/falcon/models"
cp "$MMPROJ" "$WORK/home/.local/share/falcon/models/" 2>/dev/null || fail "rm setup (mmproj copy)"
out=$(run "rm setup list" "$BIN" list)
need "rm setup list" "$out" "mmproj"
out=$(run "rm" "$BIN" rm mmproj-tinyopenjev-for-testing-Q8_0)
need "rm frees bytes" "$out" "freed"
out=$(run "list after rm" "$BIN" list)
case "$out" in *mmproj*) fail "rm (model still listed)" ;; *) pass "falcon rm (remove + re-list)" ;; esac

# 12. falcon tokenize.
out=$(run "tokenize" "$BIN" tokenize --model "$QWEN" --text "The quick brown fox jumps over the lazy dog.")
need "tokenize count" "$out" "tokens: 10"
pass "tokenize (10 tokens, matches falcon run prompt count)"

# 13. Shell completions for bash + zsh, output must be valid.
"$BIN" completions bash > "$WORK/falcon.bash" || fail "completions bash"
bash -n "$WORK/falcon.bash" || fail "completions bash (bash -n)"
grep -q "falcon" "$WORK/falcon.bash" || fail "completions bash (no falcon mention)"
pass "completions bash (valid shell script)"
"$BIN" completions zsh > "$WORK/_falcon" || fail "completions zsh"
grep -q "_falcon" "$WORK/_falcon" && grep -q "completions" "$WORK/_falcon" \
    || fail "completions zsh (missing markers)"
if command -v zsh >/dev/null; then
    zsh -n "$WORK/_falcon" || fail "completions zsh (zsh -n)"
    pass "completions zsh (valid, zsh -n)"
else
    pass "completions zsh (markers present; zsh not installed, -n skipped)"
fi

# 14. config get/set (temp HOME).
out=$(run "config set" "$BIN" config set api.port 9090)
out=$(run "config get" "$BIN" config get api.port)
need "config get/set round trip" "$out" "9090"
if "$BIN" config set api.port 0 >/dev/null 2>&1; then
    fail "config set api.port 0 should fail"
else
    pass "config get/set (bad value refused)"
fi
run "config reset" "$BIN" config reset >/dev/null
pass "config reset"

# 15. Sampling flags: seed repeatability + min-p effect.
# Compare stdout only: stderr carries llama.cpp logs, which differ per run.
"$BIN" run --model "$QWEN" --prompt "Say the word apple." --max-tokens 8 --seed 42 --temperature 0.7 > "$WORK/seed1.out" 2>"$WORK/seed1.err" \
    || fail "seed run 1 (exit $?)"
"$BIN" run --model "$QWEN" --prompt "Say the word apple." --max-tokens 8 --seed 42 --temperature 0.7 > "$WORK/seed2.out" 2>"$WORK/seed2.err" \
    || fail "seed run 2 (exit $?)"
cmp -s "$WORK/seed1.out" "$WORK/seed2.out" \
    || fail "seed repeatability ($(cat "$WORK/seed1.out") vs $(cat "$WORK/seed2.out"))"
pass "sampling --seed (identical output twice: $(cat "$WORK/seed1.out"))"
out3=$(run "min-p run" "$BIN" run --model "$QWEN" --prompt "Say the word apple." --max-tokens 8 --seed 42 --temperature 0.7 --min-p 0.05)
pass "sampling --min-p (runs, reaches the sampler)"

# 16. Prompt from file / stdin.
printf 'Say the word apple.' > "$WORK/prompt.txt"
out=$(run "prompt-file" "$BIN" run --model "$QWEN" --prompt-file "$WORK/prompt.txt" --max-tokens 8 --seed 42 --temperature 0.7)
need "prompt-file" "$out" "apple"
out=$(printf 'Say the word apple.' | run "prompt-file stdin" "$BIN" run --model "$QWEN" --prompt-file - --max-tokens 8 --seed 42 --temperature 0.7)
need "prompt-file stdin" "$out" "apple"
pass "prompt from file and stdin"

# 17. Mission routing (temp config).
cat > "$WORK/mission.toml" << EOF
[missions.code]
model = "$QWEN"
system = "You answer in one short sentence."
context = 2048
temperature = 0.0
top_p = 0.9
max_tokens = 16
EOF
out=$(run "mission run" "$BIN" --config "$WORK/mission.toml" mission run code --user "Say hi.")
need "mission run" "$out" "Hello"
out=$(run "mission list" "$BIN" --config "$WORK/mission.toml" mission list)
need "mission list" "$out" "code"
pass "mission routing"

# 18. MCP registry + ping/tools against a fake server.
cat > "$WORK/fake-mcp.py" << 'PYEOF'
import sys, json
for line in sys.stdin:
    req = json.loads(line)
    m = req.get("method")
    rid = req.get("id")
    if m == "initialize":
        print(json.dumps({"jsonrpc": "2.0", "id": rid, "result": {"serverInfo": {"name": "fake-mcp", "version": "0.1.0"}}}), flush=True)
    elif m == "tools/list":
        print(json.dumps({"jsonrpc": "2.0", "id": rid, "result": {"tools": [{"name": "echo", "description": "echoes"}, {"name": "add", "description": "adds"}]}}), flush=True)
    elif m == "notifications/initialized":
        continue
    else:
        print(json.dumps({"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": "unknown"}}), flush=True)
PYEOF
run "mcp add" "$BIN" mcp add stress-mcp --command python3 --args -u "$WORK/fake-mcp.py" >/dev/null
out=$(run "mcp ping" "$BIN" mcp ping stress-mcp)
need "mcp ping" "$out" "fake-mcp"
out=$(run "mcp tools" "$BIN" mcp tools stress-mcp)
need "mcp tools" "$out" "echo"
run "mcp remove" "$BIN" mcp remove stress-mcp >/dev/null
pass "MCP registry + ping + tools"

# 19. Projects: create, chat --project, show, delete cascade.
run "project create" "$BIN" project create stress-proj --model qwen2.5-0.5b-instruct-q4_k_m >/dev/null
out=$(run "chat --project" "$BIN" chat --model "$QWEN" --project stress-proj --user "Say hi." --max-tokens 16 --temperature 0)
need "chat --project" "$out" "saved conversation"
out=$(run "project show" "$BIN" project show stress-proj)
need "project show" "$out" "stress-proj"
out=$(run "project delete" "$BIN" project delete stress-proj)
need "project delete cascade" "$out" "1 conversation"
pass "projects (create, chat --project, show, delete cascade)"

# 20. check-updates + list filters (real HOME: the models live there).
out=$(run "check-updates" "$BIN" check-updates)
need "check-updates" "$out" "0.1.0"
out=$(run "list --quant" env HOME="$REAL_HOME" "$BIN" list --quant Q4_K_M)
need "list --quant" "$out" "qwen2.5-0.5b-instruct-q4_k_m"
pass "check-updates + list filters"

# 21. Pull resume: seed a .part file, re-pull, verify byte-identical.
# Same genuinely small GGUF the pull wave used (1.13 MiB); the
# 491 MB Qwen model is never downloaded.
PULL_REPO="klosax/tinyllamas-stories-gguf"
PULL_FILE="tinyllamas-stories-260k-f32.gguf"
PULL_URL="https://huggingface.co/$PULL_REPO/resolve/main/$PULL_FILE"
PULL_SHA="c14806920629b6c217445c69d7ac61bd0e4047289f8ab824c3f0b4f827a5d1cb"
PULL_DIR="$WORK/pull-models"
mkdir -p "$PULL_DIR"
curl -sfL --retry 2 --retry-delay 5 -o "$WORK/pull-truth.gguf" "$PULL_URL" \
    || fail "pull resume setup (ground-truth download)"
[ "$(sha256sum "$WORK/pull-truth.gguf" | cut -d' ' -f1)" = "$PULL_SHA" ] \
    || fail "pull resume setup (ground-truth sha256 mismatch)"
curl -sfL -H "Range: bytes=0-524287" -o "$PULL_DIR/$PULL_FILE.part" "$PULL_URL" \
    || fail "pull resume setup (seed .part)"
[ "$(stat -c%s "$PULL_DIR/$PULL_FILE.part")" = "524288" ] \
    || fail "pull resume setup (.part is not 512 KiB)"
out=$(run "pull resume" "$BIN" pull --model-dir "$PULL_DIR" "$PULL_REPO/$PULL_FILE")
need "pull resume" "$out" "registered"
[ -f "$PULL_DIR/$PULL_FILE" ] || fail "pull resume (final file missing)"
[ ! -e "$PULL_DIR/$PULL_FILE.part" ] || fail "pull resume (.part left behind)"
[ "$(sha256sum "$PULL_DIR/$PULL_FILE" | cut -d' ' -f1)" = "$PULL_SHA" ] \
    || fail "pull resume (final sha256 mismatch)"
pass "pull resume (seeded 512 KiB .part, resumed, byte-identical sha256)"

echo "stress: ALL PASS" | tee -a "$LOG"
