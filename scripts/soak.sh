#!/usr/bin/env bash
# FALCON.rs soak test: repeated load/generate/unload cycles
# against the real model, through the live API and the CLI.
#
# Usage: scripts/soak.sh [falcon-binary] [cycles]
#   binary defaults to ./target/release/falcon
#   cycles defaults to 10 API cycles (plus 3 CLI cycles)
#
# Each API cycle loads the model, runs one completion, checks the
# text, unloads, and records the server's RSS and open file
# descriptor count from /proc. The run fails if any cycle fails,
# if a completion has no real text, or if memory is still
# reserved after an unload. It prints the first/last/max RSS and
# FD counts at the end, so a leak shows up as a rising number.
#
# The model must already be in ~/.local/share/falcon/models/.

set -u
BIN="${1:-./target/release/falcon}"
CYCLES="${2:-10}"
MODEL="qwen2.5-0.5b-instruct-q4_k_m"
PORT=18082
TOKEN="soak-test-token"
WORK="$(mktemp -d)"
LOG="$WORK/soak.log"
trap 'kill "$SERVER_PID" 2>/dev/null; rm -rf "$WORK"' EXIT

cat > "$WORK/config.toml" << EOF
[api]
host = "127.0.0.1"
port = $PORT
admin_token = "$TOKEN"
EOF

rss_kib() { grep VmRSS "/proc/$1/status" 2>/dev/null | awk '{print $2}'; }
fds() { ls "/proc/$1/fd" 2>/dev/null | wc -l; }

"$BIN" --config "$WORK/config.toml" serve > "$WORK/server.log" 2>&1 &
SERVER_PID=$!
for _ in $(seq 1 50); do
    curl -sf "http://127.0.0.1:$PORT/health" > /dev/null 2>&1 && break
    sleep 0.2
done
curl -sf "http://127.0.0.1:$PORT/health" > /dev/null \
    || { echo "soak: server did not come up"; cat "$WORK/server.log"; exit 1; }
echo "soak: server up (pid $SERVER_PID), $CYCLES API cycles + 3 CLI cycles"

echo "cycle rss_kib fds reserved_after_unload" > "$LOG"
FIRST_RSS=""; LAST_RSS=""; MAX_RSS=0; FIRST_FD=""; LAST_FD=""; MAX_FD=0
for i in $(seq 1 "$CYCLES"); do
    code=$(curl -s -o /dev/null -w "%{http_code}" -X POST "http://127.0.0.1:$PORT/models/load" \
        -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
        -d "{\"model\": \"$MODEL\"}")
    [ "$code" = "200" ] || { echo "soak: cycle $i load failed (HTTP $code)"; exit 1; }
    text=$(curl -s -X POST "http://127.0.0.1:$PORT/v1/completions" \
        -H "Content-Type: application/json" \
        -d "{\"model\": \"$MODEL\", \"prompt\": \"The capital of France is\", \"max_tokens\": 16}" \
        | python3 -c "import sys,json; print(json.load(sys.stdin)['choices'][0]['text'])" 2>/dev/null)
    case "$text" in
        *Paris*) ;;
        *) echo "soak: cycle $i completion had no real text: $text"; exit 1 ;;
    esac
    code=$(curl -s -o /dev/null -w "%{http_code}" -X POST "http://127.0.0.1:$PORT/models/unload" \
        -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
        -d "{\"model\": \"$MODEL\"}")
    [ "$code" = "200" ] || { echo "soak: cycle $i unload failed (HTTP $code)"; exit 1; }
    reserved=$(curl -s "http://127.0.0.1:$PORT/runtime" \
        | python3 -c "import sys,json; print(json.load(sys.stdin)['memory']['reserved_bytes'])" 2>/dev/null)
    [ "$reserved" = "0" ] || { echo "soak: cycle $i reserved $reserved bytes after unload"; exit 1; }
    RSS=$(rss_kib "$SERVER_PID"); FD=$(fds "$SERVER_PID")
    [ -n "$RSS" ] || { echo "soak: cycle $i server is gone"; exit 1; }
    [ -z "$FIRST_RSS" ] && FIRST_RSS=$RSS && FIRST_FD=$FD
    LAST_RSS=$RSS; LAST_FD=$FD
    [ "$RSS" -gt "$MAX_RSS" ] && MAX_RSS=$RSS
    [ "$FD" -gt "$MAX_FD" ] && MAX_FD=$FD
    echo "$i $RSS $FD $reserved" >> "$LOG"
    echo "soak: cycle $i ok (rss ${RSS} KiB, fds $FD)"
done

for i in 1 2 3; do
    out=$("$BIN" run --model "$HOME/.local/share/falcon/models/$MODEL.gguf" \
        --prompt "The capital of France is" --max-tokens 16 \
        --temperature 0 --top-k 0 --top-p 1 --repeat-penalty 1 2>/dev/null)
    case "$out" in
        *Paris*) echo "soak: CLI cycle $i ok" ;;
        *) echo "soak: CLI cycle $i had no real text: $out"; exit 1 ;;
    esac
done

kill "$SERVER_PID" 2>/dev/null
wait "$SERVER_PID" 2>/dev/null
echo "soak: PASS - $CYCLES API cycles + 3 CLI cycles, all real text"
echo "soak: server RSS KiB first=$FIRST_RSS last=$LAST_RSS max=$MAX_RSS"
echo "soak: server open FDs first=$FIRST_FD last=$LAST_FD max=$MAX_FD"
