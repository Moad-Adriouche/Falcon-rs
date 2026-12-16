#!/usr/bin/env bash
# FALCON.rs floor-tier harness: one generation run under
# floor-tier limits (4 GB RAM class, dual-core, CPU only), so
# every version can re-run the same check and compare numbers.
# See docs/FLOOR_TIER.md for what this proves and what it does
# not. Numbers from a bigger host under caps are a proxy, not
# floor hardware evidence.
#
# Usage: scripts/floor-tier.sh [falcon-binary] [model.gguf]
#   binary defaults to ./target/release/falcon (repo root)
#   model defaults to the 0.5B Qwen in ~/.local/share/falcon/models/
# The model file is only read, never written. All state goes to
# a throwaway data dir that is deleted on exit; live registry
# and run history are never touched.
#
# Limits, best available first, always labelled in the output:
#   1. systemd-run --user --scope with MemoryMax and CPUQuota
#      (real cgroup caps), plus taskset pinning when present.
#   2. Fallback when there is no user systemd bus (containers,
#      some VMs): taskset pinning for CPU, prlimit --as as a
#      virtual-memory guard. That is NOT an RSS cgroup cap and
#      the output says so; RSS is measured, not enforced.
#   3. No taskset either: thread flags only, labelled as such.
#
# Overrides (environment):
#   FALCON_FLOOR_MEM_MB   memory cap in MiB        (default 3584)
#   FALCON_FLOOR_CORES    CPU cores to pin/quota   (default 2)
#   FALCON_FLOOR_CONTEXT  context tokens           (default 2048)
#   FALCON_FLOOR_TOKENS   max generated tokens     (default 64)
#   FALCON_FLOOR_TIMEOUT  wall-clock limit seconds (default 300)
#   FALCON_FLOOR_KEEP=1   keep the throwaway dir and print it
#
# Output ends with key=value lines (floor_*) so a ledger or CI
# step can record them without parsing prose. Exit 0 only when
# the run produced real text and timing; anything else is an
# honest failure with the captured stderr shown.

set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
BIN="${1:-$REPO_ROOT/target/release/falcon}"
MODEL="${2:-$HOME/.local/share/falcon/models/qwen2.5-0.5b-instruct-q4_k_m.gguf}"
MEM_MB="${FALCON_FLOOR_MEM_MB:-3584}"
CORES="${FALCON_FLOOR_CORES:-2}"
CONTEXT="${FALCON_FLOOR_CONTEXT:-2048}"
TOKENS="${FALCON_FLOOR_TOKENS:-64}"
TIMEOUT_SECS="${FALCON_FLOOR_TIMEOUT:-300}"

fail() {
    echo "floor-tier: FAIL: $1"
    echo "floor_result=fail"
    echo "floor_reason=$1"
    exit 1
}

[ -x "$BIN" ] || fail "falcon binary not built or not executable: $BIN"
[ -f "$MODEL" ] || fail "model file not found (no download is attempted): $MODEL"
command -v timeout >/dev/null 2>&1 || fail "timeout(1) is required"

WORK="$(mktemp -d "${TMPDIR:-/tmp}/falcon-floor.XXXXXX")" || fail "mktemp failed"
cleanup() {
    if [ "${FALCON_FLOOR_KEEP:-0}" = "1" ]; then
        echo "floor-tier: throwaway dir kept at $WORK"
    else
        rm -rf "$WORK"
    fi
}
trap cleanup EXIT

mkdir -p "$WORK/data" "$WORK/home"
cat > "$WORK/config.toml" <<EOF
data_dir = "$WORK/data"
EOF
# Redirect every state path into the throwaway dir. The env
# var wins in current builds, but older binaries ignore it and
# write run history under ~/.local/share/falcon directly
# (proven the hard way: one floor record landed in live
# history from the 2026-12-11 binary). A throwaway HOME and
# XDG dirs catch those paths too. The model path was resolved
# above, before HOME changes, and stays read-only.
export FALCON_DATA_DIR="$WORK/data"
export HOME="$WORK/home"
export XDG_DATA_HOME="$WORK/home/.local/share"
export XDG_CONFIG_HOME="$WORK/home/.config"

# --- Pick the limit wrapper, and label it honestly. ---
WRAPPER=()
MODE=""
MEM_ENFORCED="no"
CPU_ENFORCED="no"
TASKSET=()
if command -v taskset >/dev/null 2>&1; then
    LAST_CORE=$((CORES - 1))
    if taskset -c "0-$LAST_CORE" true 2>/dev/null; then
        TASKSET=(taskset -c "0-$LAST_CORE")
    fi
fi
CPU_QUOTA=$((CORES * 100))
if command -v systemd-run >/dev/null 2>&1 \
    && systemd-run --user --scope -q \
        -p "MemoryMax=${MEM_MB}M" -p "CPUQuota=${CPU_QUOTA}%" \
        -- true 2>/dev/null; then
    WRAPPER=(systemd-run --user --scope -q
        -p "MemoryMax=${MEM_MB}M" -p "CPUQuota=${CPU_QUOTA}%" --)
    MODE="systemd-run user scope (cgroup MemoryMax=${MEM_MB}M CPUQuota=${CPU_QUOTA}%)"
    MEM_ENFORCED="yes (cgroup MemoryMax)"
    CPU_ENFORCED="yes (cgroup CPUQuota)"
    [ "${#TASKSET[@]}" -gt 0 ] && MODE="$MODE + taskset 0-$((CORES - 1))"
elif [ "${#TASKSET[@]}" -gt 0 ]; then
    MODE="fallback: taskset 0-$((CORES - 1)) (no user systemd bus; memory measured, not cgroup-enforced)"
    CPU_ENFORCED="yes (taskset pinning)"
    if command -v prlimit >/dev/null 2>&1; then
        WRAPPER=(prlimit "--as=$((MEM_MB * 1024 * 1024))" --)
        MODE="$MODE + prlimit --as=${MEM_MB}M virtual-memory guard (not an RSS cap)"
    fi
else
    MODE="fallback: thread flags only (no systemd-run, no taskset; nothing enforced)"
fi

MODEL_BYTES="$(stat -c %s "$MODEL" 2>/dev/null || echo 0)"
echo "floor-tier: binary $BIN ($("$BIN" --version 2>/dev/null || echo unknown))"
echo "floor-tier: model $MODEL ($MODEL_BYTES bytes, read-only)"
echo "floor-tier: limits: $MODE"
echo "floor-tier: context=$CONTEXT max_tokens=$TOKENS threads=$CORES timeout=${TIMEOUT_SECS}s"
echo "floor-tier: host: $(nproc 2>/dev/null || echo '?') cores, $(awk '/MemTotal/{print $2}' /proc/meminfo 2>/dev/null || echo '?') KiB RAM (proxy host, caps above are the floor stand-in)"

# --- Run, sampling peak RSS (VmHWM) of our falcon process. ---
# Our process is identified by the throwaway config path in its
# command line, so a falcon server running elsewhere on the
# host is never sampled.
OUT="$WORK/stdout.txt"
ERR="$WORK/stderr.txt"
START_NS="$(date +%s%N)"
timeout --signal=TERM --kill-after=10 "$TIMEOUT_SECS" \
    "${WRAPPER[@]}" "${TASKSET[@]}" \
    "$BIN" --config "$WORK/config.toml" run \
    --model "$MODEL" \
    --prompt "The capital of France is" \
    --max-tokens "$TOKENS" \
    --context "$CONTEXT" \
    --threads "$CORES" \
    --batch-threads "$CORES" \
    --gpu-layers 0 \
    --temperature 0 --top-k 0 --top-p 1 --repeat-penalty 1 \
    --timing >"$OUT" 2>"$ERR" &
RUN_PID=$!

RSS_PEAK_KIB=0
while kill -0 "$RUN_PID" 2>/dev/null; do
    for pid in $(pgrep -f "$WORK/config.toml" 2>/dev/null); do
        hwm="$(awk '/^VmHWM:/{print $2}' "/proc/$pid/status" 2>/dev/null)"
        if [ -n "${hwm:-}" ] && [ "$hwm" -gt "$RSS_PEAK_KIB" ] 2>/dev/null; then
            RSS_PEAK_KIB="$hwm"
        fi
    done
    sleep 0.1
done
wait "$RUN_PID"
EXIT_CODE=$?
END_NS="$(date +%s%N)"
WALL_MS=$(( (END_NS - START_NS) / 1000000 ))

TEXT="$(head -c 200 "$OUT" | tr '\n' ' ')"
# Timing lines come from the --timing block at the end of
# stderr. Anchor on a duration value and take the last match,
# so backend log lines that mention load are not mistaken
# for the measured load time.
LOAD_TIME="$(grep -E '^[[:space:]]+load:[[:space:]]+[0-9]' "$ERR" | tail -1 | sed 's/.*load:[[:space:]]*//')"
TOK_S="$(grep -E '^[[:space:]]+tokens/s:[[:space:]]+[0-9]' "$ERR" | tail -1 | sed 's/.*tokens\/s:[[:space:]]*//')"
TTFT="$(grep -E 'time to first token:[[:space:]]+[0-9]' "$ERR" | tail -1 | sed 's/.*token:[[:space:]]*//')"

echo "floor-tier: exit=$EXIT_CODE wall=${WALL_MS}ms rss_peak=${RSS_PEAK_KIB}KiB load=${LOAD_TIME:-unknown} ttft=${TTFT:-unknown} tokens/s=${TOK_S:-unknown}"
echo "floor-tier: text: $TEXT"

if [ "$EXIT_CODE" -ne 0 ]; then
    echo "floor-tier: stderr tail:"
    tail -n 20 "$ERR"
    fail "falcon run exited $EXIT_CODE under floor limits ($MODE)"
fi
[ -n "$(tr -d '[:space:]' <"$OUT")" ] || fail "falcon produced no text under floor limits"
if [ -z "$TOK_S" ] || [ "$TOK_S" = "n/a" ]; then
    fail "no tokens/s timing reported"
fi
[ "$RSS_PEAK_KIB" -gt 0 ] || fail "could not sample RSS peak"

echo "floor_result=pass"
echo "floor_mode=$MODE"
echo "floor_memory_enforced=$MEM_ENFORCED"
echo "floor_cpu_enforced=$CPU_ENFORCED"
echo "floor_mem_cap_mib=$MEM_MB"
echo "floor_cores=$CORES"
echo "floor_context_tokens=$CONTEXT"
echo "floor_max_tokens=$TOKENS"
echo "floor_model_bytes=$MODEL_BYTES"
echo "floor_rss_peak_kib=$RSS_PEAK_KIB"
echo "floor_wall_ms=$WALL_MS"
echo "floor_load_time=${LOAD_TIME:-unknown}"
echo "floor_ttft=${TTFT:-unknown}"
echo "floor_tokens_per_sec=$TOK_S"
echo "floor-tier: PASS"
