#!/usr/bin/env bash
set -euo pipefail

LOCK_FILE="/tmp/scoria-measure.lock"
TRIALS=3
MAX_LOAD1="2.5"
MIN_AVAIL_MB=8192
MAX_GPU_BUSY=15
OUT_JSONL=""
STOP_COMFY=0
KILL_STRAYS=0
FORCE=0

usage() {
    cat << 'EOF'
Usage: scripts/measure.sh [options] -- <command...>

Options:
  --trials N          Number of timed runs (default: 3)
  --max-load1 F       Refuse above 1-minute load average F (default: 2.5)
  --min-avail-mb N    Refuse below N MiB MemAvailable (default: 8192)
  --max-gpu-busy N    Refuse above N% DRM gpu_busy_percent (default: 15)
  --out PATH          Append JSON summary line to PATH
  --stop-comfy        Gracefully stop ComfyUI python process if running
  --kill-strays       Terminate stray scoria processes before measuring
  --force             Warn instead of refusing on failed quiet checks
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --trials) TRIALS="$2"; shift 2 ;;
        --max-load1) MAX_LOAD1="$2"; shift 2 ;;
        --min-avail-mb) MIN_AVAIL_MB="$2"; shift 2 ;;
        --max-gpu-busy) MAX_GPU_BUSY="$2"; shift 2 ;;
        --out) OUT_JSONL="$2"; shift 2 ;;
        --stop-comfy) STOP_COMFY=1; shift ;;
        --kill-strays) KILL_STRAYS=1; shift ;;
        --force) FORCE=1; shift ;;
        -h|--help) usage; exit 0 ;;
        --) shift; break ;;
        *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

if [[ $# -eq 0 ]]; then
    echo "missing command after --" >&2
    usage >&2
    exit 2
fi

exec 9>"$LOCK_FILE"
if ! flock -n 9; then
    echo "[measure] refused: another measurement holds $LOCK_FILE" >&2
    exit 2
fi
echo "$$" >&9

if [[ "$STOP_COMFY" -eq 1 ]]; then
    pkill -TERM -f 'ComfyUI|comfyui|main\.py.*--listen' 2>/dev/null || true
    sleep 1
fi

if [[ "$KILL_STRAYS" -eq 1 ]]; then
    # Match the process *name*, not the command line: `pgrep -f` also matches the shell
# that invokes this script (its command line contains the binary path), which made the
# stray check refuse every run and `--kill-strays` SIGTERM its own parent.
pkill -TERM -x scoria 2>/dev/null || true
    sleep 1
fi

read -r load1 load5 _ < /proc/loadavg
avail_kb=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
swap_total_kb=$(awk '/^SwapTotal:/ {print $2}' /proc/meminfo)
swap_free_kb=$(awk '/^SwapFree:/ {print $2}' /proc/meminfo)
avail_mb=$((avail_kb / 1024))
swap_used_mb=$(((swap_total_kb - swap_free_kb) / 1024))

gpu_busy=0
for f in /sys/class/drm/card*/device/gpu_busy_percent; do
    if [[ -r "$f" ]]; then
        val=$(cat "$f" 2>/dev/null || echo 0)
        if [[ "$val" =~ ^[0-9]+$ ]] && [[ "$val" -gt "$gpu_busy" ]]; then
            gpu_busy="$val"
        fi
    fi
done

stray_pids=$(pgrep -x scoria || true)

fail_msg=""
if python3 -c "import sys; sys.exit(0 if float('$load1') <= float('$MAX_LOAD1') else 1)" ; then
    :
else
    fail_msg+=" load1=$load1 > $MAX_LOAD1;"
fi
if [[ "$avail_mb" -lt "$MIN_AVAIL_MB" ]]; then
    fail_msg+=" avail_mb=$avail_mb < $MIN_AVAIL_MB;"
fi
if [[ "$gpu_busy" -gt "$MAX_GPU_BUSY" ]]; then
    fail_msg+=" gpu_busy=${gpu_busy}% > ${MAX_GPU_BUSY}%;"
fi
if [[ -n "$stray_pids" ]]; then
    fail_msg+=" stray_scoria_pids=$(echo "$stray_pids" | tr '\n' ',');"
fi

if [[ -n "$fail_msg" ]]; then
    if [[ "$FORCE" -eq 1 ]]; then
        echo "[measure] warning (--force):$fail_msg" >&2
    else
        echo "[measure] refused (machine not quiet):$fail_msg" >&2
        exit 2
    fi
fi

pswpin_before=$(awk '/^pswpin / {print $2}' /proc/vmstat)
pswpout_before=$(awk '/^pswpout / {print $2}' /proc/vmstat)

times_ms=()
for ((t = 1; t <= TRIALS; ++t)); do
    t0=$(date +%s%N)
    "$@"
    t1=$(date +%s%N)
    ms=$(python3 -c "print(f'{($t1 - $t0) / 1e6:.3f}')")
    times_ms+=("$ms")
    echo "[measure] trial $t/$TRIALS: ${ms} ms" >&2
done

pswpin_after=$(awk '/^pswpin / {print $2}' /proc/vmstat)
pswpout_after=$(awk '/^pswpout / {print $2}' /proc/vmstat)
read -r load1_after load5_after _ < /proc/loadavg

summary=$(python3 - "$TRIALS" "$load1" "$load5" "$load1_after" "$avail_mb" "$swap_used_mb" "$gpu_busy" "$((pswpin_after - pswpin_before))" "$((pswpout_after - pswpout_before))" "$*" "${times_ms[@]}" << 'PYEOF'
import json, statistics, sys
trials = int(sys.argv[1])
load1_pre, load5_pre, load1_post = float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
avail_mb, swap_used_mb, gpu_busy = int(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7])
pswpin_delta, pswpout_delta = int(sys.argv[8]), int(sys.argv[9])
cmd = sys.argv[10]
ms = [float(x) for x in sys.argv[11:]]
row = {
    "cmd": cmd,
    "trials": trials,
    "min_ms": round(min(ms), 3),
    "median_ms": round(statistics.median(ms), 3),
    "trials_ms": ms,
    "load1_pre": load1_pre,
    "load5_pre": load5_pre,
    "load1_post": load1_post,
    "mem_avail_mb": avail_mb,
    "swap_used_mb": swap_used_mb,
    "gpu_busy_pct_pre": gpu_busy,
    "pswpin_delta": pswpin_delta,
    "pswpout_delta": pswpout_delta,
}
print(json.dumps(row))
PYEOF
)

echo "$summary"
if [[ -n "$OUT_JSONL" ]]; then
    mkdir -p "$(dirname "$OUT_JSONL")"
    echo "$summary" >> "$OUT_JSONL"
fi
