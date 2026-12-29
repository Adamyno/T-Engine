#!/usr/bin/env bash
# Start Muse Glimmer OpenAI HTTP server (libqglimmer.so) on Turing (sm_75).
# Usage:
#   TENGINE_MUSE_MODEL=/path/to/Muse-Glimmer-INT4 ./tools/tengine/start_muse_http_sm75.sh [PORT]
# Environment overrides:
#   TENGINE_MUSE_BUILD (build dir), TENGINE_MUSE_PYTHON (venv python), CUDA_VISIBLE_DEVICES (default 0,1),
#   GLIMMER_SLOTS (default 4), GLIMMER_DRAFTER ("off" for non-DFlash2), VISION (default 0; pass 1 + install Pillow for vision).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PORT="${1:-${PORT:-18097}}"
MODEL="${TENGINE_MUSE_MODEL:-}"
BDIR="${TENGINE_MUSE_BUILD:-$REPO/build/glimmer_sm75}"
SO="${TENGINE_MUSE_SO:-$BDIR/libqglimmer.so}"
PY="${TENGINE_MUSE_PYTHON:-${PYTHON:-python3}}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"

if [[ -z "$MODEL" ]]; then
  echo "Set TENGINE_MUSE_MODEL to your Muse Glimmer INT4 checkpoint directory." >&2
  exit 2
fi
if [[ ! -f "$SO" ]]; then
  echo "Missing library: $SO — build first with tools/tengine/build_glimmer_sm75.py" >&2
  exit 2
fi

mkdir -p "$BDIR/tmp" "$BDIR/logs" "$BDIR/cache"
export XDG_CACHE_HOME="$BDIR/cache"
NCORE="${TENGINE_NOCORE_SO:-$BDIR/nocore.so}"
if [[ ! -f "$NCORE" ]]; then
  NCORE="$BDIR/nocore.so"
  cc -shared -fPIC -O2 -o "$NCORE" "$REPO/tools/tengine/nocore.c"
fi

CVD="${CUDA_VISIBLE_DEVICES:-0,1}"
IFS=',' read -ra GPUS <<< "$CVD"
NDEV=${#GPUS[@]}
DEVS="0"
if [[ "$NDEV" -gt 1 ]]; then
  DEVS="$(seq -s, 0 $((NDEV - 1)))"
fi

cd "$REPO"
export CUDA_VISIBLE_DEVICES="$CVD"
export LD_PRELOAD="$NCORE${LD_PRELOAD:+:$LD_PRELOAD}"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export TMPDIR="$BDIR/tmp"
export PYTHONDONTWRITEBYTECODE=1
export GLIMMER_SLOTS="${GLIMMER_SLOTS:-4}"

PR=()
if [[ -x /usr/bin/prlimit ]]; then
  PR=(/usr/bin/prlimit --core=0:0)
fi

# Bind localhost only: server/app.py has no API-key auth.
exec "${PR[@]}" "$PY" -u server/app.py \
  --model "$MODEL" --engine-lib "$SO" \
  --vision "${VISION:-0}" --host 127.0.0.1 --port "$PORT" --devices "$DEVS" --max-ctx "${TENGINE_MUSE_MAX_CTX:-32768}" --metrics-port 0 \
  --log-file "$BDIR/logs/http_muse.log" --stats-file "$BDIR/logs/http_muse_stats.json"
