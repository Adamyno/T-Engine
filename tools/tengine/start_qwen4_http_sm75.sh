#!/usr/bin/env bash
# Start T-Engine Qwen4 OpenAI HTTP server (libqflash_q35_sm75.so) on Turing (sm_75).
# Usage:
#   TENGINE_QWEN4_MODEL=/path/to/QEngine-Qwen4-KF4 TENGINE_QWEN4_BUILD=/path/to/build ./tools/tengine/start_qwen4_http_sm75.sh [PORT]
# Environment overrides: TENGINE_QWEN4_PYTHON (python with fastapi/uvicorn/tokenizers==0.22.2), CUDA_VISIBLE_DEVICES (default 0,1), FLASH_PFB, FLASH_DN_CHUNK, TENGINE_HTTP_CTX.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PORT="${1:-${PORT:-18095}}"
MODEL="${TENGINE_QWEN4_MODEL:-}"
BDIR="${TENGINE_QWEN4_BUILD:-$REPO/build/qwen4_sm75}"
SO="${TENGINE_QWEN4_SO:-$BDIR/libqflash_q35_sm75.so}"
PY="${TENGINE_QWEN4_PYTHON:-${PYTHON:-python3}}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"

if [[ -z "$MODEL" ]]; then
  echo "Set TENGINE_QWEN4_MODEL to your Qwen4 QEngine checkpoint directory." >&2
  exit 2
fi
if [[ ! -f "$SO" ]]; then
  echo "Missing library: $SO — build first with tools/tengine/build_qwen4_sm75.py" >&2
  exit 2
fi

mkdir -p "$BDIR/tmp" "$BDIR/logs" "$BDIR/cache"
export XDG_CACHE_HOME="$BDIR/cache"
if [[ ! -f "$BDIR/nocore.so" ]]; then
  cc -shared -fPIC -O2 -o "$BDIR/nocore.so" "$REPO/tools/tengine/nocore.c"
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
export QE_LIB="$SO"
export LD_PRELOAD="$BDIR/nocore.so${LD_PRELOAD:+:$LD_PRELOAD}"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export TMPDIR="$BDIR/tmp"
export PYTHONDONTWRITEBYTECODE=1
export FLASH_PAR="${FLASH_PAR:-tp}"
export FLASH_PFB="${FLASH_PFB:-1}"
export FLASH_DN_CHUNK="${FLASH_DN_CHUNK:-0}"
export QE_SM75_W4M1="${QE_SM75_W4M1:-1}"

PR=()
if [[ -x /usr/bin/prlimit ]]; then
  PR=(/usr/bin/prlimit --core=0:0)
fi

exec "${PR[@]}" "$PY" server/app.py \
  --host 127.0.0.1 --port "$PORT" --metrics-port 0 \
  --model "$MODEL" --engine-lib "$SO" \
  --devices "$DEVS" --max-ctx "${TENGINE_HTTP_CTX:-32768}" --mtp-k "${TENGINE_HTTP_MTP_K:-4}" \
  --vision "${VISION:-0}" --replicas 1 \
  --log-file "$BDIR/logs/http_qwen4.log" --stats-file "$BDIR/logs/http_qwen4_stats.json"
