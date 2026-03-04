#!/usr/bin/env bash
# Shared functions for run_server.sh and run_test.sh — source this file, don't run it.
# Usage: source "$(dirname "$0")/_docker_common.sh"

# ── Defaults ──────────────────────────────────────────────────────
IMAGE="${IMAGE:-minisgl:dev}"
REPO="${REPO:-$HOME/Workspaces/mini-sglang}"
PORT="${PORT:-1919}"
MODEL="${MODEL:-Qwen/Qwen3-0.6B}"
MEMORY_RATIO="${MEMORY_RATIO:-0.75}"
CUDA_GRAPH_MAX_BS="${CUDA_GRAPH_MAX_BS:-0}"
CPU_BACKUP_TOKENS="${CPU_BACKUP_TOKENS:-0}"
DISABLE_PREFETCH="${DISABLE_PREFETCH:-0}"
UIDGID="$(id -u):$(id -g)"
TORCH_CU_INDEX="https://download.pytorch.org/whl/cu128"

# ── docker_common_flags ───────────────────────────────────────────
# Returns an array of common docker run flags.
# Caller must set: IMAGE, UIDGID, REPO, PORT, MODEL, MEMORY_RATIO,
#   CUDA_GRAPH_MAX_BS, CPU_BACKUP_TOKENS, DISABLE_PREFETCH, TORCH_CU_INDEX
# Optional: EXPOSE_PORT (1=yes, 0=no, default 1)
docker_common_flags() {
  local expose="${EXPOSE_PORT:-1}"

  local flags=(
    --rm
    --runtime=nvidia --gpus all
    --user "$UIDGID"
    --shm-size=1g
    -v "${REPO}:/workspace/mini-sglang"
    -e "MODEL=${MODEL}"
    -e "PORT=${PORT}"
    -e "MEMORY_RATIO=${MEMORY_RATIO}"
    -e "CUDA_GRAPH_MAX_BS=${CUDA_GRAPH_MAX_BS}"
    -e "CPU_BACKUP_TOKENS=${CPU_BACKUP_TOKENS}"
    -e "DISABLE_PREFETCH=${DISABLE_PREFETCH}"
    -e "TORCH_CU_INDEX=${TORCH_CU_INDEX}"
    -e "LOG_LEVEL=${LOG_LEVEL:-INFO}"
    -e "DISABLE_OVERLAP_SCHEDULING=${DISABLE_OVERLAP_SCHEDULING:-0}"
  )

  if [[ "$expose" -eq 1 ]]; then
    flags+=( -p "${PORT}:${PORT}" )
  fi

  # TTY detection
  if [[ -t 0 ]]; then
    flags+=( -it )
  else
    flags+=( -i )
  fi

  echo "${flags[@]}"
}

# ── setup_venv_snippet ────────────────────────────────────────────
# Returns a shell snippet to run inside the container that creates
# the venv and installs dependencies.
setup_venv_snippet() {
  cat <<'VENV_SNIPPET'
set -euo pipefail
cd /workspace/mini-sglang

export HOME=/workspace/mini-sglang
export XDG_CACHE_HOME=/workspace/mini-sglang/.cache
export HF_HOME=/workspace/mini-sglang/.cache/huggingface
export TORCH_HOME=/workspace/mini-sglang/.cache/torch
export TRITON_CACHE_DIR=/workspace/mini-sglang/.cache/triton
export UV_CACHE_DIR=/workspace/mini-sglang/.cache/uv
export TVM_FFI_CACHE_DIR=/workspace/mini-sglang/.cache/tvm-ffi
export FLASHINFER_WORKSPACE_BASE=/workspace/mini-sglang/.cache/flashinfer

# Prevent stale egg-info issues
rm -rf python/*.egg-info python/minisgl.egg-info *.egg-info 2>/dev/null || true

if [ ! -f .venv/bin/activate ]; then
  echo "[init] creating venv..."
  uv venv --python=3.12
fi
source .venv/bin/activate

echo "[init] installing torch (cu128)..."
uv pip install --index-url "${TORCH_CU_INDEX}" torch

echo "[init] installing minisgl + deps..."
uv pip install -e ".[dev]" \
  --extra-index-url "${TORCH_CU_INDEX}" \
  --index-strategy unsafe-best-match

echo "[init] re-pinning torch (cu128)..."
uv pip install --index-url "${TORCH_CU_INDEX}" torch

echo "[sanity] torch cuda check..."
python -c "import torch; print(f'torch {torch.__version__}  cuda {torch.version.cuda}  available={torch.cuda.is_available()}')"
VENV_SNIPPET
}

# ── handle_hard_nuke ──────────────────────────────────────────────
# Usage: handle_hard_nuke $HARD $NUKE
handle_hard_nuke() {
  local hard="${1:-0}"
  local nuke="${2:-0}"

  if [[ ! -d "$REPO" ]]; then
    echo "ERROR: REPO not found: $REPO"
    exit 1
  fi

  CACHE_DIR="$REPO/.cache"
  mkdir -p "$CACHE_DIR"/{huggingface,torch,triton,uv,tvm-ffi,flashinfer}

  # Fix root-owned JIT cache dirs that cause deadlocks when container runs as non-root
  local root_dirs
  root_dirs=$(find "$CACHE_DIR/tvm-ffi" -maxdepth 1 -user root -type d 2>/dev/null || true)
  if [[ -n "$root_dirs" ]]; then
    echo "[fix] removing root-owned TVM JIT cache dirs (prevents lock deadlock)..."
    docker run --rm -v "$CACHE_DIR/tvm-ffi:/cache" alpine sh -c \
      'find /cache -maxdepth 1 -type d ! -path /cache -exec rm -rf {} +' 2>/dev/null || true
  fi

  if [[ "$hard" -eq 1 ]]; then
    echo "[hard] removing venv + caches..."
    sudo rm -rf "$REPO/.venv" || true
    rm -rf "$CACHE_DIR"/{uv,torch,triton}/* 2>/dev/null || true
  fi

  if [[ "$nuke" -eq 1 ]]; then
    echo "[nuke] clearing HF cache..."
    rm -rf "$CACHE_DIR/huggingface"/* 2>/dev/null || true
  fi
}

# ── kill_port_container ───────────────────────────────────────────
# Kill any existing container on the given port.
kill_port_container() {
  local port="${1:-$PORT}"
  local existing
  existing=$(docker ps -q --filter "publish=${port}" 2>/dev/null || true)
  if [[ -n "$existing" ]]; then
    echo "[cleanup] stopping container on port $port: $existing"
    docker rm -f $existing >/dev/null 2>&1 || true
  fi
}

# ── kill_stale_gpu ────────────────────────────────────────────────
# Kill stale GPU compute processes (skip display server).
kill_stale_gpu() {
  local stale_pids
  stale_pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null || true)
  if [[ -n "$stale_pids" ]]; then
    echo "[cleanup] killing stale GPU processes: $stale_pids"
    for pid in $stale_pids; do
      kill -9 "$pid" 2>/dev/null || true
    done
    sleep 1
  fi
}
