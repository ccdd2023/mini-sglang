#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$SCRIPT_DIR/_docker_common.sh"

MODE="serve"   # serve | shell
HARD=0
NUKE=0
CONFIG=""
DETACH=0
CONTAINER_NAME="minisgl-server"

usage() {
  cat <<EOF
Usage:
  ./scripts/run_server.sh [options]

Start the minisgl inference server inside a Docker container.

Config presets (matches bench_kvflow.py CONFIGS):
  --config baseline      CPU_BACKUP_TOKENS=0, MEMORY_RATIO=0.75
  --config hicache       CPU_BACKUP_TOKENS=8192, DISABLE_PREFETCH=1, MEMORY_RATIO=0.75
  --config kvflow-gpu    CPU_BACKUP_TOKENS=0, MEMORY_RATIO=0.75
  --config kvflow        CPU_BACKUP_TOKENS=8192, MEMORY_RATIO=0.75

Options:
  --shell                Drop into bash instead of starting the server
  --detach               Run in background, print container name and exit
  --name NAME            Container name (default: minisgl-server)
  --memory-ratio N       GPU memory fraction for KV cache (default: 0.75)
  --cpu-backup-tokens N  CPU backup token budget (default: 0)
  --disable-prefetch     Disable CPU→GPU prefetch
  --model MODEL          Model path (default: Qwen/Qwen3-0.6B)
  --port PORT            Server port (default: 1919)
  --hard                 Remove venv + local caches
  --nuke                 --hard + clear HF cache
  --help, -h             Show this help

Priority: CLI args > --config preset > env vars > defaults

Examples:
  ./scripts/run_server.sh --config kvflow --model Qwen/Qwen3-1.7B
  ./scripts/run_server.sh --config baseline
  ./scripts/run_server.sh --memory-ratio 0.55 --cpu-backup-tokens 8192
  MEMORY_RATIO=0.55 ./scripts/run_server.sh
EOF
}

# ── Parse args ────────────────────────────────────────────────────
# We need to handle --config VALUE and --memory-ratio VALUE style args
CLI_MEMORY_RATIO=""
CLI_CPU_BACKUP_TOKENS=""
CLI_DISABLE_PREFETCH=""
CLI_MODEL=""
CLI_PORT=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --shell)           MODE="shell"; shift ;;
    --detach|-d)       DETACH=1; shift ;;
    --name)
      CONTAINER_NAME="${2:?'--name requires a value'}"
      shift 2 ;;
    --hard)            HARD=1; shift ;;
    --nuke)            NUKE=1; HARD=1; shift ;;
    --help|-h)         usage; exit 0 ;;
    --config)
      CONFIG="${2:?'--config requires a value (baseline|hicache|kvflow-gpu|kvflow)'}"
      shift 2 ;;
    --memory-ratio)
      CLI_MEMORY_RATIO="${2:?'--memory-ratio requires a value'}"
      shift 2 ;;
    --cpu-backup-tokens)
      CLI_CPU_BACKUP_TOKENS="${2:?'--cpu-backup-tokens requires a value'}"
      shift 2 ;;
    --disable-prefetch)
      CLI_DISABLE_PREFETCH="1"; shift ;;
    --model)
      CLI_MODEL="${2:?'--model requires a value'}"
      shift 2 ;;
    --port)
      CLI_PORT="${2:?'--port requires a value'}"
      shift 2 ;;
    *) echo "Unknown arg: $1"; usage; exit 1 ;;
  esac
done

# ── Apply config preset (overrides env vars) ─────────────────────
case "$CONFIG" in
  baseline)
    CPU_BACKUP_TOKENS=0
    DISABLE_PREFETCH=0
    MEMORY_RATIO=0.75
    ;;
  hicache)
    CPU_BACKUP_TOKENS=8192
    DISABLE_PREFETCH=1
    MEMORY_RATIO=0.75
    ;;
  kvflow-gpu)
    CPU_BACKUP_TOKENS=0
    DISABLE_PREFETCH=0
    MEMORY_RATIO=0.75
    ;;
  kvflow)
    CPU_BACKUP_TOKENS=8192
    DISABLE_PREFETCH=0
    MEMORY_RATIO=0.75
    ;;
  "")
    ;; # no preset, keep env/defaults
  *)
    echo "Unknown config: $CONFIG (valid: baseline, hicache, kvflow-gpu, kvflow)"
    exit 1
    ;;
esac

# ── CLI overrides (highest priority) ─────────────────────────────
[[ -n "$CLI_MEMORY_RATIO" ]]      && MEMORY_RATIO="$CLI_MEMORY_RATIO"
[[ -n "$CLI_CPU_BACKUP_TOKENS" ]] && CPU_BACKUP_TOKENS="$CLI_CPU_BACKUP_TOKENS"
[[ -n "$CLI_DISABLE_PREFETCH" ]]  && DISABLE_PREFETCH="$CLI_DISABLE_PREFETCH"
[[ -n "$CLI_MODEL" ]]             && MODEL="$CLI_MODEL"
[[ -n "$CLI_PORT" ]]              && PORT="$CLI_PORT"

# ── Pre-launch ────────────────────────────────────────────────────
handle_hard_nuke "$HARD" "$NUKE"
kill_port_container "$PORT"
kill_stale_gpu

# ── Info ──────────────────────────────────────────────────────────
echo "[run] IMAGE=$IMAGE  MODE=$MODE"
echo "[run] REPO=$REPO"
echo "[run] MODEL=$MODEL  PORT=$PORT  MEMORY_RATIO=$MEMORY_RATIO"
echo "[run] CPU_BACKUP_TOKENS=$CPU_BACKUP_TOKENS  DISABLE_PREFETCH=$DISABLE_PREFETCH"
[[ -n "$CONFIG" ]] && echo "[run] CONFIG=$CONFIG"

# ── Build docker flags ────────────────────────────────────────────
EXPOSE_PORT=1
read -ra DOCKER_RUN_FLAGS <<< "$(docker_common_flags)"

# ── Build entrypoint script ──────────────────────────────────────
# Write to a temp file in repo cache (mounted into container) so both
# foreground (heredoc) and detach (-d) modes use the same logic.
ENTRYPOINT_SCRIPT="$REPO/.cache/_server_entrypoint.sh"
cat > "$ENTRYPOINT_SCRIPT" <<ENTRY
$(setup_venv_snippet)

echo "[serve] starting minisgl server..."
PREFETCH_FLAG=""
if [[ "${DISABLE_PREFETCH}" == "1" ]]; then
  PREFETCH_FLAG="--disable-prefetch"
fi
python -m minisgl \\
  --model-path "${MODEL}" \\
  --host 0.0.0.0 --port "${PORT}" \\
  --memory-ratio "${MEMORY_RATIO}" \\
  --cuda-graph-max-bs "${CUDA_GRAPH_MAX_BS}" \\
  --cpu-backup-tokens "${CPU_BACKUP_TOKENS}" \\
  \$PREFETCH_FLAG \\
  --dtype float16
ENTRY
chmod +x "$ENTRYPOINT_SCRIPT"

# ── Run ───────────────────────────────────────────────────────────
if [[ "$MODE" == "shell" ]]; then
  docker run "${DOCKER_RUN_FLAGS[@]}" \
    "${IMAGE}" \
    bash -s <<OUTER
$(setup_venv_snippet)
echo "[shell] dropping into bash..."
exec bash
OUTER

elif [[ "$DETACH" -eq 1 ]]; then
  # Remove old container with same name if exists
  docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
  docker run -d --name "$CONTAINER_NAME" "${DOCKER_RUN_FLAGS[@]}" \
    "${IMAGE}" \
    bash /workspace/mini-sglang/.cache/_server_entrypoint.sh
  echo "[detach] container=$CONTAINER_NAME"
  echo "[detach] logs: docker logs -f $CONTAINER_NAME"

else
  docker run "${DOCKER_RUN_FLAGS[@]}" \
    "${IMAGE}" \
    bash /workspace/mini-sglang/.cache/_server_entrypoint.sh
fi
