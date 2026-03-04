#!/usr/bin/env bash
set -euo pipefail

# Non-blocking benchmark runner with subcommands: start, status, logs, stop.
# Runs bench_kvflow.py across 4 configs, tracks progress in status.json.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
source "$SCRIPT_DIR/_docker_common.sh"

RESULTS_DIR="$PROJECT_DIR/benchmark_results"
STATUS_FILE="$RESULTS_DIR/status.json"
LOG_FILE="$RESULTS_DIR/benchmark.log"

CONTAINER_NAME="minisgl-bench"
BENCH_CONTAINER_NAME="minisgl-bench-client"
HEALTH_TIMEOUT=300
HEALTH_INTERVAL=5
SERVER_MEMORY_RATIO=""

ALL_CONFIGS=(baseline hicache kvflow-gpu kvflow)

# ── Status JSON helpers ──────────────────────────────────────────

# Initialize status.json with all configs as pending.
# Args: $1=model, $2=configs (comma-separated), $3=log_file
init_status() {
  local model="$1" configs_csv="$2" log_file="$3"
  python3 -c "
import json, datetime
configs = '${configs_csv}'.split(',')
data = {
    'started_at': datetime.datetime.now().isoformat(timespec='seconds'),
    'model': '${model}',
    'configs': configs,
    'current_config': None,
    'current_step': None,
    'steps': {c: {'status': 'pending'} for c in configs},
    'baseline_json': None,
    'pid': None,
    'log_file': '${log_file}'
}
with open('${STATUS_FILE}', 'w') as f:
    json.dump(data, f, indent=2)
"
}

# Update a specific field in status.json.
# Args: key=value pairs as arguments (supports dotted keys for nested: steps.baseline.status=done)
update_status() {
  python3 -c "
import json, sys, datetime

with open('${STATUS_FILE}') as f:
    data = json.load(f)

updates = dict(a.split('=', 1) for a in sys.argv[1:])

for key, val in updates.items():
    # Handle nested keys like steps.baseline.status
    parts = key.split('.')
    obj = data
    for p in parts[:-1]:
        if p not in obj:
            obj[p] = {}
        obj = obj[p]

    # Type coercion
    if val == 'None':
        val = None
    elif val.isdigit():
        val = int(val)

    obj[parts[-1]] = val

with open('${STATUS_FILE}', 'w') as f:
    json.dump(data, f, indent=2)
" "$@"
}

# ── Core benchmark functions ─────────────────────────────────────

cleanup_server() {
  echo "[cleanup] stopping containers..."
  docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
  docker rm -f "$BENCH_CONTAINER_NAME" >/dev/null 2>&1 || true
  local stale_pids
  stale_pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null || true)
  if [[ -n "$stale_pids" ]]; then
    echo "[cleanup] killing stale GPU processes: $stale_pids"
    for pid in $stale_pids; do
      kill -9 "$pid" 2>/dev/null || true
    done
  fi
  sleep 2
}

wait_for_server() {
  local host="$1" port="$2"
  local url="http://${host}:${port}/v1"
  local elapsed=0
  echo "[health] waiting for server at $url (timeout=${HEALTH_TIMEOUT}s)..."
  while [[ $elapsed -lt $HEALTH_TIMEOUT ]]; do
    if curl -sf "$url" >/dev/null 2>&1; then
      echo "[health] server ready (${elapsed}s)"
      return 0
    fi
    sleep "$HEALTH_INTERVAL"
    elapsed=$((elapsed + HEALTH_INTERVAL))
  done
  echo "[health] TIMEOUT after ${HEALTH_TIMEOUT}s — server not ready"
  echo "[health] container logs (last 30 lines):"
  docker logs --tail 30 "$CONTAINER_NAME" 2>&1 || true
  return 1
}

# Run benchmark for a single config. Updates status.json throughout.
# Args: $1=config, $2=model, $3=host, $4=port, rest=extra bench args
run_single_config() {
  local config="$1" model="$2" host="$3" port="$4"
  shift 4
  local extra_args=("$@")

  local start_ts
  start_ts=$(date -Iseconds 2>/dev/null || date +%Y-%m-%dT%H:%M:%S)

  update_status \
    "current_config=${config}" \
    "current_step=cleanup" \
    "steps.${config}.status=running" \
    "steps.${config}.started=${start_ts}" \
    "steps.${config}.step=cleanup"

  # 1. Clean up
  cleanup_server

  # 2. Start server
  update_status "current_step=server_start" "steps.${config}.step=server_start"
  local server_extra_args=()
  if [[ -n "$SERVER_MEMORY_RATIO" ]]; then
    server_extra_args+=(--memory-ratio "$SERVER_MEMORY_RATIO")
  fi
  echo "[start] ./scripts/run_server.sh --config $config --model $model --detach ${server_extra_args[*]:-}"
  "$SCRIPT_DIR/run_server.sh" \
    --config "$config" \
    --model "$model" \
    --port "$port" \
    --name "$CONTAINER_NAME" \
    --detach \
    "${server_extra_args[@]+"${server_extra_args[@]}"}"

  # 3. Health check
  update_status "current_step=health_check" "steps.${config}.step=health_check"
  if ! wait_for_server "$host" "$port"; then
    echo "[FAIL] Skipping config $config — server did not start"
    local fail_ts
    fail_ts=$(date -Iseconds 2>/dev/null || date +%Y-%m-%dT%H:%M:%S)
    update_status \
      "steps.${config}.status=failed" \
      "steps.${config}.finished=${fail_ts}" \
      "steps.${config}.error=server_timeout"
    cleanup_server
    return 1
  fi

  # 4. Run benchmark
  update_status "current_step=benchmark" "steps.${config}.step=benchmark"
  local bench_args="--config $config --host $host --port $port --model $model"

  # Read baseline_json from status.json
  local baseline_json
  baseline_json=$(python3 -c "
import json
with open('${STATUS_FILE}') as f:
    d = json.load(f)
print(d.get('baseline_json') or '')
")
  if [[ -n "$baseline_json" ]]; then
    bench_args+=" --baseline-json $baseline_json"
  fi

  # Append extra args
  for arg in "${extra_args[@]}"; do
    bench_args+=" $arg"
  done

  echo "[bench] python -m benchmark.workflow.bench_kvflow $bench_args"

  docker rm -f "$BENCH_CONTAINER_NAME" >/dev/null 2>&1 || true
  if ! docker run --rm -i \
    --name "$BENCH_CONTAINER_NAME" \
    --network host \
    --user "$UIDGID" \
    -v "${REPO}:/workspace/mini-sglang" \
    -e "HOME=/workspace/mini-sglang" \
    -e "HF_HOME=/workspace/mini-sglang/.cache/huggingface" \
    -e "UV_CACHE_DIR=/workspace/mini-sglang/.cache/uv" \
    "${IMAGE}" \
    bash -c "
      cd /workspace/mini-sglang
      source .venv/bin/activate
      uv pip install aiohttp 2>/dev/null
      python -m benchmark.workflow.bench_kvflow $bench_args
    "; then
    echo "[FAIL] Benchmark failed for config $config"
    echo "[FAIL] Server logs (last 30 lines):"
    docker logs --tail 30 "$CONTAINER_NAME" 2>&1 || true
    local fail_ts
    fail_ts=$(date -Iseconds 2>/dev/null || date +%Y-%m-%dT%H:%M:%S)
    update_status \
      "steps.${config}.status=failed" \
      "steps.${config}.finished=${fail_ts}" \
      "steps.${config}.error=benchmark_failed"
    cleanup_server
    return 1
  fi

  # 5. Collect result JSON
  update_status "current_step=collect" "steps.${config}.step=collect"
  local output_json
  output_json=$(ls -t "$REPO"/kvflow_bench_${config}_*.json 2>/dev/null | head -1)
  if [[ -n "$output_json" ]]; then
    cp "$output_json" "$RESULTS_DIR/"
    local basename_json
    basename_json=$(basename "$output_json")
    echo "[result] saved $RESULTS_DIR/$basename_json"

    update_status "steps.${config}.result_json=${basename_json}"

    if [[ "$config" == "baseline" ]]; then
      update_status "baseline_json=${basename_json}"
    fi
  fi

  # 6. Cleanup
  cleanup_server

  local end_ts
  end_ts=$(date -Iseconds 2>/dev/null || date +%Y-%m-%dT%H:%M:%S)
  update_status \
    "steps.${config}.status=done" \
    "steps.${config}.finished=${end_ts}" \
    "steps.${config}.step=done"

  echo ""
}

# Run all configs sequentially.
# Args: $1=model, $2=host, $3=port, $4=configs (comma-separated), rest=extra bench args
_run_all_configs() {
  local model="$1" host="$2" port="$3" configs_csv="$4"
  shift 4
  local extra_args=("$@")

  IFS=',' read -ra configs <<< "$configs_csv"

  echo "================================================================"
  echo "KVFlow Benchmark Suite"
  echo "  Model:   $model"
  echo "  Port:    $port"
  echo "  Configs: ${configs[*]}"
  echo "  Output:  $RESULTS_DIR/"
  echo "  Status:  $STATUS_FILE"
  echo "================================================================"
  echo ""

  local failed=0
  for config in "${configs[@]}"; do
    echo "================================================================"
    echo "  Config: $config"
    echo "================================================================"
    run_single_config "$config" "$model" "$host" "$port" "${extra_args[@]}" || {
      failed=$((failed + 1))
    }
  done

  local end_ts
  end_ts=$(date -Iseconds 2>/dev/null || date +%Y-%m-%dT%H:%M:%S)
  if [[ $failed -eq 0 ]]; then
    update_status "current_config=None" "current_step=done"
  else
    update_status "current_config=None" "current_step=done_with_failures"
  fi

  echo "================================================================"
  echo "All benchmarks complete. Results in: $RESULTS_DIR/"
  ls -la "$RESULTS_DIR/" 2>/dev/null || true
  echo "================================================================"
}

# ── Subcommands ──────────────────────────────────────────────────

cmd_start() {
  local model="${MODEL:-Qwen/Qwen3-1.7B}"
  local port="${PORT:-1919}"
  local host="${HOST:-127.0.0.1}"
  local foreground=0
  local configs_csv=""
  local server_memory_ratio=""
  local extra_args=()

  while [[ $# -gt 0 ]]; do
    case "$1" in
      --model)       model="${2:?'--model requires a value'}"; shift 2 ;;
      --port)        port="${2:?'--port requires a value'}"; shift 2 ;;
      --host)        host="${2:?'--host requires a value'}"; shift 2 ;;
      --timeout)     HEALTH_TIMEOUT="${2:?'--timeout requires a value'}"; shift 2 ;;
      --configs)     configs_csv="${2:?'--configs requires a value'}"; shift 2 ;;
      --server-memory-ratio) server_memory_ratio="${2:?'--server-memory-ratio requires a value'}"; shift 2 ;;
      --foreground)  foreground=1; shift ;;
      --help|-h)     usage; exit 0 ;;
      --)            shift; extra_args=("$@"); break ;;
      *)             echo "Unknown arg: $1"; usage; exit 1 ;;
    esac
  done

  # Default configs: all 4
  if [[ -z "$configs_csv" ]]; then
    configs_csv="baseline,hicache,kvflow-gpu,kvflow"
  fi

  # Ensure baseline is first if included
  IFS=',' read -ra cfg_array <<< "$configs_csv"
  local has_baseline=0
  local others=()
  for c in "${cfg_array[@]}"; do
    if [[ "$c" == "baseline" ]]; then
      has_baseline=1
    else
      others+=("$c")
    fi
  done
  if [[ $has_baseline -eq 1 ]]; then
    configs_csv="baseline"
    for c in "${others[@]}"; do
      configs_csv+=",${c}"
    done
  else
    configs_csv=$(IFS=','; echo "${cfg_array[*]}")
  fi

  # Check if already running
  if [[ -f "$STATUS_FILE" ]]; then
    local existing_pid
    existing_pid=$(python3 -c "
import json
with open('${STATUS_FILE}') as f:
    d = json.load(f)
pid = d.get('pid')
print(pid if pid else '')
" 2>/dev/null || true)
    if [[ -n "$existing_pid" ]] && kill -0 "$existing_pid" 2>/dev/null; then
      echo "[error] Benchmark already running (PID $existing_pid)"
      echo "  Use './scripts/run_benchmark.sh status' to check progress"
      echo "  Use './scripts/run_benchmark.sh stop' to stop it"
      exit 1
    fi
  fi

  mkdir -p "$RESULTS_DIR"

  # Set global server memory ratio for run_single_config
  SERVER_MEMORY_RATIO="$server_memory_ratio"

  # Initialize status.json
  init_status "$model" "$configs_csv" "$LOG_FILE"

  if [[ $foreground -eq 1 ]]; then
    echo "[start] running in foreground mode..."
    _run_all_configs "$model" "$host" "$port" "$configs_csv" "${extra_args[@]}"
  else
    echo "[start] launching in background..."
    echo "  Log:    $LOG_FILE"
    echo "  Status: $STATUS_FILE"

    # Export variables needed by the background process
    export HEALTH_TIMEOUT HEALTH_INTERVAL

    nohup bash -c "
      cd '$PROJECT_DIR'
      source '$SCRIPT_DIR/_docker_common.sh'
      source '$0'  # re-source this script for functions

      # Re-set variables
      RESULTS_DIR='$RESULTS_DIR'
      STATUS_FILE='$STATUS_FILE'
      LOG_FILE='$LOG_FILE'
      CONTAINER_NAME='$CONTAINER_NAME'
      BENCH_CONTAINER_NAME='$BENCH_CONTAINER_NAME'
      HEALTH_TIMEOUT=$HEALTH_TIMEOUT
      HEALTH_INTERVAL=$HEALTH_INTERVAL
      SERVER_MEMORY_RATIO='$SERVER_MEMORY_RATIO'
      SCRIPT_DIR='$SCRIPT_DIR'
      PROJECT_DIR='$PROJECT_DIR'

      _run_all_configs '$model' '$host' '$port' '$configs_csv' ${extra_args[*]:-}
    " > "$LOG_FILE" 2>&1 &

    local bg_pid=$!
    update_status "pid=${bg_pid}"

    echo "  PID:    $bg_pid"
    echo ""
    echo "Commands:"
    echo "  ./scripts/run_benchmark.sh status  — check progress"
    echo "  ./scripts/run_benchmark.sh logs    — tail log output"
    echo "  ./scripts/run_benchmark.sh stop    — stop benchmark"
  fi
}

cmd_status() {
  if [[ ! -f "$STATUS_FILE" ]]; then
    echo "No benchmark status found."
    echo "Start one with: ./scripts/run_benchmark.sh start --model Qwen/Qwen3-1.7B"
    exit 0
  fi

  python3 -c "
import json, os, signal

with open('${STATUS_FILE}') as f:
    data = json.load(f)

pid = data.get('pid')
pid_alive = False
if pid:
    try:
        os.kill(int(pid), 0)
        pid_alive = True
    except (ProcessLookupError, PermissionError, ValueError):
        pass

# Detect crashed state
current_step = data.get('current_step')
if pid and not pid_alive and current_step not in ('done', 'done_with_failures', 'stopped', None):
    # Process died unexpectedly
    pid_status = 'crashed'
else:
    pid_status = 'running' if pid_alive else 'exited'

print('KVFlow Benchmark Status')
print(f\"  Model:    {data.get('model', '?')}\")
print(f\"  Started:  {data.get('started_at', '?')}\")
if pid:
    print(f\"  PID:      {pid} ({pid_status})\")
print(f\"  Progress: {current_step or 'not started'}\")
print()

steps = data.get('steps', {})
configs = data.get('configs', [])

for config in configs:
    info = steps.get(config, {})
    status = info.get('status', 'pending')

    if status == 'done':
        # Calculate duration
        started = info.get('started', '')
        finished = info.get('finished', '')
        duration = ''
        if started and finished:
            from datetime import datetime
            try:
                # Handle both formats
                for fmt in ('%Y-%m-%dT%H:%M:%S%z', '%Y-%m-%dT%H:%M:%S'):
                    try:
                        s = datetime.fromisoformat(started.replace('+00:00', ''))
                        e = datetime.fromisoformat(finished.replace('+00:00', ''))
                        secs = (e - s).total_seconds()
                        if secs >= 60:
                            duration = f' ({secs/60:.1f}m)'
                        else:
                            duration = f' ({secs:.0f}s)'
                        break
                    except ValueError:
                        continue
            except Exception:
                pass
        result = info.get('result_json', '')
        suffix = f' -> {result}' if result else ''
        print(f'  {config:12s} ✓ done{duration}{suffix}')

    elif status == 'running':
        step = info.get('step', '?')
        print(f'  {config:12s} ● running  step: {step}')

    elif status == 'failed':
        error = info.get('error', 'unknown')
        print(f'  {config:12s} ✗ failed   error: {error}')

    else:
        print(f'  {config:12s}   pending')

if pid_status == 'crashed':
    print()
    print('  ⚠ Process crashed — check log for details:')
    print(f\"    tail -50 {data.get('log_file', 'benchmark_results/benchmark.log')}\")
"
}

cmd_logs() {
  if [[ ! -f "$LOG_FILE" ]]; then
    echo "No log file found at $LOG_FILE"
    exit 1
  fi
  echo "[logs] tailing $LOG_FILE (Ctrl+C to stop)..."
  tail -f "$LOG_FILE"
}

cmd_stop() {
  if [[ ! -f "$STATUS_FILE" ]]; then
    echo "No benchmark running."
    exit 0
  fi

  local pid
  pid=$(python3 -c "
import json
with open('${STATUS_FILE}') as f:
    d = json.load(f)
print(d.get('pid') or '')
" 2>/dev/null || true)

  if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
    echo "[stop] killing benchmark process (PID $pid)..."
    kill "$pid" 2>/dev/null || true
    # Wait briefly for clean exit
    sleep 2
    # Force kill if still alive
    if kill -0 "$pid" 2>/dev/null; then
      kill -9 "$pid" 2>/dev/null || true
    fi
  else
    echo "[stop] no running benchmark process found."
  fi

  # Clean up containers
  echo "[stop] cleaning up containers..."
  docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
  docker rm -f "$BENCH_CONTAINER_NAME" >/dev/null 2>&1 || true

  update_status "current_step=stopped" 2>/dev/null || true

  echo "[stop] done."
}

# ── Usage ────────────────────────────────────────────────────────

usage() {
  cat <<EOF
Usage:
  ./scripts/run_benchmark.sh [start] [options] [-- extra args]
  ./scripts/run_benchmark.sh status
  ./scripts/run_benchmark.sh logs
  ./scripts/run_benchmark.sh stop

Subcommands:
  start   Start benchmark (default if no subcommand given)
  status  Show current benchmark progress
  logs    Tail the benchmark log file
  stop    Stop a running benchmark

Start options:
  --model MODEL          Model path (default: Qwen/Qwen3-1.7B)
  --port PORT            Server port (default: 1919)
  --host HOST            Benchmark target host (default: 127.0.0.1)
  --timeout SECS         Health check timeout (default: 300)
  --configs CONFIGS      Comma-separated configs to run (default: all 4)
                         Valid: baseline,hicache,kvflow-gpu,kvflow
  --server-memory-ratio N  Override server memory ratio (passed to run_server.sh --memory-ratio)
  --foreground           Run in foreground (blocking mode)
  --help, -h             Show this help

Extra args after -- are forwarded to bench_kvflow.py.

Examples:
  # Background (default) — run all 4 configs
  ./scripts/run_benchmark.sh --model Qwen/Qwen3-1.7B

  # Check progress
  ./scripts/run_benchmark.sh status

  # Tail logs
  ./scripts/run_benchmark.sh logs

  # Stop running benchmark
  ./scripts/run_benchmark.sh stop

  # Run specific configs only
  ./scripts/run_benchmark.sh start --configs baseline,kvflow

  # Foreground mode (blocking, for debugging)
  ./scripts/run_benchmark.sh start --foreground --model Qwen/Qwen3-1.7B

  # Pass extra args to bench_kvflow.py
  ./scripts/run_benchmark.sh start -- --num-rounds 5 --warmup-rounds 2
EOF
}

# ── Main dispatch ────────────────────────────────────────────────

# Allow this script to be sourced (for background re-sourcing)
if [[ "${BASH_SOURCE[0]}" != "${0}" ]]; then
  return 0 2>/dev/null || true
fi

# Dispatch subcommand
case "${1:-}" in
  status)  cmd_status ;;
  logs)    cmd_logs ;;
  stop)    cmd_stop ;;
  start)   shift; cmd_start "$@" ;;
  --help|-h) usage; exit 0 ;;
  "")      cmd_start ;;
  --*)     cmd_start "$@" ;;   # No subcommand, treat as start with options
  *)       echo "Unknown subcommand: $1"; usage; exit 1 ;;
esac
