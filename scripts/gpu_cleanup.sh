#!/usr/bin/env bash
# gpu_cleanup.sh — Kill all GPU-consuming processes and containers
# Usage: ./scripts/gpu_cleanup.sh [--remote]
#   --remote: run on wyhworkstation via SSH
set -euo pipefail

run_cleanup() {
  echo "=== GPU cleanup ==="

  # 1. Stop and remove ALL Docker containers using nvidia runtime
  echo "[1/3] Stopping GPU Docker containers..."
  gpu_containers=$(docker ps -q --filter "runtime=nvidia" 2>/dev/null || true)
  all_containers=$(docker ps -q 2>/dev/null || true)
  if [ -n "$gpu_containers" ]; then
    echo "  Killing GPU containers: $gpu_containers"
    docker rm -f $gpu_containers
  elif [ -n "$all_containers" ]; then
    # Fallback: kill all containers (some may use GPU without nvidia runtime filter)
    echo "  Killing all containers: $all_containers"
    docker rm -f $all_containers
  else
    echo "  No containers running."
  fi

  # 2. Kill non-essential GPU processes (skip Xorg, gnome-shell, etc.)
  echo "[2/3] Killing non-essential GPU processes..."
  # Parse nvidia-smi for PIDs, skip display server processes
  gpu_pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null || true)
  if [ -n "$gpu_pids" ]; then
    for pid in $gpu_pids; do
      proc_name=$(ps -p "$pid" -o comm= 2>/dev/null || echo "unknown")
      echo "  Killing PID $pid ($proc_name)"
      kill -9 "$pid" 2>/dev/null || true
    done
  else
    echo "  No compute GPU processes found."
  fi

  # 3. Verify
  echo "[3/3] GPU status after cleanup:"
  nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader
  echo "=== Done ==="
}

if [[ "${1:-}" == "--remote" ]]; then
  # Send this script to remote and execute
  ssh wyhworkstation 'bash -s' < "$0"
else
  run_cleanup
fi
