#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$SCRIPT_DIR/_docker_common.sh"

HARD=0
NUKE=0
FILTER=""
VERBOSE=0
EXTRA_ARGS=()

usage() {
  cat <<EOF
Usage:
  ./scripts/run_test.sh [options] [-- extra pytest args]

Run pytest inside a Docker container.

Options:
  --filter PATTERN       pytest -k filter (e.g. "test_kvflow")
  --verbose, -v          pytest -v
  --hard                 Remove venv + local caches
  --nuke                 --hard + clear HF cache
  --help, -h             Show this help

Extra args after -- are passed directly to pytest.

Examples:
  ./scripts/run_test.sh
  ./scripts/run_test.sh --filter "test_kvflow" -v
  ./scripts/run_test.sh -- --tb=short -x
  ./scripts/run_test.sh --filter "test_weight" -- --tb=long
EOF
}

# ── Parse args ────────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
  case "$1" in
    --hard)     HARD=1; shift ;;
    --nuke)     NUKE=1; HARD=1; shift ;;
    --help|-h)  usage; exit 0 ;;
    --filter)
      FILTER="${2:?'--filter requires a value'}"
      shift 2 ;;
    --verbose|-v)
      VERBOSE=1; shift ;;
    --)
      shift; EXTRA_ARGS=("$@"); break ;;
    *)
      # Unknown args go to pytest
      EXTRA_ARGS+=("$1"); shift ;;
  esac
done

# ── Pre-launch ────────────────────────────────────────────────────
handle_hard_nuke "$HARD" "$NUKE"

# ── Build pytest args ─────────────────────────────────────────────
PYTEST_ARGS="tests/ --ignore=tests/kernel/test_tensor.py"
[[ "$VERBOSE" -eq 1 ]]  && PYTEST_ARGS+=" -v"
[[ -n "$FILTER" ]]       && PYTEST_ARGS+=" -k '$FILTER'"
if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
  for arg in "${EXTRA_ARGS[@]}"; do
    PYTEST_ARGS+=" $arg"
  done
fi

# ── Info ──────────────────────────────────────────────────────────
echo "[test] IMAGE=$IMAGE"
echo "[test] REPO=$REPO"
echo "[test] pytest $PYTEST_ARGS"

# ── Docker flags (no port mapping for tests) ──────────────────────
EXPOSE_PORT=0
read -ra DOCKER_RUN_FLAGS <<< "$(docker_common_flags)"

# ── Run ───────────────────────────────────────────────────────────
docker run "${DOCKER_RUN_FLAGS[@]}" \
  "${IMAGE}" \
  bash -s <<OUTER
$(setup_venv_snippet)

echo "[test] running pytest..."
pytest $PYTEST_ARGS
OUTER
