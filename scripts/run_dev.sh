#!/usr/bin/env bash
set -euo pipefail

# Backward-compatible wrapper: dispatches to run_server.sh or run_test.sh.
# For new usage, prefer calling run_server.sh / run_test.sh directly.

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

usage() {
  cat <<EOF
Usage:
  ./scripts/run_dev.sh [--test | --shell] [options]

Thin wrapper — dispatches to run_server.sh or run_test.sh.

Modes:
  (default)   → run_server.sh  (start inference server)
  --test      → run_test.sh    (run pytest)
  --shell     → run_server.sh --shell (interactive bash)

All other arguments are forwarded to the target script.
Run ./scripts/run_server.sh --help or ./scripts/run_test.sh --help for details.
EOF
}

# Peek at first meaningful arg to decide dispatch target
TARGET="server"
FORWARD_ARGS=()

for arg in "$@"; do
  case "$arg" in
    --test)
      TARGET="test"
      # Don't forward --test itself; run_test.sh doesn't accept it
      ;;
    --help|-h)
      usage
      exit 0
      ;;
    *)
      FORWARD_ARGS+=("$arg")
      ;;
  esac
done

case "$TARGET" in
  test)
    exec "$SCRIPT_DIR/run_test.sh" "${FORWARD_ARGS[@]}"
    ;;
  *)
    exec "$SCRIPT_DIR/run_server.sh" "${FORWARD_ARGS[@]}"
    ;;
esac
