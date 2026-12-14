#!/usr/bin/env bash
# Bash counterpart of diagnose.cmd. EGO_PY optionally selects a Python executable.
set -euo pipefail
cd "$(dirname "$0")"
PY="${EGO_PY:-python}"
case "${1:-}" in
    full) exec "$PY" -m experiments.bottleneck "${2:?map path required}" ;;
    tests) exec "$PY" -m unittest discover -s tests ;;
    *) exec "$PY" -m experiments.bottleneck_temperature "$@" ;;
esac
