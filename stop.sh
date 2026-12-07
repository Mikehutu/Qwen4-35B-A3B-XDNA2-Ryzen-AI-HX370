#!/usr/bin/env bash
# Cleanly stop the recipe's zig-xdna.exe instance and release all RAM/CPU (0% residual usage).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PID_FILE="${REPO_ROOT}/.serve.pid"

if [[ -f "$PID_FILE" ]]; then
    PID="$(cat "$PID_FILE" 2>/dev/null || true)"
    if [[ -n "$PID" ]] && kill -0 "$PID" 2>/dev/null; then
        kill "$PID" 2>/dev/null || true
        echo "[recipe] Stopped zig-xdna.exe (PID ${PID})."
    else
        echo "[recipe] zig-xdna.exe (PID ${PID:-none}) is not running."
    fi
    rm -f "$PID_FILE"
else
    echo "[recipe] No .serve.pid found (not running)."
fi
