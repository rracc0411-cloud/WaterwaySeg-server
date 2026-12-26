#!/usr/bin/env bash
set -euo pipefail

# Deployment root: parent directory of this server folder. It must contain CDSegNet/.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# Default virtual env is ${ROOT}/.envs/waterwayseg_srv; override with WATERWAYSEG_PYTHON.
PYTHON="${WATERWAYSEG_PYTHON:-${ROOT}/.envs/waterwayseg_srv/bin/python}"

export TMPDIR="${ROOT}/server_runtime/tmp"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "${ROOT}/server_runtime/tasks" "${ROOT}/server_runtime/tmp" "${ROOT}/server_runtime/logs"

export HOST="${HOST:-0.0.0.0}"
export PORT="${PORT:-9000}"
if [ -z "${PYTHONPATH:-}" ]; then
  export PYTHONPATH="${ROOT}:${ROOT}/server:${ROOT}/CDSegNet"
else
  export PYTHONPATH="${ROOT}:${ROOT}/server:${ROOT}/CDSegNet:${PYTHONPATH}"
fi

exec "${PYTHON}" -m uvicorn server.app:app --host "${HOST}" --port "${PORT}" --app-dir "${ROOT}"
