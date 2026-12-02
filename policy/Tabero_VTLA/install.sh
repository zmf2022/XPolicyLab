#!/usr/bin/env bash
set -euo pipefail

POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TABERO_DIR="${POLICY_DIR}/tabero_vtla"
UV_ENV_ROOT="${TABERO_UV_ENV_PATH:-${TABERO_DIR}}"

if [[ -f "${UV_ENV_ROOT}/.venv/bin/python" ]]; then
  echo "[Tabero_VTLA] Reusing existing OpenPI uv venv: ${UV_ENV_ROOT}/.venv"
  PYTHONPATH="${TABERO_DIR}/src" "${UV_ENV_ROOT}/.venv/bin/python" -c "
import openpi, jax, flax, websockets, msgpack_numpy
from openpi.models import tactile_encoder
print('[Tabero_VTLA] Verified runtime:', openpi.__file__)
"
  exit 0
fi

echo "[Tabero_VTLA] Creating standalone uv venv in ${TABERO_DIR}"
cd "${TABERO_DIR}"
GIT_LFS_SKIP_SMUDGE=1 uv sync
GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .
uv pip install websockets msgpack msgpack-numpy pydantic pyyaml
