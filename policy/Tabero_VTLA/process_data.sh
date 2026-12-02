#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 ]]; then
  echo "Usage: $0 <config_name> <repo_id> <lerobot_home> [assets_base_dir]" >&2
  exit 1
fi

config_name=$1
repo_id=$2
lerobot_home=$3
assets_base_dir=${4:-}

POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TABERO_DIR="${POLICY_DIR}/tabero_vtla"
UV_ENV_ROOT="${TABERO_UV_ENV_PATH:-${TABERO_DIR}}"
PYTHON_BIN="${UV_ENV_ROOT}/.venv/bin/python"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  PYTHON_BIN="${TABERO_DIR}/.venv/bin/python"
fi

if [[ -z "${assets_base_dir}" ]]; then
  assets_base_dir="${TABERO_DIR}/assets"
fi

export HF_LEROBOT_HOME="${lerobot_home}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export JAX_PLATFORMS="${JAX_PLATFORMS:-cpu}"
export PYTHONPATH="${TABERO_DIR}/src:${PYTHONPATH:-}"

echo "[Tabero_VTLA] Computing norm stats: config=${config_name} repo_id=${repo_id} lerobot_home=${lerobot_home}"
"${PYTHON_BIN}" "${TABERO_DIR}/scripts/compute_norm_stats.py" \
  --config-name "${config_name}" \
  --repo-id "${repo_id}" \
  --assets-base-dir "${assets_base_dir}"
