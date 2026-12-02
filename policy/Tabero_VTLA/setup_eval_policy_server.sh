#!/bin/bash
set -euo pipefail
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.3}"
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"

bench_name=$1
task_name=$2
ckpt_name=$3
env_cfg_type=$4
action_type=$5
seed=$6
policy_gpu_id=$7
policy_uv_env=${8:-uv}
if [[ "${policy_uv_env}" == "uv" && -n "${TABERO_UV_ENV_PATH:-}" ]]; then
    policy_uv_env="${TABERO_UV_ENV_PATH}"
fi
policy_server_port=$9
policy_server_host=${10:-"localhost"}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
if [[ -n "${ROBODOJO_ROOT:-}" ]]; then
    BENCH_ROOT="${ROBODOJO_ROOT}"
else
    WORKSPACE_ROOT="$(cd "${XPL_ROOT}/../.." && pwd)"
    if [[ -d "${WORKSPACE_ROOT}/packages/robodojo" ]]; then
        BENCH_ROOT="${WORKSPACE_ROOT}/packages/robodojo"
    else
        BENCH_ROOT="$(cd "${XPL_ROOT}/.." && pwd)"
    fi
fi
export ROBODOJO_ROOT="${BENCH_ROOT}"
export ROBODOJO_ENV_CFG_ROOT="${ROBODOJO_ENV_CFG_ROOT:-${BENCH_ROOT}/env_cfg}"
UTILS_DIR="${XPL_ROOT}/utils"
TABERO_SRC="${SCRIPT_DIR}/tabero_vtla/src"

policy_name="$(basename "${SCRIPT_DIR}")"
yaml_file="${XPOLICYLAB_DEPLOY_CONFIG:-${XPL_ROOT}/policy/${policy_name}/deploy.yml}"

action_dim=$(bash "${UTILS_DIR}/get_action_dim.sh" "${BENCH_ROOT}" "${env_cfg_type}" "${action_type}")

echo "[SERVER] policy=${policy_name}, task=${task_name}, port=${policy_server_port}, action_dim=${action_dim}"

resolve_uv_env() {
    python3 - "$1" "${SCRIPT_DIR}" "${yaml_file}" <<'PYENV'
import sys
from pathlib import Path

raw_path, script_dir, deploy_config = sys.argv[1:]
if raw_path == "uv":
    import yaml

    raw_path = yaml.safe_load(Path(deploy_config).read_text(encoding="utf-8"))["policy_uv_env_path"]
p = Path(raw_path).expanduser()
if not p.is_absolute():
    p = (Path(script_dir) / p)
print(p.resolve())
PYENV
}

policy_uv_env_path="$(resolve_uv_env "${policy_uv_env}")"
if [[ ! -f "${policy_uv_env_path}/.venv/bin/activate" ]]; then
    if [[ -f "${SCRIPT_DIR}/tabero_vtla/.venv/bin/activate" ]]; then
        policy_uv_env_path="${SCRIPT_DIR}/tabero_vtla"
    else
        echo "[SERVER][ERROR] uv venv not found: ${policy_uv_env_path}/.venv" >&2
        echo "[SERVER][ERROR] Run: bash ${SCRIPT_DIR}/install.sh" >&2
        exit 1
    fi
fi

echo "[SERVER] Activating uv environment: ${policy_uv_env_path}/.venv"
source "${policy_uv_env_path}/.venv/bin/activate"
PYTHON_BIN="$(command -v python)"
echo "[SERVER] Using python: ${PYTHON_BIN}"

PYTHONPATH_PARTS=("${TABERO_SRC}" "${XPL_ROOT}" "$(dirname "${XPL_ROOT}")")
if [[ -n "${PYTHONPATH:-}" ]]; then
    PYTHONPATH_PARTS+=("${PYTHONPATH}")
fi

EXTRA_OVERRIDES=()
if [[ -n "${TABERO_TRAIN_CONFIG_NAME:-}" ]]; then
    EXTRA_OVERRIDES+=("train_config_name=${TABERO_TRAIN_CONFIG_NAME}")
fi
if [[ -n "${TABERO_REPO_ID:-}" ]]; then
    EXTRA_OVERRIDES+=("repo_id=${TABERO_REPO_ID}")
fi
if [[ -n "${TABERO_USE_TACTILE_SUFFIX:-}" ]]; then
    EXTRA_OVERRIDES+=("use_tactile_suffix=${TABERO_USE_TACTILE_SUFFIX}")
fi
if [[ -n "${TABERO_NORM_STATS_PATH:-}" ]]; then
    EXTRA_OVERRIDES+=("norm_stats_path=${TABERO_NORM_STATS_PATH}")
fi
exec env \
    PYTHONUNBUFFERED=1 \
    PYTHONWARNINGS=ignore::UserWarning \
    HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" \
    PYTHONPATH="$(IFS=:; echo "${PYTHONPATH_PARTS[*]}")" \
    CUDA_VISIBLE_DEVICES="${policy_gpu_id}" \
    "${PYTHON_BIN}" "${XPL_ROOT}/setup_policy_server.py" \
        --config_path "${yaml_file}" \
        --overrides \
            port="${policy_server_port}" \
            host="${policy_server_host}" \
            bench_name="${bench_name}" \
            task_name="${task_name}" \
            ckpt_name="${ckpt_name}" \
            env_cfg_type="${env_cfg_type}" \
            seed="${seed}" \
            policy_name="${policy_name}" \
            action_type="${action_type}" \
            action_dim="${action_dim}" \
            "${EXTRA_OVERRIDES[@]}"
