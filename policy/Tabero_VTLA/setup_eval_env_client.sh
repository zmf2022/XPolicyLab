#!/bin/bash
set -euo pipefail
bench_name=$1
task_name=$2
ckpt_name=$3
env_cfg_type=$4
action_type=$5
seed=$6
env_gpu_id=$7
eval_env_conda_env=$8
additional_info=$9
policy_server_port=${10}
policy_server_ip=${11:-"localhost"}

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

policy_name="$(basename "${SCRIPT_DIR}")"
yaml_file="${XPL_ROOT}/policy/${policy_name}/deploy.yml"

echo "[CLIENT] policy=${policy_name}, task=${task_name}, server=${policy_server_ip}:${policy_server_port}"

bash "${UTILS_DIR}/setup_env_client.sh" \
    "${UTILS_DIR}" \
    "${yaml_file}" \
    "${eval_env_conda_env}" \
    "${policy_server_port}" \
    "${bench_name}" \
    "${task_name}" \
    "${env_cfg_type}" \
    "${policy_name}" \
    "${additional_info}" \
    "${BENCH_ROOT}" \
    "${seed}" \
    "${env_gpu_id}" \
    "${policy_server_ip}"
