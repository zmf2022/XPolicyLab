#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 6 ]]; then
  echo "Usage: $0 <bench_name> <ckpt_name> <env_cfg_type> <action_type> <seed> <gpu_id> [--resume|--overwrite]" >&2
  exit 1
fi

bench_name=$1
ckpt_name=$2
env_cfg_type=$3
action_type=$4
seed=$5
gpu_id=$6
shift 6

POLICY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TABERO_DIR="${POLICY_DIR}/tabero_vtla"
UV_ENV_ROOT="${TABERO_UV_ENV_PATH:-${TABERO_DIR}}"
PYTHON_BIN="${UV_ENV_ROOT}/.venv/bin/python"
if [[ ! -x "${PYTHON_BIN}" ]]; then
  PYTHON_BIN="${TABERO_DIR}/.venv/bin/python"
fi

ckpt_setting="${bench_name}-${ckpt_name}-${env_cfg_type}-${action_type}-${seed}"
train_config_name="${TABERO_TRAIN_CONFIG_NAME:-pi05_lora_robolab_force}"
assets_base_dir="${TABERO_ASSETS_BASE_DIR:-${TABERO_DIR}/assets}"
ckpt_base_dir="${TABERO_CHECKPOINT_BASE_DIR:-${POLICY_DIR}/checkpoints}"

gpu_count=$(awk -F',' '{print NF}' <<<"${gpu_id}")
fsdp_devices="${TABERO_FSDP_DEVICES:-$(( gpu_count < 2 ? 1 : 2 ))}"
overrides=()
[[ -z "${TABERO_LEROBOT_REPO_ID:-}" ]] || overrides+=("--data.repo-id=${TABERO_LEROBOT_REPO_ID}")
[[ -z "${TABERO_NUM_TRAIN_STEPS:-}" ]] || overrides+=("--num-train-steps=${TABERO_NUM_TRAIN_STEPS}")
[[ -z "${TABERO_BATCH_SIZE:-}" ]] || overrides+=("--batch-size=${TABERO_BATCH_SIZE}")
[[ -z "${TABERO_SAVE_INTERVAL:-}" ]] || overrides+=("--save-interval=${TABERO_SAVE_INTERVAL}")

mkdir -p "${ckpt_base_dir}"
export CUDA_VISIBLE_DEVICES="${gpu_id}"
export PYTHONPATH="${TABERO_DIR}/src:${PYTHONPATH:-}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export WANDB_MODE="${WANDB_MODE:-disabled}"
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.85}"

LOCAL_CACHE_ROOT="${OPENPI_LOCAL_CACHE_ROOT:-/tmp/tabero-vtla-cache-$(hostname)}"
mkdir -p "${LOCAL_CACHE_ROOT}/hf/datasets" "${LOCAL_CACHE_ROOT}/jax"
export HF_DATASETS_CACHE="${LOCAL_CACHE_ROOT}/hf/datasets"
export JAX_COMPILATION_CACHE_DIR="${LOCAL_CACHE_ROOT}/jax"

echo "[Tabero_VTLA] train_config_name=${train_config_name}"
echo "[Tabero_VTLA] lerobot_repo_id=${TABERO_LEROBOT_REPO_ID:-<from training config>}"
echo "[Tabero_VTLA] exp_name=${ckpt_setting}"
echo "[Tabero_VTLA] checkpoint_base_dir=${ckpt_base_dir}"

cd "${TABERO_DIR}"
"${PYTHON_BIN}" scripts/train.py "${train_config_name}" \
  --exp-name="${ckpt_setting}" \
  --assets-base-dir="${assets_base_dir}" \
  --checkpoint-base-dir="${ckpt_base_dir}" \
  --fsdp-devices="${fsdp_devices}" \
  --seed="${seed}" \
  --no-wandb-enabled \
  "${overrides[@]}" "$@"
