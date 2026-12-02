#!/bin/bash
set -e

robot_info="$1/XPolicyLab/utils/robot/_robot_info.json"
if [[ ! -f "${robot_info}" ]]; then
    utils_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    robot_info="${utils_dir}/robot/_robot_info.json"
fi
env_cfg_type="$2"
action_type="${3:-joint}"

python3 -c '
import sys, json

robot_info = sys.argv[1]
env_cfg_type = sys.argv[2]
action_type = sys.argv[3]

with open(robot_info, encoding="utf-8") as metadata:
    robot_action_dim_info = json.load(metadata)[env_cfg_type]

if action_type not in {"joint", "ee"}:
    raise ValueError(f"Unsupported action_type: {action_type!r}; expected joint or ee.")
arm_dim = sum(robot_action_dim_info["arm_dim"]) if action_type == "joint" else 7 * len(robot_action_dim_info["arm_dim"])
print(arm_dim + sum(robot_action_dim_info["ee_dim"]))
' "${robot_info}" "${env_cfg_type}" "${action_type}"
