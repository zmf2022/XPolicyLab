# Tabero_VTLA (Force / Tactile-Aware Pi0 / Pi0.5)

XPolicyLab adapter for [`NathanWu7/Tabero-VTLA`](https://github.com/NathanWu7/Tabero-VTLA) (customized from OpenPI `π0` / `π0.5`), adding closed-loop **6D force/tactile history conditioning (`tactile_prefix` LLM encoder-prefix MLP token or legacy `tactile_suffix` decoder-suffix MLP token)** and **auxiliary/controlled future force-slot supervision (`EXPERT_HIS_C_FUT`)** for contact-rich manipulation.

## Supported Robots & Action Types

- The RoboLab force configurations (`pi05_lora_robolab_tacforce`, `pi05_lora_robolab_force`, `pi05_lora_robolab_tabero_enc`) use `franka_single` (single-arm 7-DoF Franka Panda + 1-DoF gripper) with `action_type: ee` (`[x, y, z, qw, qx, qy, qz]` canonical-hemisphere WXYZ quaternion + normalized gripper opening; XYZ uses delta actions while quaternion, opening, and 6D force stay absolute).
- **Force observation contract**:
  - `pi05_lora_robolab_tacforce` (recommended for new gear runs): expects `tactile_gripper_force` `(6,)` or `(H, 6)` with `force_signal="franka_pad_xyz_newton_v1"` (left/right 3D finger-pad forces in pad-local frames, Newtons) and uses `get_force_action`.
  - Legacy wrist-wrench configs (`pi05_lora_robolab_force`, `pi05_lora_robolab_tabero_enc`): send a finite `(6,)` or pre-stacked `(H, 6)` wrench in `obs["force"]["wrist_wrench"]` (`robot_root` axes, moment at wrist-link origin, units N and N·m, with `obs["force"]["wrist_wrench_frame"] = "robot_root"`). The policy keeps a per-environment window of `force_history_len` (default 8). Force-enabled runs require this observation at runtime. `EVAL_ENV_TYPE=debug` permits synthetic observations with no force.

## Installation

Creates a standalone `.venv` inside `tabero_vtla/`. Set `TABERO_UV_ENV_PATH` to the absolute path of an existing OpenPI project to reuse its `.venv` during installation, training, and evaluation.

```bash
bash policy/Tabero_VTLA/install.sh
```

## Data Processing

- **Dataset format**: LeRobot v2.1 (custom schema extending the official converter with measured `tactile_gripper_force` of shape `(8, 6)` and 14D action targets for single-arm Franka). For the RoboLab2 force-position gear pipeline, the exported action is the expert controller target, not a post-step measurement: `14D = 8D target pose/grip + 6D target finger force`. The `ForcePositionAction` consumes these targets directly; measured pose/grip/force remain in `state`, `tactile_gripper_force`, and `expert_commands` for audit and replay.
- Compute normalization statistics (including `tactile_suffix`):

```bash
bash policy/Tabero_VTLA/process_data.sh \
  pi05_lora_robolab_force robolab/franka_gear_shaft_force /path/to/lerobot_home
```

## Training

For new RoboLab gear runs, select `pi05_lora_robolab_tacforce` for both normalization and training.
It inherits the upstream π0.5 force model, native tactile prefix, 50-step horizon, and training defaults.
The RoboLab transform maps the three RGB views and finger-pad history, and keeps the 14D gear action layout.
Deploy with the same config and dataset ID. This config expects `franka_pad_xyz_newton_v1` observations
and uses `get_force_action` in the RoboLab gear evaluator. Existing `pi05_lora_robolab_tabero_enc`
checkpoints load with their original encoder configuration for evaluation.

```bash
cd policy/Tabero_VTLA/tabero_vtla
uv run scripts/compute_norm_stats.py --config-name pi05_lora_robolab_tacforce
uv run scripts/train.py pi05_lora_robolab_tacforce --exp-name gear_native_prefix
```

```bash
# Force-aware Pi0.5 LoRA (decoder-suffix 8x6 wrench token + trailing 6D future wrench loss)
TABERO_TRAIN_CONFIG_NAME=pi05_lora_robolab_force \
TABERO_LEROBOT_REPO_ID=robolab/franka_gear_shaft_force \
HF_LEROBOT_HOME=/path/to/lerobot_home \
bash policy/Tabero_VTLA/train.sh RoboLab gear_shaft_force franka_single ee 0 0
```

The wrapper uses the selected training config's dataset, batch size and step counts unless the corresponding `TABERO_*` variable is set. Pass `--resume` or `--overwrite` explicitly when reusing an experiment name.

The wrapper writes checkpoints to `checkpoints/<train_config_name>/<bench>-<ckpt>-<env>-<action>-<seed>/<step>/`. Deploy with the matching config and experiment name, or pass the checkpoint directory as `ckpt_name`.

## Evaluation

`eval.sh` supports the legacy wrist-wrench policies. For `pi05_lora_robolab_tacforce`, use the RoboLab TaBERO force-position evaluator, which reads both finger pads and executes the six predicted force targets. The standard RoboDojo evaluator only executes pose and gripper commands.

```bash
# Debug-mode protocol check (no simulator required)
cd policy/Tabero_VTLA
EVAL_ENV_TYPE=debug DEBUG_OBS_ENCODED=1 \
  ROBODOJO_ENV_CFG_ROOT=../../../../packages/robodojo/env_cfg \
  bash eval.sh RoboLab gear_shaft /path/to/checkpoint franka_single ee 0 0 0 uv base
```

## Known Limitations

- `tactile_type=EXPERT_HIS_C_FUT` runs on the JAX OpenPI backend (`π0` / `π0.5`); `π0-FAST` is not supported.
- Best closed-loop precision requires pairing `action_type=ee` with a high-rate compliant OSC impedance controller (e.g. RoboLab2 Franka Contact-Harness at 60 Hz).
- RoboLab2's Gear Shaft policy is trained in the Contact Harness embodiment. The RoboDojo Franka adapter provides the same wrench axes and units, but has its own scenes, cameras and pose-control conventions.
