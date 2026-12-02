#!/usr/bin/env python
# -- coding: UTF-8
"""XPolicyLab force/tactile-aware Tabero-VTLA (Pi0 / Pi0.5) policy adapter."""

from __future__ import annotations

from collections import deque
import os
from pathlib import Path
from typing import Any

import numpy as np

from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.utils.checkpoint_resolver import candidate_checkpoint_roots
from XPolicyLab.utils.process_data import (
    get_robot_action_dim_info,
    pack_robot_state,
    unpack_robot_state,
)

_POLICY_DIR = Path(__file__).resolve().parent
_CHECKPOINTS_DIR = _POLICY_DIR / "checkpoints"
_WRIST_WRENCH_FRAME = "robot_root"
_GEAR_FORCE_CONFIG = "pi05_lora_robolab_tacforce"
_GEAR_FORCE_SIGNAL = "franka_pad_xyz_newton_v1"
_DEFAULT_TRAIN_CONFIG = "pi05_lora_robolab_force"
_ROBOLAB_EE_FORCE_CONFIGS = (
    _DEFAULT_TRAIN_CONFIG,
    "pi05_lora_robolab_tabero_enc",
    _GEAR_FORCE_CONFIG,
)

_BASE_CAM_CANDIDATES = (
    "cam_high",
    "cam_head",
    "head_camera",
    "top_camera",
    "over_shoulder_left_camera",
    "exterior_image_1_left",
    "image",
)
_LEFT_WRIST_CAM_CANDIDATES = (
    "cam_left_wrist",
    "wrist_cam",
    "wrist_image",
    "wrist_image_left",
    "left_camera",
    "left_wrist",
    "wrist_left",
)
_RIGHT_WRIST_CAM_CANDIDATES = (
    "cam_right_wrist",
    "over_shoulder_right_camera",
    "exterior_image_2_left",
    "right_camera",
    "right_wrist",
    "wrist_right",
    "right_wrist_image",
)
_FORCE_NESTED_KEYS = (
    "wrist_wrench",
    "ee_wrench",
    "force_torque",
    "wrench",
    "gripper_force",
    "force",
)


def _has_policy_weights(directory: Path) -> bool:
    return (directory / "params").is_dir() or (directory / "model.safetensors").is_file()


def _resolve_model_root(model_cfg: dict[str, Any]) -> Path:
    train_config = model_cfg.get("train_config_name") or _DEFAULT_TRAIN_CONFIG
    candidates = candidate_checkpoint_roots(
        model_cfg,
        _CHECKPOINTS_DIR / train_config,
        policy_dir=_POLICY_DIR,
        explicit_keys=("model_path", "checkpoint_path"),
    )
    candidates += candidate_checkpoint_roots(
        model_cfg,
        _CHECKPOINTS_DIR,
        policy_dir=_POLICY_DIR,
        explicit_keys=("model_path", "checkpoint_path"),
    )
    if not candidates:
        raise ValueError("ckpt_name or model_path is required for Tabero_VTLA.")
    root = next((candidate for candidate in candidates if candidate.is_dir()), candidates[0])
    checkpoint_num = model_cfg.get("checkpoint_num")
    if checkpoint_num is not None and not str(checkpoint_num).isdecimal():
        raise ValueError(f"Expected an integer checkpoint step, got {checkpoint_num!r}.")
    if not root.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {root}")
    if ".orbax-checkpoint-tmp" in root.name:
        raise ValueError(f"Orbax checkpoint is still temporary: {root}")

    if _has_policy_weights(root):
        if checkpoint_num is None or (root.name.isdecimal() and int(root.name) == int(checkpoint_num)):
            return root
        raise FileNotFoundError(f"Checkpoint at {root} does not match step {checkpoint_num}.")

    steps = [path for path in root.iterdir() if path.name.isdecimal() and _has_policy_weights(path)]
    if checkpoint_num is not None:
        steps = [path for path in steps if int(path.name) == int(checkpoint_num)]
    if not steps:
        raise FileNotFoundError(f"No checkpoint for step {checkpoint_num!r} under {root}.")
    return max(steps, key=lambda path: int(path.name))


def _resolve_norm_stats_dir(model_root: Path, repo_id: str | None, explicit_path: str | None) -> Path | None:
    if explicit_path:
        path = Path(explicit_path).expanduser().resolve()
        if not (path / "norm_stats.json").is_file():
            raise FileNotFoundError(f"Normalization statistics not found: {path / 'norm_stats.json'}")
        return path
    if repo_id:
        path = model_root / "assets" / repo_id
        if (path / "norm_stats.json").is_file():
            return path
    return None


def _compute_ctrl_dim(action_type: str, robot_action_dim_info: dict[str, Any] | None) -> int | None:
    if robot_action_dim_info is None:
        return None
    arm_dims = list(robot_action_dim_info["arm_dim"])
    ee_dims = list(robot_action_dim_info["ee_dim"])
    if action_type == "ee":
        arm_dims = [7] * len(arm_dims)
    return int(sum(arm_dims) + sum(ee_dims))


def _validate_gear_norm_stats(norm_stats, *, use_quantiles: bool) -> None:
    fields = ("mean", "std", "q01", "q99") if use_quantiles else ("mean", "std")
    for key, width in {"state": 8, "actions": 14, "tactile_prefix": 6}.items():
        entry = norm_stats.get(key)
        for field in fields:
            raw = getattr(entry, field, None)
            if raw is None:
                raise ValueError(f"Gear normalization requires {key}.{field} with {width} finite values.")
            values = np.asarray(raw, dtype=np.float32)
            if values.shape != (width,) or not np.isfinite(values).all():
                raise ValueError(f"Gear normalization requires {key}.{field} with {width} finite values.")


def _normalize_ee_quaternions(actions: np.ndarray, robot_action_dim_info: dict[str, Any]) -> np.ndarray:
    """Normalize predicted [x, y, z, qw, qx, qy, qz] quaternions to unit norm."""
    out = np.array(actions, dtype=np.float32, copy=True)
    ee_dims = list(robot_action_dim_info["ee_dim"])
    offset = 0
    for ee_dim in ee_dims:
        q = out[..., offset + 3 : offset + 7]
        norm = np.linalg.norm(q, axis=-1, keepdims=True)
        safe = np.where(norm > 1e-6, q / np.maximum(norm, 1e-6), np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
        out[..., offset + 3 : offset + 7] = safe
        offset += 7 + int(ee_dim)
    return out


def _validate_wrench(arr: np.ndarray, target_dim: int) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim not in (1, 2) or arr.shape[-1] != target_dim or (arr.ndim == 2 and not arr.shape[0]):
        raise ValueError(f"Expected a wrench vector or nonempty history with {target_dim} axes, got {arr.shape}.")
    if not np.isfinite(arr).all():
        raise ValueError("Force observation contains non-finite values.")
    return arr


def extract_force_reading(observation: dict[str, Any], force_dim: int = 6) -> tuple[np.ndarray | None, bool]:
    """Extract either a pre-stacked history (H, D) or a single-step (D,) wrench vector.

    Returns ``(array_or_none, is_history)``.
    """
    for top_key in ("tactile_gripper_force", "tactile_suffix", "wrist_wrench_history"):
        if top_key in observation and observation[top_key] is not None:
            arr = np.asarray(observation[top_key], dtype=np.float32)
            if arr.ndim == 2:
                return _validate_wrench(arr, force_dim), True
            if arr.ndim == 1:
                return _validate_wrench(arr, force_dim), False

    for container_key in ("force", "tactile"):
        container = observation.get(container_key)
        if container is None:
            continue
        if isinstance(container, dict):
            for key in _FORCE_NESTED_KEYS:
                if key in container and container[key] is not None:
                    arr = np.asarray(container[key], dtype=np.float32)
                    if arr.ndim == 2:
                        return _validate_wrench(arr, force_dim), True
                    if arr.ndim == 1:
                        return _validate_wrench(arr, force_dim), False
        else:
            arr = np.asarray(container, dtype=np.float32)
            if arr.ndim == 2:
                return _validate_wrench(arr, force_dim), True
            if arr.ndim == 1:
                return _validate_wrench(arr, force_dim), False

    state = observation.get("state")
    if isinstance(state, dict):
        for key in _FORCE_NESTED_KEYS:
            if key in state and state[key] is not None:
                arr = np.asarray(state[key], dtype=np.float32)
                if arr.ndim == 2:
                    return _validate_wrench(arr, force_dim), True
                if arr.ndim == 1:
                    return _validate_wrench(arr, force_dim), False

    return None, False


def extract_image(observation: dict[str, Any], candidate_names: tuple[str, ...], *, required: bool = True):
    vision = observation.get("vision", {})
    if isinstance(vision, dict):
        for name in candidate_names:
            if name not in vision:
                continue
            image = vision[name]
            if isinstance(image, dict):
                for key in ("color", "rgb"):
                    if key in image and image[key] is not None:
                        return image[key]
            elif image is not None:
                return image
    for name in candidate_names:
        if name in observation and observation[name] is not None:
            return observation[name]
    if required:
        raise KeyError(f"Could not find any image for candidates: {candidate_names}")
    return None


def ensure_hwc_uint8(image: Any) -> np.ndarray:
    """Convert already-decoded RGB image array to a writable HWC uint8 numpy array."""
    arr = np.array(image, copy=True)
    if arr.ndim != 3:
        raise ValueError(f"Expected image ndim=3, got shape {arr.shape}")
    if np.issubdtype(arr.dtype, np.floating):
        arr = np.clip(arr, 0.0, 1.0)
        arr = (arr * 255.0).astype(np.uint8)
    elif arr.dtype != np.uint8:
        arr = arr.astype(np.uint8)
    if arr.shape[-1] in (1, 3):
        return arr
    if arr.shape[0] in (1, 3):
        return np.transpose(arr, (1, 2, 0)).copy()
    raise ValueError(f"Unsupported image shape: {arr.shape}")


class ForceHistoryBuffer:
    """Per-environment sliding ring buffer producing fixed (H, D) force history windows."""

    def __init__(
        self,
        history_len: int = 8,
        force_dim: int = 6,
        *,
        force_clip: float | None = None,
    ):
        self.history_len = int(history_len)
        self.force_dim = int(force_dim)
        self.force_clip = force_clip
        self._buffers: dict[int, deque[np.ndarray]] = {}

    def reset(self) -> None:
        self._buffers.clear()

    def _sanitize(self, vec: np.ndarray) -> np.ndarray:
        out = np.nan_to_num(np.asarray(vec, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        if self.force_clip is not None:
            out = np.clip(out, -float(self.force_clip), float(self.force_clip))
        return out

    def push_and_get(self, env_idx: int, reading: np.ndarray | None, *, is_history: bool = False) -> np.ndarray:
        if is_history and reading is not None:
            arr = self._sanitize(reading)
            if arr.shape[0] >= self.history_len:
                window = arr[-self.history_len :]
            else:
                pad_rows = np.repeat(arr[:1], self.history_len - arr.shape[0], axis=0)
                window = np.concatenate([pad_rows, arr], axis=0)
            self._buffers[env_idx] = deque([row.copy() for row in window], maxlen=self.history_len)
            return window.astype(np.float32, copy=False)

        if reading is None:
            sample = np.zeros((self.force_dim,), dtype=np.float32)
        else:
            sample = self._sanitize(reading)

        if env_idx not in self._buffers:
            self._buffers[env_idx] = deque([sample.copy() for _ in range(self.history_len)], maxlen=self.history_len)
        else:
            self._buffers[env_idx].append(sample.copy())

        return np.stack(list(self._buffers[env_idx]), axis=0).astype(np.float32, copy=False)


def _as_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        v = value.strip().lower()
        if v in ("true", "1", "yes", "on"):
            return True
        if v in ("false", "0", "no", "off", ""):
            return False
    return bool(value)


def _validate_control_dim_alignment(
    config: Any,
    train_config_name: str,
    action_type: str,
    ctrl_dim: int | None,
) -> None:
    if ctrl_dim is None:
        return
    model_cfg = getattr(config, "model", None)
    tactile_type = getattr(model_cfg, "tactile_type", None)
    effective_action_dim = getattr(model_cfg, "effective_action_dim", None)
    tactile_dim = int(getattr(model_cfg, "tactile_dim", 0) or 0)
    if (
        effective_action_dim is not None
        and tactile_type is not None
        and getattr(tactile_type, "name", None) == "EXPERT_HIS_C_FUT"
    ):
        expected_ctrl_dim = int(effective_action_dim) - tactile_dim
        if expected_ctrl_dim != ctrl_dim:
            raise ValueError(
                f"Train config {train_config_name!r} expects {expected_ctrl_dim}D control actions "
                f"(effective_action_dim={effective_action_dim}, tactile_dim={tactile_dim}), "
                f"which mismatches action_type={action_type!r} ctrl_dim={ctrl_dim}. "
                "Use a matching RoboLab config or env_cfg_type=None for raw array inference."
            )


class Model(ModelTemplate):
    """XPolicyLab adapter for force/tactile-aware Tabero-VTLA (Pi0 / Pi0.5)."""

    def __init__(self, model_cfg: dict[str, Any]):
        super().__init__()
        self.model_cfg = dict(model_cfg)
        self.train_config_name = model_cfg.get("train_config_name") or _DEFAULT_TRAIN_CONFIG
        self.task_name = model_cfg.get("task_name")
        self.action_type = model_cfg.get("action_type", "ee")
        self.robot_action_dim_info = (
            get_robot_action_dim_info(model_cfg["env_cfg_type"]) if model_cfg.get("env_cfg_type") is not None else None
        )
        self.ctrl_dim = _compute_ctrl_dim(self.action_type, self.robot_action_dim_info)
        self.force_history_len = int(model_cfg.get("force_history_len", 8))
        self.force_dim = int(model_cfg.get("force_dim", 6))
        self.force_clip = model_cfg.get("force_clip")
        self.debug_mode = os.environ.get("EVAL_ENV_TYPE") == "debug"
        self.use_tactile_suffix = _as_bool(model_cfg.get("use_tactile_suffix"), True)
        if self.train_config_name in _ROBOLAB_EE_FORCE_CONFIGS:
            if self.action_type != "ee":
                raise ValueError(f"{self.train_config_name} requires a single Franka arm with action_type=ee.")
            if self.robot_action_dim_info is not None and self.robot_action_dim_info != {"arm_dim": [7], "ee_dim": [1]}:
                raise ValueError(f"{self.train_config_name} requires a single Franka arm with action_type=ee.")
        if self.train_config_name == _GEAR_FORCE_CONFIG:
            if self.robot_action_dim_info != {"arm_dim": [7], "ee_dim": [1]}:
                raise ValueError(f"{_GEAR_FORCE_CONFIG} requires a single Franka arm with action_type=ee.")
            if not self.use_tactile_suffix:
                raise ValueError(f"{_GEAR_FORCE_CONFIG} requires {_GEAR_FORCE_SIGNAL} force observations.")

        self.force_buffer = ForceHistoryBuffer(
            history_len=self.force_history_len,
            force_dim=self.force_dim,
            force_clip=self.force_clip,
        )
        self.observation_window: dict[int, dict[str, Any]] | None = None
        self._latest_env_idx_list: list[int] = [0]

        self.policy = self.get_model(model_cfg=model_cfg)
        self.model = self.policy

    def get_model(self, model_cfg: dict[str, Any]):
        from openpi.policies import policy_config as _policy_config
        from openpi.shared import normalize as _normalize
        from openpi.training import config as _config

        train_config_name = model_cfg.get("train_config_name") or _DEFAULT_TRAIN_CONFIG
        repo_id = model_cfg.get("repo_id")
        norm_stats_path = model_cfg.get("norm_stats_path")
        model_root = _resolve_model_root(model_cfg)

        config = _config.get_config(train_config_name)
        _validate_control_dim_alignment(config, train_config_name, self.action_type, self.ctrl_dim)
        norm_stats = None
        if train_config_name == _GEAR_FORCE_CONFIG:
            data_config = config.data.create(config.assets_dirs, config.model)
            norm_stats_dir = _resolve_norm_stats_dir(model_root, repo_id or data_config.asset_id, norm_stats_path)
            if norm_stats_dir is None:
                raise FileNotFoundError(f"Gear normalization statistics not found under {model_root / 'assets'}.")
            norm_stats = _normalize.load(norm_stats_dir)
            _validate_gear_norm_stats(norm_stats, use_quantiles=data_config.use_quantile_norm)
        else:
            norm_stats_dir = _resolve_norm_stats_dir(model_root, repo_id, norm_stats_path)
            if norm_stats_dir is not None:
                norm_stats = _normalize.load(norm_stats_dir)

        return _policy_config.create_trained_policy(config, str(model_root), norm_stats=norm_stats)

    def _encode_single_obs(self, observation: dict[str, Any], env_idx: int) -> dict[str, Any]:
        prompt = observation.get("instruction") or observation.get("instructions") or observation.get("prompt") or ""
        if isinstance(prompt, (list, tuple)):
            prompt = str(prompt[0]) if prompt else ""

        if "images" in observation and "state" in observation and not isinstance(observation["state"], dict):
            state = np.array(observation["state"], dtype=np.float32, copy=True)
            imgs = observation["images"]
            base_img = ensure_hwc_uint8(imgs.get("cam_high", next(iter(imgs.values()))))
            wrist_raw = imgs.get("cam_left_wrist")
            right_raw = imgs.get("cam_right_wrist")
        else:
            if self.robot_action_dim_info is None:
                raise ValueError("env_cfg_type is required when encoding raw environment observations.")
            base_img = ensure_hwc_uint8(extract_image(observation, _BASE_CAM_CANDIDATES, required=True))
            wrist_raw = extract_image(observation, _LEFT_WRIST_CAM_CANDIDATES, required=False)
            right_raw = extract_image(observation, _RIGHT_WRIST_CAM_CANDIDATES, required=False)
            state = pack_robot_state(
                observation, self.action_type, self.robot_action_dim_info, source_type="obs"
            ).astype(np.float32, copy=True)

        encoded: dict[str, Any] = {
            "image": base_img,
            "state": state,
            "prompt": str(prompt),
        }
        if wrist_raw is not None:
            encoded["wrist_image"] = ensure_hwc_uint8(wrist_raw)
        if right_raw is not None:
            encoded["right_wrist_image"] = ensure_hwc_uint8(right_raw)

        if self.use_tactile_suffix:
            if self.train_config_name == _GEAR_FORCE_CONFIG:
                reading = observation.get("tactile_gripper_force")
                if (
                    observation.get("force_signal") != _GEAR_FORCE_SIGNAL
                    or reading is None
                ):
                    raise ValueError(f"Expected tactile_gripper_force with force_signal={_GEAR_FORCE_SIGNAL!r}.")
                reading = _validate_wrench(reading, self.force_dim)
                is_history = reading.ndim == 2
            else:
                force = observation.get("force")
                if isinstance(force, dict) and (frame := force.get("wrist_wrench_frame")) is not None:
                    if frame != _WRIST_WRENCH_FRAME:
                        raise ValueError(f"Expected wrist wrench in {_WRIST_WRENCH_FRAME!r}, got {frame!r}.")
                reading, is_history = extract_force_reading(observation, force_dim=self.force_dim)
                if reading is None and not self.debug_mode:
                    raise ValueError("Force-enabled Tabero requires a wrist wrench observation.")
            force_window = self.force_buffer.push_and_get(env_idx, reading, is_history=is_history)
            encoded["tactile_gripper_force"] = force_window

        return encoded

    def update_obs(self, obs):
        self.update_obs_batch([obs])

    def update_obs_batch(self, obs_list):
        env_indices = [int(obs.get("env_idx", index)) for index, obs in enumerate(obs_list)]
        if len(set(env_indices)) != len(env_indices):
            raise ValueError("Observation batch contains duplicate environment IDs.")
        self.observation_window = {
            env_idx: self._encode_single_obs(obs, env_idx) for obs, env_idx in zip(obs_list, env_indices)
        }
        self._latest_env_idx_list = env_indices

    def get_action(self, **kwargs):
        action_list = self.get_action_batch(env_idx_list=[self._latest_env_idx_list[0]], **kwargs)
        return action_list[0]

    def get_force_action(self, **kwargs):
        """Return pose, aperture and the two predicted 3D finger forces."""
        return self.get_action_batch(
            env_idx_list=[self._latest_env_idx_list[0]], force_position=True, **kwargs,
        )[0]

    def get_action_batch(self, env_idx_list=None, *, force_position=False, **kwargs):
        if self.train_config_name == _GEAR_FORCE_CONFIG and not force_position:
            raise ValueError("Use get_force_action for the TaBERO gear policy to retain the finger-force targets.")
        if self.observation_window is None:
            raise AssertionError("update_obs or update_obs_batch first!")

        env_idx_list = self._latest_env_idx_list if env_idx_list is None else env_idx_list
        action_list = []

        missing = [env_idx for env_idx in env_idx_list if env_idx not in self.observation_window]
        if missing:
            raise ValueError(f"No observation for environment IDs {missing}.")
        for env_idx in env_idx_list:
            single_observation = self.observation_window[env_idx]
            raw_actions = np.asarray(self.policy.infer(single_observation, **kwargs)["actions"], dtype=np.float32)
            if raw_actions.ndim == 1:
                raw_actions = raw_actions[None, :]
            if raw_actions.ndim != 2:
                raise ValueError(f"Policy returned actions with shape {raw_actions.shape}; expected (horizon, dim).")
            if raw_actions.shape[0] == 0:
                raise ValueError("Policy returned an empty action chunk.")

            if self.robot_action_dim_info is None or self.ctrl_dim is None:
                if force_position:
                    raise ValueError("Force-position actions require a configured robot action layout.")
                action_list.append(raw_actions)
                continue

            required_dim = self.ctrl_dim + (6 if force_position else 0)
            if raw_actions.shape[-1] < required_dim:
                raise ValueError(
                    f"Policy action width {raw_actions.shape[-1]} is smaller than {required_dim}."
                )
            ctrl_actions = raw_actions[:, : self.ctrl_dim]

            if self.action_type == "ee":
                ctrl_actions = _normalize_ee_quaternions(ctrl_actions, self.robot_action_dim_info)

            unpacked = unpack_robot_state(
                ctrl_actions,
                self.action_type,
                self.robot_action_dim_info,
                source_type="obs",
            )
            if force_position:
                pred_f = raw_actions[:, self.ctrl_dim : required_dim]
                if not np.isfinite(pred_f).all():
                    raise ValueError("Policy returned non-finite predicted finger forces.")
                for step_dict, force_vec in zip(unpacked, pred_f, strict=True):
                    step_dict["predicted_force"] = force_vec
            action_list.append(unpacked)

        return action_list

    def reset(self):
        self.observation_window = None
        self._latest_env_idx_list = [0]
        self.force_buffer.reset()

    def reset_obsrvationwindows(self):
        self.reset()
