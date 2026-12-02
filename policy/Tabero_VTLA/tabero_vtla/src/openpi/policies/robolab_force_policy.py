"""Force-aware policy transforms for RoboLab2 / XPolicyLab Tabero-VTLA integration."""

from __future__ import annotations

import dataclasses

import einops
import numpy as np

from openpi import transforms
from openpi.models import model as _model
from openpi.policies.libero_policy import TaberoTacForceEncInputs


def _parse_image(image) -> np.ndarray:
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = np.clip(image, 0.0, 1.0)
        image = (255.0 * image).astype(np.uint8)
    if image.ndim == 3 and image.shape[0] == 3 and image.shape[-1] != 3:
        image = einops.rearrange(image, "c h w -> h w c")
    return image


def _first_present(data: dict, keys: tuple[str, ...]):
    for key in keys:
        if key in data and data[key] is not None:
            return data[key]
    return None


def _build_robolab_inputs(
    data: dict,
    model_type: _model.ModelType,
    *,
    tactile_target_key: str,
    tactile_source_keys: tuple[str, ...],
) -> dict:
    images_dict = data.get("images") if isinstance(data.get("images"), dict) else {}

    base_raw = _first_present(
        data, ("image", "observation/image", "exterior_image_1_left", "cam_high")
    )
    if base_raw is None:
        base_raw = _first_present(images_dict, ("cam_high", "base_0_rgb", "exterior_image_1_left"))
    if base_raw is None:
        raise KeyError("RoboLabForceInputs could not find base image in data.")
    base_image = _parse_image(base_raw)

    wrist_raw = _first_present(
        data, ("wrist_image", "observation/wrist_image", "wrist_image_left", "cam_left_wrist")
    )
    if wrist_raw is None:
        wrist_raw = _first_present(images_dict, ("cam_left_wrist", "left_wrist_0_rgb", "wrist_image_left"))
    if wrist_raw is None:
        wrist_image = np.zeros_like(base_image)
        wrist_mask = np.True_ if model_type == _model.ModelType.PI0_FAST else np.False_
    else:
        wrist_image = _parse_image(wrist_raw)
        wrist_mask = np.True_

    right_raw = _first_present(
        data,
        ("right_wrist_image", "observation/right_wrist_image", "exterior_image_2_left", "cam_right_wrist"),
    )
    if right_raw is None:
        right_raw = _first_present(
            images_dict, ("cam_right_wrist", "right_wrist_0_rgb", "exterior_image_2_left")
        )
    if right_raw is None:
        right_image = np.zeros_like(base_image)
        right_mask = np.True_ if model_type == _model.ModelType.PI0_FAST else np.False_
    else:
        right_image = _parse_image(right_raw)
        right_mask = np.True_

    state = np.asarray(data["state"], dtype=np.float32)

    inputs = {
        "state": state,
        "image": {
            "base_0_rgb": base_image,
            "left_wrist_0_rgb": wrist_image,
            "right_wrist_0_rgb": right_image,
        },
        "image_mask": {
            "base_0_rgb": np.True_,
            "left_wrist_0_rgb": wrist_mask,
            "right_wrist_0_rgb": right_mask,
        },
    }

    force_hist = _first_present(data, tactile_source_keys)
    if force_hist is None:
        raise KeyError(f"Expected force history in one of {tactile_source_keys}.")
    inputs[tactile_target_key] = np.asarray(force_hist, dtype=np.float32)

    if "actions" in data:
        inputs["actions"] = np.asarray(data["actions"], dtype=np.float32)

    if "prompt" in data:
        inputs["prompt"] = data["prompt"]

    return inputs


@dataclasses.dataclass(frozen=True)
class RoboLabForceInputs(transforms.DataTransformFn):
    """Map multi-view RGB, robot state, and 6-DoF wrench history into tactile_suffix inputs.

    Supports both LeRobot dataset samples and live XPolicyLab WebSocket inference dicts:
    - Base image: ``image`` / ``cam_high`` / ``exterior_image_1_left`` -> ``base_0_rgb``
    - Left/primary wrist image: ``wrist_image`` / ``cam_left_wrist`` / ``wrist_image_left`` -> ``left_wrist_0_rgb``
    - Optional right/second scene image: ``right_wrist_image`` / ``cam_right_wrist`` /
      ``exterior_image_2_left`` -> ``right_wrist_0_rgb``
    - Force history (``[H, 6]``) maps to ``tactile_suffix``.
    """

    model_type: _model.ModelType

    def __call__(self, data: dict) -> dict:
        return _build_robolab_inputs(
            data,
            self.model_type,
            tactile_target_key="tactile_suffix",
            tactile_source_keys=("tactile_gripper_force", "tactile_suffix", "wrist_wrench_history"),
        )


@dataclasses.dataclass(frozen=True)
class RoboLabForcePrefixInputs(TaberoTacForceEncInputs):
    """Map RoboLab multi-view RGB, state, and 6D finger-force history into native tactile_prefix."""

    def __call__(self, data: dict) -> dict:
        return _build_robolab_inputs(
            data,
            self.model_type,
            tactile_target_key="tactile_prefix",
            tactile_source_keys=("tactile_gripper_force", "tactile_prefix"),
        )


@dataclasses.dataclass(frozen=True)
class RoboLabForceOutputs(transforms.DataTransformFn):
    """Return the eight Franka control values and six force targets."""

    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"][:, :14])}
