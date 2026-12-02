"""Unit and WebSocket round-trip tests for XPolicyLab.policy.Tabero_VTLA."""

from __future__ import annotations

import asyncio
from pathlib import Path
import socket
import sys
from types import SimpleNamespace

import numpy as np
import pytest

_XPL_ROOT = Path(__file__).resolve().parents[1]
_PARENT_ROOT = _XPL_ROOT.parent
for p in (str(_PARENT_ROOT), str(_XPL_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from XPolicyLab.client_server.ws.model_client import WsModelClient
from XPolicyLab.client_server.ws.model_server import PolicyServer, PolicyServerConfig
from XPolicyLab.policy.Tabero_VTLA.model import (
    ForceHistoryBuffer,
    Model,
    _normalize_ee_quaternions,
    _resolve_model_root,
    _resolve_norm_stats_dir,
    _validate_control_dim_alignment,
    _validate_gear_norm_stats,
    extract_force_reading,
)


def test_checkpoint_selection_uses_complete_exact_steps(tmp_path):
    (tmp_path / "2000" / "params").mkdir(parents=True)
    (tmp_path / "4200.orbax-checkpoint-tmp-0" / "params").mkdir(parents=True)
    assert _resolve_model_root({"model_path": str(tmp_path)}).name == "2000"
    assert _resolve_model_root({"model_path": str(tmp_path), "checkpoint_num": 2000}).name == "2000"
    with pytest.raises(FileNotFoundError, match="step 0"):
        _resolve_model_root({"model_path": str(tmp_path), "checkpoint_num": 0})


def test_checkpoint_lookup_by_training_config_and_experiment(tmp_path, monkeypatch):
    monkeypatch.setattr("XPolicyLab.policy.Tabero_VTLA.model._CHECKPOINTS_DIR", tmp_path)
    checkpoint = tmp_path / "pi05_lora_robolab_tacforce" / "RoboLab-gear-franka_single-ee-0" / "2000"
    (checkpoint / "params").mkdir(parents=True)
    assert _resolve_model_root({
        "bench_name": "RoboLab", "ckpt_name": "gear", "env_cfg_type": "franka_single",
        "action_type": "ee", "seed": 0, "train_config_name": "pi05_lora_robolab_tacforce",
    }) == checkpoint


def test_gear_normalization_requires_prefix_statistics():
    def stats(width):
        return SimpleNamespace(mean=np.zeros(width), std=np.ones(width), q01=-np.ones(width), q99=np.ones(width))

    common = {"state": stats(8), "actions": stats(14)}
    with pytest.raises(ValueError, match="tactile_prefix"):
        _validate_gear_norm_stats({**common, "tactile_suffix": stats(6)}, use_quantiles=True)
    _validate_gear_norm_stats({**common, "tactile_prefix": stats(6)}, use_quantiles=True)


class _DummyForcePolicy:
    """Deterministic stand-in verifying finger-force history and 14D outputs."""

    def __init__(self, horizon: int = 15, out_dim: int = 14):
        self.horizon = horizon
        self.out_dim = out_dim
        self.seen_observations: list[dict] = []

    def infer(self, obs: dict, **kwargs) -> dict:
        self.seen_observations.append(obs)
        actions = np.zeros((self.horizon, self.out_dim), dtype=np.float32)
        # Encode a detectable offset from the force history mean into action x.
        tac = obs.get("tactile_gripper_force")
        fx = float(np.mean(tac[:, 0])) if tac is not None else 0.0
        actions[:, 0] = 0.45 + 0.001 * fx
        actions[:, 1] = 0.02
        actions[:, 2] = 0.15
        # Intentionally unnormalized & negative-w quaternion to test normalization
        actions[:, 3:7] = np.array([-2.0, 0.0, 0.0, 0.0], dtype=np.float32)
        actions[:, 7] = 1.0
        if self.out_dim >= 14:
            actions[:, 8:14] = np.array([1.0, -2.0, 3.0, 0.1, -0.2, 0.3], dtype=np.float32)
        return {"actions": actions}


def _make_dummy_model(monkeypatch, *, use_tactile_suffix: bool = True, out_dim: int = 14):
    dummy = _DummyForcePolicy(horizon=15, out_dim=out_dim)
    monkeypatch.setattr(Model, "get_model", lambda self, model_cfg: dummy)
    monkeypatch.setattr(
        "XPolicyLab.policy.Tabero_VTLA.model.get_robot_action_dim_info",
        lambda env_cfg_type: {"arm_dim": [7], "ee_dim": [1]},
    )
    model = Model(
        {
            "task_name": "gear_shaft",
            "env_cfg_type": "franka_single",
            "action_type": "ee",
            "use_tactile_suffix": use_tactile_suffix,
            "force_history_len": 8,
            "force_dim": 6,
            "force_clip": 50.0,
        }
    )
    return model, dummy


def _sample_obs(fx: float | None = 5.0, *, readonly_img: bool = False) -> dict:
    img = np.full((64, 64, 3), 128, dtype=np.uint8)
    if readonly_img:
        img.setflags(write=False)
    obs = {
        "env_idx": 0,
        "instruction": "Insert gear onto shaft",
        "vision": {
            "cam_high": {"color": img},
            "cam_left_wrist": {"color": img},
            "cam_right_wrist": {"color": img},
        },
        "state": {
            "ee_pose": np.array([0.44, 0.0, 0.30, 1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            "ee_joint_state": np.array([1.0], dtype=np.float32),
        },
    }
    if fx is not None:
        obs["force"] = {"wrist_wrench": np.array([fx, -1.0, -9.8, 0.1, -0.2, 0.05], dtype=np.float32)}
    return obs


def test_force_history_buffer_ring():
    buf = ForceHistoryBuffer(history_len=4, force_dim=6, force_clip=20.0)
    w0 = buf.push_and_get(0, np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    assert w0.shape == (4, 6)
    np.testing.assert_array_equal(w0[:, 0], [1.0] * 4)

    w1 = buf.push_and_get(0, np.array([3.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    np.testing.assert_array_equal(w1[:, 0], [1.0, 1.0, 1.0, 3.0])

    buf.reset()
    w_missing = buf.push_and_get(0, None)
    assert w_missing.shape == (4, 6)
    assert np.allclose(w_missing, 0.0)


def test_extract_force_reading_variants():
    arr, is_hist = extract_force_reading({"force": {"wrist_wrench": np.ones(6)}})
    assert not is_hist and arr.shape == (6,)

    arr2, is_hist2 = extract_force_reading({"tactile_gripper_force": np.ones((8, 6))})
    assert is_hist2 and arr2.shape == (8, 6)

    arr3, is_hist3 = extract_force_reading({"state": {"ee_pose": np.zeros(7)}})
    assert arr3 is None and not is_hist3


def test_model_force_pipeline_and_episode_reset(monkeypatch):
    model, dummy = _make_dummy_model(monkeypatch, use_tactile_suffix=True, out_dim=14)

    model.update_obs(_sample_obs(fx=10.0, readonly_img=True))
    chunk1 = model.get_action()
    assert len(chunk1) == 15
    assert set(chunk1[0].keys()) == {"ee_pose", "ee_joint_state"}
    assert chunk1[0]["ee_pose"].shape == (7,)
    # Quaternion normalized to unit norm (preserves continuous hemisphere without sign flips near qw≈0)
    assert np.allclose(np.linalg.norm(chunk1[0]["ee_pose"][3:7]), 1.0, atol=1e-5)
    assert np.allclose(chunk1[0]["ee_pose"][3:7], [-1.0, 0.0, 0.0, 0.0], atol=1e-5)
    assert np.isclose(chunk1[0]["ee_pose"][0], 0.46, atol=1e-5)
    force_chunk = model.get_force_action()
    assert np.stack([step["predicted_force"] for step in force_chunk]).shape == (15, 6)

    model.reset()
    with pytest.raises(ValueError, match="requires a wrist wrench"):
        model.update_obs(_sample_obs(fx=None))
    wrong_frame = _sample_obs()
    wrong_frame["force"]["wrist_wrench_frame"] = "tcp"
    with pytest.raises(ValueError, match="robot_root"):
        model.update_obs(wrong_frame)

    # An explicit zero wrench in the new episode starts a fresh history.
    zero = _sample_obs(fx=None)
    zero["force"] = {"wrist_wrench": np.zeros(6), "wrist_wrench_frame": "robot_root"}
    model.update_obs(zero)
    chunk2 = model.get_action()
    assert np.isclose(chunk2[0]["ee_pose"][0], 0.45, atol=1e-5)
    assert dummy.seen_observations[-1]["tactile_gripper_force"].shape == (8, 6)
    assert np.allclose(dummy.seen_observations[-1]["tactile_gripper_force"], 0.0)


def test_native_prefix_config_requires_finger_pad_signal(monkeypatch):
    model, _ = _make_dummy_model(monkeypatch, use_tactile_suffix=True, out_dim=14)
    config = {**model.model_cfg, "train_config_name": "pi05_lora_robolab_tacforce"}
    with pytest.raises(ValueError, match="action_type=ee"):
        Model({**config, "action_type": "joint"})
    gear = Model(config)
    with pytest.raises(ValueError, match="franka_pad_xyz_newton_v1"):
        gear.update_obs(_sample_obs())
    obs = _sample_obs(fx=None)
    obs.update(tactile_gripper_force=np.zeros(6), force_signal="franka_pad_xyz_newton_v1")
    gear.update_obs(obs)
    assert gear.get_force_action()[0]["predicted_force"].shape == (6,)
    with pytest.raises(ValueError, match="get_force_action"):
        gear.get_action()


def test_batch_lookup_respects_environment_ids(monkeypatch):
    model, _ = _make_dummy_model(monkeypatch)
    model.update_obs_batch([dict(_sample_obs(fx=10.0), env_idx=2), dict(_sample_obs(fx=20.0), env_idx=5)])
    assert np.isclose(model.get_action_batch([5])[0][0]["ee_pose"][0], 0.47)
    chunks = model.get_action_batch([5, 2])
    np.testing.assert_allclose([chunk[0]["ee_pose"][0] for chunk in chunks], [0.47, 0.46])
    with pytest.raises(ValueError, match="No observation"):
        model.get_action_batch([3])


def test_normalize_ee_quaternions():
    a = np.array([[0.1, 0.2, 0.3, -3.0, 4.0, 0.0, 0.0, 1.0]], dtype=np.float32)
    out = _normalize_ee_quaternions(a, {"arm_dim": [7], "ee_dim": [1]})
    q = out[0, 3:7]
    assert np.isclose(np.linalg.norm(q), 1.0, atol=1e-5)
    assert np.allclose(q, [-0.6, 0.8, 0.0, 0.0], atol=1e-5)


def test_ws_server_roundtrip_with_force(monkeypatch):
    model, _ = _make_dummy_model(monkeypatch, use_tactile_suffix=True, out_dim=14)

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    async def _run():
        server = PolicyServer(
            model=model,
            config=PolicyServerConfig(host="127.0.0.1", port=port),
        )
        await server.start()
        try:
            def _sync_client():
                client = WsModelClient(
                    url=f"ws://127.0.0.1:{port}",
                    evaluation_id="eval-force-test",
                    trial_id="trial-0",
                )
                try:
                    client.call("reset")
                    client.call("update_obs", obs=_sample_obs(fx=20.0))
                    return client.call("get_action")
                finally:
                    client.close()

            chunk = await asyncio.to_thread(_sync_client)
            assert len(chunk) == 15
            assert np.isclose(chunk[0]["ee_pose"][0], 0.47, atol=1e-5)
        finally:
            await server.stop()

    asyncio.run(_run())


def test_robolab_prefix_inputs_and_quaternion_delta_roundtrip():
    tabero_src = _XPL_ROOT / "policy" / "Tabero_VTLA" / "tabero_vtla" / "src"
    if str(tabero_src) not in sys.path:
        sys.path.insert(0, str(tabero_src))

    import dataclasses
    from openpi import transforms as _transforms
    from openpi.models import model as _openpi_model
    from openpi.policies.libero_policy import TaberoTacForceEncInputs
    from openpi.policies.robolab_force_policy import RoboLabForcePrefixInputs
    from openpi.shared import normalize as _normalize
    from openpi.training import config as _openpi_config

    assert dataclasses.is_dataclass(RoboLabForcePrefixInputs)
    assert issubclass(RoboLabForcePrefixInputs, TaberoTacForceEncInputs)

    tf = RoboLabForcePrefixInputs(_openpi_model.ModelType.PI05)
    float_img = np.full((3, 16, 16), 1.5, dtype=np.float32)
    out = tf(
        {
            "image": float_img,
            "right_wrist_image": np.full((16, 16, 3), -0.2, dtype=np.float32),
            "state": np.array([0.4, -0.1, 0.2, -0.01, 0.707, 0.707, 0.01, 0.8], dtype=np.float64),
            "tactile_gripper_force": np.ones((8, 6), dtype=np.float64) * -5.0,
            "actions": np.zeros((50, 14), dtype=np.float64),
            "prompt": "insert gear",
        }
    )
    assert out["image"]["base_0_rgb"].shape == (16, 16, 3)
    assert out["image"]["base_0_rgb"].dtype == np.uint8 and np.all(out["image"]["base_0_rgb"] == 255)
    assert out["image_mask"]["left_wrist_0_rgb"] == np.False_
    assert np.all(out["image"]["left_wrist_0_rgb"] == 0)
    assert out["image_mask"]["right_wrist_0_rgb"] == np.True_
    assert np.all(out["image"]["right_wrist_0_rgb"] == 0)
    assert out["state"].dtype == np.float32
    assert out["tactile_prefix"].dtype == np.float32 and out["tactile_prefix"].shape == (8, 6)
    assert out["actions"].dtype == np.float32

    cfg = _openpi_config.get_config("pi05_lora_robolab_tacforce")
    data_cfg = cfg.data.create(cfg.assets_dirs, cfg.model)
    raw_state = np.array([0.45, -0.05, 0.18, -0.02, 0.70, 0.71, -0.01, 0.75], dtype=np.float32)
    raw_actions = np.tile(
        np.array([0.47, -0.02, 0.15, -0.03, 0.69, 0.72, 0.00, 0.60, 0.1, -0.2, -12.0, 0.2, 0.1, -11.5], dtype=np.float32),
        (50, 1),
    )
    sample = {
        "image": np.zeros((16, 16, 3), dtype=np.uint8),
        "wrist_image": np.zeros((16, 16, 3), dtype=np.uint8),
        "right_wrist_image": np.zeros((16, 16, 3), dtype=np.uint8),
        "state": raw_state.copy(),
        "tactile_gripper_force": np.ones((8, 6), dtype=np.float32),
        "actions": raw_actions.copy(),
        "prompt": "insert gear",
    }
    transformed = _transforms.compose(data_cfg.data_transforms.inputs)(sample)
    np.testing.assert_allclose(transformed["actions"][:, :3], raw_actions[:, :3] - raw_state[:3], atol=1e-6)
    np.testing.assert_allclose(transformed["actions"][:, 3:], raw_actions[:, 3:], atol=1e-6)

    norm_stats = {
        "state": _normalize.NormStats(mean=np.zeros(8), std=np.ones(8), q01=np.full(8, -1.0), q99=np.full(8, 1.0)),
        "actions": _normalize.NormStats(mean=np.zeros(14), std=np.ones(14), q01=np.full(14, -20.0), q99=np.full(14, 20.0)),
        "tactile_prefix": _normalize.NormStats(mean=np.zeros(6), std=np.ones(6), q01=np.full(6, -20.0), q99=np.full(6, 20.0)),
    }
    normed = _transforms.Normalize(norm_stats, use_quantiles=True)(transformed)
    padded = _transforms.PadStatesAndActions(32)(normed)
    unnormed = _transforms.Unnormalize({k: norm_stats[k] for k in ("state", "actions")}, use_quantiles=True)(
        {"state": padded["state"], "actions": padded["actions"]}
    )
    recovered = _transforms.compose(data_cfg.data_transforms.outputs)(unnormed)
    assert recovered["actions"].shape == (50, 14)
    np.testing.assert_allclose(recovered["actions"], raw_actions, atol=1e-5)


def test_ee_config_guards_and_norm_stats_precedence(monkeypatch, tmp_path):
    model, _ = _make_dummy_model(monkeypatch, use_tactile_suffix=True, out_dim=14)

    for cfg_name in ("pi05_lora_robolab_force", "pi05_lora_robolab_tabero_enc", "pi05_lora_robolab_tacforce"):
        with pytest.raises(ValueError, match="action_type=ee"):
            Model({**model.model_cfg, "train_config_name": cfg_name, "action_type": "joint"})

    upstream_cfg = SimpleNamespace(
        model=SimpleNamespace(
            tactile_type=SimpleNamespace(name="EXPERT_HIS_C_FUT"),
            effective_action_dim=13,
            tactile_dim=6,
        )
    )
    with pytest.raises(ValueError, match="expects 7D control actions"):
        _validate_control_dim_alignment(upstream_cfg, "pi05_lora_tacforce_tabero", "ee", 8)
    _validate_control_dim_alignment(upstream_cfg, "pi05_lora_tacforce_tabero", "ee", None)

    ckpt_assets = tmp_path / "ckpt" / "assets" / "robolab" / "gear"
    ckpt_assets.mkdir(parents=True)
    (ckpt_assets / "norm_stats.json").write_text("{}")
    custom_stats = tmp_path / "custom_stats"
    custom_stats.mkdir()
    (custom_stats / "norm_stats.json").write_text("{}")
    assert _resolve_norm_stats_dir(tmp_path / "ckpt", "robolab/gear", str(custom_stats)) == custom_stats.resolve()
