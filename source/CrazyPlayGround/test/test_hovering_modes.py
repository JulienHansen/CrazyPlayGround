"""Checks shared by the four hovering control modes (one HoveringEnv, four config subclasses):
spaces, the setpoint each mode sends to the cascade PID, history and latency sizes, and the gym IDs.

Run (conda env DragonFly, from CrazyPlayGround/):
    python -m pytest source/CrazyPlayGround/test/test_hovering_modes.py -v
"""

from isaaclab.app import AppLauncher

simulation_app = AppLauncher(headless=True).app

import gymnasium as gym  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

import omni.usd  # noqa: E402

import CrazyPlayGround.tasks.direct.hovering  # noqa: E402, F401  (registers the gym IDs)
from CrazyPlayGround.tasks.direct.hovering.hovering_env import (  # noqa: E402
    AttHoveringEnvCfg,
    HoveringEnv,
    PosHoveringEnvCfg,
    RateHoveringEnvCfg,
    VelHoveringEnvCfg,
)

N = 4
# cfg class, gym ID, action dim, frame dim
MODES = [
    (PosHoveringEnvCfg, "Pos-Hovering", 3, 6),
    (VelHoveringEnvCfg, "Vel-Hovering", 3, 6),
    (AttHoveringEnvCfg, "Att-Hovering", 4, 18),
    (RateHoveringEnvCfg, "Rate-Hovering", 4, 18),
]


def make_env(cfg_cls, **knobs) -> HoveringEnv:
    omni.usd.get_context().new_stage()
    cfg = cfg_cls()
    cfg.scene.num_envs = N
    cfg.debug_vis = False
    for key, value in knobs.items():  # set after the cfg is built, as Hydra does
        setattr(cfg, key, value)
    return HoveringEnv(cfg)


@pytest.mark.parametrize("cfg_cls, gym_id, action_dim, frame_dim", MODES)
def test_gym_id_points_at_mode_cfg(cfg_cls, gym_id, action_dim, frame_dim):
    spec = gym.spec(gym_id)
    assert spec.entry_point.endswith("hovering_env:HoveringEnv")
    assert spec.kwargs["env_cfg_entry_point"].endswith(f"hovering_env:{cfg_cls.__name__}")


@pytest.mark.parametrize("cfg_cls, gym_id, action_dim, frame_dim", MODES)
def test_spaces_and_one_step(cfg_cls, gym_id, action_dim, frame_dim):
    k, m = 2, 3
    env = make_env(cfg_cls, obs_input_hist=k, action_input_hist=m)
    try:
        assert env.single_action_space.shape == (action_dim,)
        assert env.single_observation_space["policy"].shape == (frame_dim * k + action_dim * m,)
        obs, _ = env.reset()
        assert obs["policy"].shape == (N, frame_dim * k + action_dim * m)
        # empty action slots hold the fill in every mode
        assert torch.all(obs["policy"][:, frame_dim * k :] == env.cfg.history_fill_value)
        a = torch.empty(N, action_dim, device=env.device).uniform_(-1.0, 1.0)
        obs, reward, *_ = env.step(a)
        assert torch.isfinite(obs["policy"]).all() and torch.isfinite(reward).all()
        assert torch.isfinite(env._thrust).all() and torch.isfinite(env._moment).all()
    finally:
        env.close()


@pytest.mark.parametrize("cfg_cls, gym_id, action_dim, frame_dim", MODES)
def test_setpoint_per_mode(cfg_cls, gym_id, action_dim, frame_dim):
    env = make_env(cfg_cls)
    try:
        env.reset()
        env.episode_length_buf[:] = 0
        cfg = env.cfg
        a = torch.empty(N, action_dim, device=env.device).uniform_(-1.0, 1.0)
        pos_before = env._robot.data.root_pos_w.clone()
        env._pre_physics_step(a * 1.5)  # out of range: clamped to [-1, 1]
        a = (a * 1.5).clamp(-1.0, 1.0)
        if cfg.control_mode == "position":
            torch.testing.assert_close(env._target_pos, pos_before + a * cfg.max_position_delta)
        elif cfg.control_mode == "velocity":
            torch.testing.assert_close(env._ref_vel, a * cfg.max_velocity)
        elif cfg.control_mode == "attitude":
            torch.testing.assert_close(env._att_ref[:, :2], a[:, :2] * cfg.max_roll_pitch)
            assert not env._att_ref[:, 2].any()
            torch.testing.assert_close(env._yaw_rate_ref[:, 0], a[:, 2] * cfg.max_yaw_rate)
        else:
            torch.testing.assert_close(env._rate_ref, a[:, :3] * cfg.max_body_rate)
        if cfg.control_mode in ("attitude", "body_rate"):
            thrust = env._min_thrust + (a[:, 3] + 1.0) / 2.0 * (env._max_thrust - env._min_thrust)
            torch.testing.assert_close(env._thrust_pwm[:, 0] * env._ctrl.thrust_cmd_scale, thrust)
    finally:
        env.close()


@pytest.mark.parametrize("cfg_cls", [PosHoveringEnvCfg, VelHoveringEnvCfg, AttHoveringEnvCfg, RateHoveringEnvCfg])
def test_latency_hold_in_every_mode(cfg_cls):
    d = 2
    env = make_env(cfg_cls, action_latency_steps=d)
    try:
        env.reset()
        env.episode_length_buf[:] = 0
        for t in range(1, d + 2):
            env.step(torch.full((N, env.cfg.action_space), 0.5, device=env.device))
            assert env._hold_cmd.all() == (t <= d)
    finally:
        env.close()


@pytest.mark.parametrize(
    "cfg_cls, knobs",
    [
        (PosHoveringEnvCfg, {"max_position_delta": 0.0}),
        (VelHoveringEnvCfg, {"max_velocity": 0.0}),
        (AttHoveringEnvCfg, {"max_roll_pitch": 0.0}),
        (AttHoveringEnvCfg, {"min_thrust_scale": 1.2}),
        (RateHoveringEnvCfg, {"max_body_rate": -1.0}),
        (VelHoveringEnvCfg, {"control_mode": "thrust"}),
    ],
)
def test_invalid_mode_knobs_raise(cfg_cls, knobs):
    with pytest.raises(ValueError):
        make_env(cfg_cls, **knobs)
