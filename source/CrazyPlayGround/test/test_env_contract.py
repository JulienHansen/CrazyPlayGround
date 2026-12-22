"""Contract of every registered env: gym ID, spaces, plain reset/step, and the setpoint each mode sends.

Defaults reproduce the plain task: the observation is the clean frame, the controller gets the
command of this very step, and nothing is added to the controller's wrench.

Run (from the repo root, needs Isaac Sim and a GPU):
    python -m pytest source/CrazyPlayGround/test/test_env_contract.py -v
"""

from isaaclab.app import AppLauncher

simulation_app = AppLauncher(headless=True).app

import gymnasium as gym  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from sim_helpers import ENVS, HoveringEnv, TrackingEnv, frame, make_env, rand_cmd, start  # noqa: E402

IDS = [e[0] for e in ENVS]


@pytest.mark.parametrize("gym_id, cfg_cls, env_cls, action_dim, frame_dim", ENVS, ids=IDS)
def test_gym_id_points_at_cfg(gym_id, cfg_cls, env_cls, action_dim, frame_dim):
    spec = gym.spec(gym_id)
    assert spec.entry_point.endswith(f":{env_cls.__name__}")
    assert spec.kwargs["env_cfg_entry_point"].endswith(f":{cfg_cls.__name__}")


@pytest.mark.parametrize("gym_id, cfg_cls, env_cls, action_dim, frame_dim", ENVS, ids=IDS)
def test_plain_reset_step(gym_id, cfg_cls, env_cls, action_dim, frame_dim):
    env = make_env(cfg_cls)
    try:
        assert isinstance(env, env_cls)
        assert env.single_action_space.shape == (action_dim,)
        assert env.single_observation_space["policy"].shape == (frame_dim,)
        obs, f0 = start(env)
        torch.testing.assert_close(obs["policy"], f0)
        b = env._body_id[0]
        for _ in range(3):
            a = rand_cmd(env)
            obs, reward, *_ = env.step(a)
            torch.testing.assert_close(obs["policy"], frame(env))  # no noise, no stacking
            if isinstance(env, HoveringEnv):
                torch.testing.assert_close(env.true_state, frame(env))
            torch.testing.assert_close(env._actions, a)  # no latency: the command of this step
            assert torch.isfinite(reward).all()
            env._apply_action()
            # the body gets exactly the controller output: no wind, no actuation scaling
            assert not env._robot.instantaneous_wrench_composer.active
            permanent = env._robot.permanent_wrench_composer
            torch.testing.assert_close(permanent.composed_force_as_torch[:, b], env._thrust[:, 0])
            torch.testing.assert_close(permanent.composed_torque_as_torch[:, b], env._moment[:, 0])
        if isinstance(env, TrackingEnv):
            assert "data_record" not in env.extras  # record_states is off by default
    finally:
        env.close()


@pytest.mark.parametrize("gym_id, cfg_cls, env_cls, action_dim, frame_dim", ENVS, ids=IDS)
def test_setpoint_per_mode(gym_id, cfg_cls, env_cls, action_dim, frame_dim):
    """Action -> setpoint of the mode's PID loop. Actuation scaling is on: the setpoints stay nominal."""
    env = make_env(cfg_cls, thrust_scale_range=(0.8, 1.2), torque_scale_range=(0.8, 1.2))
    try:
        start(env)
        cfg = env.cfg
        pos_before = env._robot.data.root_pos_w.clone()
        a = rand_cmd(env, scale=1.5)  # partly out of range
        env._pre_physics_step(a)
        a = a.clamp(-1.0, 1.0)
        mode = cfg.control_mode
        if mode == "position":
            torch.testing.assert_close(env._target_pos, pos_before + a * cfg.max_position_delta)
        elif mode == "velocity":
            torch.testing.assert_close(env._ref_vel, a * cfg.max_velocity)
        elif mode == "attitude":
            torch.testing.assert_close(env._att_ref[:, :2], a[:, :2] * cfg.max_roll_pitch)
            assert not env._att_ref[:, 2].any()
            torch.testing.assert_close(env._yaw_rate_ref[:, 0], a[:, 2] * cfg.max_yaw_rate)
        else:
            torch.testing.assert_close(env._rate_ref, a[:, :3] * cfg.max_body_rate)
        if action_dim == 4:
            # Hovering maps [-1, 1] onto [T_min, T_max]; Tracking maps [0, 1] and clamps a < 0 to T_min
            thrust_norm = (a[:, 3] + 1.0) / 2.0 if isinstance(env, HoveringEnv) else a[:, 3].clamp(0.0, 1.0)
            thrust = env._min_thrust + thrust_norm * (env._max_thrust - env._min_thrust)
            torch.testing.assert_close(env._thrust_pwm[:, 0] * env._ctrl.thrust_cmd_scale, thrust)
    finally:
        env.close()
