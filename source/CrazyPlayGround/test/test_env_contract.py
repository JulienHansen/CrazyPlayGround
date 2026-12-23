"""Contract of every registered env: gym ID, spaces, plain reset/step, the setpoint each mode sends, and
the orientation the observation and the controller read.

Defaults reproduce the plain task: the observation is the clean frame, the controller gets the
command of this very step, and nothing is added to the controller's wrench.

Run (from the repo root, needs Isaac Sim and a GPU):
    python -m pytest source/CrazyPlayGround/test/test_env_contract.py -v
"""

from isaaclab.app import AppLauncher

simulation_app = AppLauncher(headless=True).app

import math  # noqa: E402

import gymnasium as gym  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402
from isaaclab.utils.math import quat_from_euler_xyz  # noqa: E402

from sim_helpers import ENVS, HoveringEnv, TrackingEnv, frame, make_env, rand_cmd, start  # noqa: E402

from CrazyPlayGround.controllers.utils.math_utils import euler_xyz_from_quat  # noqa: E402

IDS = [e[0] for e in ENVS]
ROT_ENVS = [e for e in ENVS if e[4] > 6]  # frames with rot_mat(9): Att/Rate-Hovering, every Tracking mode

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
            torch.testing.assert_close(permanent.out_force_b.torch[:, b], env._thrust[:, 0])
            torch.testing.assert_close(permanent.out_torque_b.torch[:, b], env._moment[:, 0])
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
        pos_before = env._robot.data.root_pos_w.torch.clone()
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
            # Hovering and Rate-Tracking map [-1, 1] onto [T_min, T_max]; Pos/Vel/Att-Tracking map [0, 1], a < 0 -> T_min
            sym = isinstance(env, HoveringEnv) or mode == "body_rate"
            thrust_norm = (a[:, 3] + 1.0) / 2.0 if sym else a[:, 3].clamp(0.0, 1.0)
            thrust = env._min_thrust + thrust_norm * (env._max_thrust - env._min_thrust)
            torch.testing.assert_close(env._thrust_pwm[:, 0] * env._ctrl.thrust_cmd_scale, thrust)
    finally:
        env.close()


def rot_xyz(roll: float, pitch: float, yaw: float) -> torch.Tensor:
    """(3, 3) body-to-world rotation of XYZ Euler angles, rad: Rz(yaw) Ry(pitch) Rx(roll), built without
    any quaternion."""
    cr, sr, cp, sp, cy, sy = (f(a) for a in (roll, pitch, yaw) for f in (math.cos, math.sin))
    rx = torch.tensor([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    ry = torch.tensor([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rz = torch.tensor([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    return rz @ ry @ rx


@pytest.mark.parametrize("gym_id, cfg_cls, env_cls, action_dim, frame_dim", ROT_ENVS, ids=[e[0] for e in ROT_ENVS])
def test_orientation_slot_absolute(gym_id, cfg_cls, env_cls, action_dim, frame_dim):
    """A written asymmetric attitude reaches the observation as its row-major rotation matrix, gravity
    as its third row, and the controller as the same Euler angles. frame() reads the same quaternion
    as the env, so only this test sees a quaternion-order mix-up."""
    roll, pitch, yaw = 0.3, -0.2, 0.7
    env = make_env(cfg_cls)
    try:
        start(env)
        n, dev = env.num_envs, env.device
        angles = [torch.full((n,), a, device=dev) for a in (roll, pitch, yaw)]
        pose = torch.cat([env._robot.data.root_pos_w.torch, quat_from_euler_xyz(*angles)], dim=-1)
        env._robot.write_root_pose_to_sim_index(root_pose=pose)
        expected = rot_xyz(roll, pitch, yaw).to(dev)

        lo = 3 * env.cfg.future_traj_steps + 6 if isinstance(env, TrackingEnv) else 6
        slot = env._get_observations()["policy"][:, lo:lo + 9]
        torch.testing.assert_close(slot, expected.reshape(1, 9).expand(n, 9), atol=1e-5, rtol=0)
        torch.testing.assert_close(env._robot.data.projected_gravity_b.torch, -expected[2].expand(n, 3), atol=1e-5, rtol=0)
        att = torch.stack(euler_xyz_from_quat(env._robot.data.root_quat_w.torch), dim=-1)  # as CascadePID reads it
        torch.testing.assert_close(att, torch.stack(angles, dim=-1), atol=1e-5, rtol=0)
    finally:
        env.close()
