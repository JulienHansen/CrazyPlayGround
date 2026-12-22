"""Physics sanity: what PhysX does with the forces the env applies. Tolerance-based, not exact.

Run (from the repo root, needs Isaac Sim and a GPU):
    python -m pytest source/CrazyPlayGround/test/test_physics.py -v
"""

from isaaclab.app import AppLauncher

simulation_app = AppLauncher(headless=True).app

import pytest  # noqa: E402
import torch  # noqa: E402

from sim_helpers import VelHoveringEnvCfg, make_env, start  # noqa: E402

pytestmark = pytest.mark.physics
N = 16


def test_zero_velocity_command_holds_position():
    """Vel-Hovering, zero velocity commanded for 1 s from rest: no horizontal drift, and the vertical
    speed is being corrected.

    Measured 2026-12-22 (16 envs): the drones sink, vz peaks at -0.26 m/s around 0.5 s and decays
    slowly (-0.17 m/s at 1 s, -0.09 m/s at 2 s; 0.19 m lost in 1 s). The bounds below allow that
    transient but fail if it grows or stops being corrected.
    """
    env = make_env(VelHoveringEnvCfg, num_envs=N)
    zero = torch.zeros(N, 3, device=env.device)
    try:
        # the first physics step after the startup mass event uses the USD mass: skip it
        env.reset()
        env.step(zero)
        start(env)
        spawn = env._robot.data.root_pos_w.torch.clone()
        vz = []
        for _ in range(100):  # 1 s
            env.step(zero)
            vz.append(env._robot.data.root_lin_vel_w.torch[:, 2].clone())
        disp = env._robot.data.root_pos_w.torch - spawn
        assert torch.linalg.norm(disp[:, :2], dim=1).max() < 0.01, disp  # m, no horizontal drift
        assert disp[:, 2].abs().max() < 0.3, disp  # m
        assert (vz[-1].abs() < vz[49].abs()).all()  # the sink at 1 s is slower than at 0.5 s
    finally:
        env.close()


def test_wind_pushes_along_the_force():
    """A constant wind moves each drone along its own wind direction before the controller catches up."""
    env = make_env(VelHoveringEnvCfg, num_envs=N, wind_force_range=(0.05, 0.05))  # ~1.6 m/s^2 on 31.8 g
    try:
        env.reset()
        env.step(torch.zeros(N, 3, device=env.device))
        start(env)
        spawn = env._robot.data.root_pos_w.torch.clone()
        direction = env.wind_force_world / env.wind_force_world.norm(dim=1, keepdim=True)
        for _ in range(10):  # 0.1 s: free drift would be ~8 mm
            env.step(torch.zeros(N, 3, device=env.device))
        displacement = env._robot.data.root_pos_w.torch - spawn
        along = (displacement * direction).sum(1)
        across = torch.linalg.norm(displacement - along[:, None] * direction, dim=1)
        assert (along > 1e-3).all(), along  # every drone moves with its wind
        assert (across < along).all()  # and mostly along it
    finally:
        env.close()
