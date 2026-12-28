"""Tracking only: trajectory clock, tracking metrics, recorded states, the hover-command reset fill and
the per-episode motor time constants, and the identity trajectory frame.

Run (from the repo root, needs Isaac Sim and a GPU):
    python -m pytest source/CrazyPlayGround/test/test_tracking_specific.py -v
"""

from isaaclab.app import AppLauncher

simulation_app = AppLauncher(headless=True).app

import pytest  # noqa: E402
import torch  # noqa: E402
from isaaclab.utils.math import quat_apply  # noqa: E402

from sim_helpers import (  # noqa: E402
    N,
    AttTrackingEnvCfg,
    RateTrackingEnvCfg,
    VelTrackingEnvCfg,
    fill,
    make_env,
    rand_cmd,
    start,
)

from CrazyPlayGround.tasks.direct.track.trajectories import TRAJECTORIES  # noqa: E402


def ref_error(env, env_ids) -> torch.Tensor:
    """(len(env_ids),) distance to the reference of the reward and the termination, m."""
    return torch.linalg.norm(env._current_ref_w(env_ids) - env._robot.data.root_pos_w.torch[env_ids], dim=1)


def test_reference_ignores_episode_length_buf():
    """play.py --eval_csv zeroes episode_length_buf after the reset; the reference must not jump away."""
    env = make_env(VelTrackingEnvCfg)
    try:
        env.reset()
        ids = torch.arange(env.num_envs, device=env.device)
        assert env.episode_length_buf.any()  # the full reset randomised the episode clocks
        assert (env.episode_step == 0).all()
        # spawned on the trajectory's start, within the spawn noise (+-0.3 m in x, y, +-0.2 m in z)
        start_w = env._compute_traj(steps=1, env_ids=ids, step_size=0.0)[:, 0]
        assert (torch.linalg.norm(env._robot.data.root_pos_w.torch - start_w, dim=1) < 0.5).all()
        ref = env._current_ref_w(ids)
        env.episode_length_buf[:] = 0
        torch.testing.assert_close(env._current_ref_w(ids), ref)
    finally:
        env.close()


def test_reference_speed_over_an_episode():
    """Within 1 % of the sampled speed."""
    env = make_env(VelTrackingEnvCfg)
    try:
        env.reset()
        ids, dt = torch.arange(env.num_envs, device=env.device), env.step_dt
        for traj_type in TRAJECTORIES:
            env.cfg.trajectory_type = traj_type
            env._sample_traj_params(ids)
            lo, hi = env.cfg.traj_speed_range
            assert ((env._traj_speed >= lo) & (env._traj_speed <= hi)).all()
            refs = []
            for step in range(env.max_episode_length + 1):
                env.episode_step[:] = step
                refs.append(env._current_ref_w(ids))
            refs = torch.stack(refs, dim=1)                                       # [N, S+1, 3]
            ratio = torch.linalg.norm(refs[:, 1:] - refs[:, :-1], dim=-1) / dt / env._traj_speed.unsqueeze(1)
            assert ((ratio.mean(dim=1) - 1.0).abs() < 0.01).all(), traj_type
            if traj_type in ("lemniscate", "circle", "vertical_circle", "trefoil"):
                assert ((ratio - 1.0).abs() < 0.01).all(), traj_type
    finally:
        env.close()


def test_tracking_metrics_per_episode():
    """step_metrics of an episode come from its own error slots only, and the log averages full episodes."""
    env = make_env(VelTrackingEnvCfg, episode_length_s=0.1)
    # the last step's error is only visible inside the reset, before the drone is moved back
    final_errors = []
    reset_idx = env._reset_idx

    def spy(env_ids):
        final_errors.append(ref_error(env, env_ids))
        reset_idx(env_ids)

    def episode(steps: int, clamp_check: bool):
        """Run one episode of ``steps`` steps that times out on the last; return (errors, efforts)."""
        ids = torch.arange(env.num_envs, device=env.device)
        errors, efforts = [], []
        final_errors.clear()
        for t in range(1, steps + 1):
            if t == steps:
                env.episode_length_buf[:] = env.max_episode_length - 2  # time out at this step
            a = rand_cmd(env)
            if clamp_check:
                a[:, 0] = 3.0  # out of range: the effort uses the clamped command
            env.step(a)
            efforts.append(a.clamp(-1.0, 1.0).square().sum(1))
            if t < steps:
                assert not env.reset_buf.any()
                errors.append(ref_error(env, ids))
        assert env.reset_buf.all() and len(final_errors) == 1
        return torch.stack(errors + final_errors), torch.stack(efforts)  # (T, N) each

    try:
        start(env)
        env._reset_idx = spy
        for steps in (int(env.max_episode_length) - 1, 3):  # a full episode, then a shorter one
            e, effort = episode(steps, clamp_check=steps > 3)
            m = env.extras["step_metrics"]
            assert m["env_ids"].tolist() == list(range(N)) and not m["died"].any()
            assert m["length"].tolist() == [steps] * N
            torch.testing.assert_close(m["tracking_rmse"], e.square().mean(0).sqrt())
            torch.testing.assert_close(m["tracking_mean_error"], e.mean(0))
            torch.testing.assert_close(m["tracking_max_error"], e.max(0).values)  # slots of the longer episode ignored
            torch.testing.assert_close(m["effort"], effort.mean(0))
            assert (env.episode_step == 0).all() and (env._effort_sum == 0).all()
            log = env.extras["log"]
            assert log["Metrics/crash_rate"].item() == 0.0
            for key in ("tracking_rmse", "tracking_mean_error", "tracking_max_error", "effort"):
                if steps == int(env.max_episode_length) - 1:  # full length: averaged
                    torch.testing.assert_close(log["Metrics/" + key], m[key].mean())
                else:  # shorter than the episode counter says: kept out of the means
                    assert "Metrics/" + key not in log
            env.episode_length_buf[:] = 0  # the reset of every env randomised the clocks
    finally:
        env.close()


def test_record_states_match_the_scored_error():
    env = make_env(AttTrackingEnvCfg, episode_length_s=0.1, record_states=True)
    try:
        start(env)
        T = int(env.max_episode_length) - 1  # steps until the time-out
        for t in range(1, T + 1):
            a = rand_cmd(env)
            a[:, 0] = 3.0  # out of range: the commanded action is the clamped one
            env.step(a)
            s = env.extras["data_record"]
            assert s["step"].tolist() == [t] * N
            # the same distance the reward, the termination and the metrics use (slot t - 1)
            torch.testing.assert_close(torch.linalg.norm(s["pos"] - s["ref"], dim=1), env._error[:, t - 1])
            torch.testing.assert_close(s["action_cmd"], a.clamp(-1.0, 1.0))
            if t < T:  # before the time-out reset moves the drones and redraws the DR knobs
                torch.testing.assert_close(s["pos"] + env._terrain.env_origins, env._robot.data.root_pos_w.torch)
                torch.testing.assert_close(s["vel_w"], env._robot.data.root_lin_vel_w.torch)
                for key, attr in (("delay_steps", "delay_steps"), ("wind_force_w", "wind_force_world"),
                                  ("thrust_scale", "thrust_scale"), ("torque_scale", "torque_scale")):
                    torch.testing.assert_close(s[key], getattr(env, attr))  # this episode's draws
    finally:
        env.close()


def test_att_history_resets_to_hover():
    """Att-Tracking fills the command history with the hover command: level, no yaw rate, hover thrust."""
    d = 3
    env = make_env(AttTrackingEnvCfg, action_latency_steps=d)
    try:
        cfg = env.cfg
        expected = (1.0 - cfg.min_thrust_scale) / (env._max_thrust_scale - cfg.min_thrust_scale)
        start(env)
        torch.testing.assert_close(fill(env)[:, 3], torch.full((N,), expected, device=env.device))
        torch.testing.assert_close(env.cmd_history, fill(env)[:, None].expand_as(env.cmd_history))
        assert not env.cmd_history[..., :3].any()

        hover_pwm = env._hover_thrust / env._ctrl.thrust_cmd_scale
        for t in range(1, d + 2):
            env.step(rand_cmd(env))
            if t <= d:  # the controller still gets the reset fill: hover thrust, level, no yaw rate
                torch.testing.assert_close(env._thrust_pwm, torch.full_like(env._thrust_pwm, hover_pwm))
                assert not env._att_ref.any() and not env._yaw_rate_ref.any()
            else:  # the first real command arrives
                assert not torch.allclose(env._thrust_pwm, torch.full_like(env._thrust_pwm, hover_pwm))
    finally:
        env.close()


def test_rate_history_resets_to_hover():
    """Rate-Tracking fills the command history with the hover command: zero body rates, hover thrust."""
    d = 3
    env = make_env(RateTrackingEnvCfg, action_latency_steps=d)
    try:
        cfg = env.cfg
        # inverse of the thrust map T = T_min + (a + 1) / 2 * (T_max - T_min), at T = m*g
        expected = 2.0 * (1.0 - cfg.min_thrust_scale) / (env._max_thrust_scale - cfg.min_thrust_scale) - 1.0
        start(env)
        torch.testing.assert_close(fill(env)[:, 3], torch.full((N,), expected, device=env.device))
        torch.testing.assert_close(env.cmd_history, fill(env)[:, None].expand_as(env.cmd_history))
        assert not env.cmd_history[..., :3].any()

        hover_pwm = env._hover_thrust / env._ctrl.thrust_cmd_scale
        for t in range(1, d + 2):
            env.step(rand_cmd(env))
            if t <= d:  # the controller still gets the reset fill: hover thrust, zero body rates
                torch.testing.assert_close(env._thrust_pwm, torch.full_like(env._thrust_pwm, hover_pwm))
                assert not env._rate_ref.any()
            else:  # the first real command arrives
                assert not torch.allclose(env._thrust_pwm, torch.full_like(env._thrust_pwm, hover_pwm))
                assert env._rate_ref.any()
    finally:
        env.close()


def motor_tau(env) -> tuple[torch.Tensor, torch.Tensor]:
    """(num_envs,) spin-up and spin-down time constants, s, recovered from the motor chain's
    blends 1 - exp(-dt / tau)."""
    chain = env._ctrl.motor_chain
    return tuple(-chain.dt / torch.log1p(-blend[:, 0]) for blend in (chain.blend_up, chain.blend_down))


@pytest.mark.parametrize("cfg_cls", [VelTrackingEnvCfg, AttTrackingEnvCfg, RateTrackingEnvCfg], ids=["vel", "att", "rate"])
def test_motor_tau_drawn_per_episode(cfg_cls):
    (lo, hi), (down_lo, down_hi) = (0.025, 0.05), (0.05, 0.12)
    env = make_env(cfg_cls, motor_tau_range=(lo, hi), motor_tau_down_range=(down_lo, down_hi))
    try:
        start(env)
        tau, tau_down = motor_tau(env)
        assert ((tau >= lo - 1e-4) & (tau <= hi + 1e-4)).all()
        assert ((tau_down >= down_lo - 1e-4) & (tau_down <= down_hi + 1e-4)).all()
        for t in (tau, tau_down):
            assert not torch.allclose(t, t[0].expand_as(t))  # one draw per env

        # env 0 resets: new taus; the others keep theirs for the whole episode
        env.episode_length_buf[0] = env.max_episode_length - 1
        env.step(rand_cmd(env))
        assert env.reset_buf.tolist() == [True] + [False] * (N - 1)
        for old, new in zip((tau, tau_down), motor_tau(env)):
            assert not torch.isclose(new[0], old[0])
            torch.testing.assert_close(new[1:], old[1:])
    finally:
        env.close()

    # (t, t) fixes a time constant (crazyflie.yaml tau_up / tau_down); None: tau_down = tau_up
    for down_range, expected_down in (((0.1029, 0.1029), 0.1029), (None, 0.1117)):
        env = make_env(cfg_cls, motor_tau_range=(0.1117, 0.1117), motor_tau_down_range=down_range)
        try:
            start(env)
            for t, expected in zip(motor_tau(env), (0.1117, expected_down)):
                torch.testing.assert_close(t, torch.full((N,), expected, device=env.device), atol=1e-5, rtol=0)
        finally:
            env.close()


def test_trajectory_without_randomisation_is_not_rotated():
    """Without randomisation the trajectory frame is the identity: a quaternion of the wrong order
    would mirror y and z of every waypoint."""
    env = make_env(VelTrackingEnvCfg, randomize_trajectory=False)
    try:
        start(env)
        v = torch.tensor([[1.0, 2.0, 3.0]], device=env.device).expand(env.num_envs, 3)
        torch.testing.assert_close(quat_apply(env._traj_rot, v), v)
    finally:
        env.close()
