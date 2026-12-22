"""Tracking only: trajectory clock, tracking metrics, recorded states, and the hover-command reset fill.

Run (from the repo root, needs Isaac Sim and a GPU):
    python -m pytest source/CrazyPlayGround/test/test_tracking_specific.py -v
"""

from isaaclab.app import AppLauncher

simulation_app = AppLauncher(headless=True).app

import torch  # noqa: E402

from sim_helpers import N, AttTrackingEnvCfg, VelTrackingEnvCfg, fill, make_env, rand_cmd, start  # noqa: E402


def ref_error(env, env_ids) -> torch.Tensor:
    """(len(env_ids),) distance to the reference of the reward and the termination, m."""
    return torch.linalg.norm(env._current_ref_w(env_ids) - env._robot.data.root_pos_w[env_ids], dim=1)


def test_reference_ignores_episode_length_buf():
    """play.py --eval_csv zeroes episode_length_buf after the reset; the reference must not jump away."""
    env = make_env(VelTrackingEnvCfg)
    try:
        env.reset()
        ids = env._robot._ALL_INDICES
        assert env.episode_length_buf.any()  # the full reset randomised the episode clocks
        assert (env.episode_step == 0).all()
        # spawned on the trajectory's start, within the spawn noise (+-0.3 m in x, y, +-0.2 m in z)
        start_w = env._compute_traj(steps=1, env_ids=ids, step_size=0.0)[:, 0]
        assert (torch.linalg.norm(env._robot.data.root_pos_w - start_w, dim=1) < 0.5).all()
        ref = env._current_ref_w(ids)
        env.episode_length_buf[:] = 0
        torch.testing.assert_close(env._current_ref_w(ids), ref)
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
        ids = env._robot._ALL_INDICES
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
                torch.testing.assert_close(s["pos"] + env._terrain.env_origins, env._robot.data.root_pos_w)
                torch.testing.assert_close(s["vel_w"], env._robot.data.root_lin_vel_w)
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
