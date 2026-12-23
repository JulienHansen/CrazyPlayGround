"""Hovering only: warm-up hold under latency, step-response metrics, distance curriculum log, crashes.

Run (from the repo root, needs Isaac Sim and a GPU):
    python -m pytest source/CrazyPlayGround/test/test_hovering_specific.py -v
"""

from isaaclab.app import AppLauncher

simulation_app = AppLauncher(headless=True).app

import pytest  # noqa: E402
import torch  # noqa: E402
from isaaclab.utils.math import quat_apply_inverse  # noqa: E402

from CrazyPlayGround.tasks.direct.hovering.step_response import step_response  # noqa: E402
from sim_helpers import RateHoveringEnvCfg, fill, make_env, rand_cmd, start  # noqa: E402

N = 4
# the step-response means logged under Metrics/* (d0 and rise_10_90 stay in step_metrics only)
METRIC_KEYS = ("tau", "overshoot", "settling_time", "steady_state_error", "effort")


def spy_step_response(env) -> list[dict]:
    """Record each _log_step_response call: the trajectory it reads, then the metrics and log it leaves."""
    calls = []
    log_step_response = env._log_step_response

    def spy(env_ids):
        traj = env._traj_pos_w[env_ids].clone()
        episode_length_buf = env.episode_length_buf[env_ids].clone()
        log_step_response(env_ids)
        calls.append({
            "traj": traj,
            "episode_length_buf": episode_length_buf,
            "step_metrics": {k: v.clone() for k, v in env.extras["step_metrics"].items()},
            "log": dict(env.extras["log"]),
        })

    env._log_step_response = spy  # _reset_idx calls self._log_step_response, so the instance attribute wins
    return calls


def test_warmup_hold():
    """For the first d steps of an episode the drone is held at spawn by an exact m*g: no controller,
    no wind, no actuation scaling, no reward except the action rate. A reset restarts it per env."""
    d = 3
    # 0.1 N of wind on a ~0.032 kg drone is ~3 m/s^2: a leak would move it far beyond 1e-4 m in d steps
    env = make_env(
        RateHoveringEnvCfg,
        action_latency_steps=d,
        wind_force_range=(0.1, 0.2),
        thrust_scale_range=(0.7, 0.8),
        torque_scale_range=(0.7, 0.8),
    )
    try:
        # PhysX integrates the first physics step after the startup mass event with the USD mass
        # (28.2 g, +2.5 mm/s at 31.8 g): take that step, then start from a fresh reset
        env.reset()
        env.step(fill(env))
        start(env)
        spawn = env._robot.data.root_pos_w.torch.clone()
        torch.testing.assert_close(spawn, env._spawn_pos_w)
        g = torch.tensor(env.sim.cfg.gravity).norm().item()
        torch.testing.assert_close(env._hold_force, env._robot.data.body_mass.torch.sum(1) * g)
        composer, b = env._robot.instantaneous_wrench_composer, env._body_id[0]
        A = [fill(env)]
        for _ in range(d):
            A.append(rand_cmd(env))
            _, reward, *_ = env.step(A[-1])
            assert env._hold_cmd.all()
            torch.testing.assert_close(env._robot.data.root_pos_w.torch, spawn, atol=1e-4, rtol=0.0)
            torch.testing.assert_close(env._robot.data.root_lin_vel_w.torch, torch.zeros(N, 3, device=env.device), atol=1e-3, rtol=0.0)
            torch.testing.assert_close(env._thrust[:, 0, 2], env._hold_force)
            assert not env._moment.any()
            # only the action-rate term (0 here: its weight is 0 by default)
            assert not reward.any()
        env._apply_action()  # still held: nothing on top of the hold force
        assert not composer.out_force_b.torch[:, b].any() and not composer.out_torque_b.torch[:, b].any()
        composer.reset()

        # step d + 1: the controller gets the first command; wind, scaling and reward are back
        _, reward, *_ = env.step(rand_cmd(env))
        assert not env._hold_cmd.any()
        torch.testing.assert_close(env._actions, A[1])
        assert reward.all()
        env._apply_action()
        wind_b = quat_apply_inverse(env._robot.data.body_link_quat_w.torch[:, b], env.wind_force_world)
        torch.testing.assert_close(
            composer.out_force_b.torch[:, b], wind_b + (env.thrust_scale[:, None] - 1) * env._thrust[:, 0]
        )
        composer.reset()

        # a mid-run reset of env 0 restarts the hold for env 0 only
        env.episode_length_buf[0] = env.max_episode_length - 1
        env.step(rand_cmd(env))
        assert env.reset_buf.tolist() == [True] + [False] * (N - 1)
        new_spawn = env._spawn_pos_w[0].clone()
        for _ in range(d):
            _, reward, *_ = env.step(rand_cmd(env))
            assert env._hold_cmd.tolist() == [True] + [False] * (N - 1)
            assert reward[0] == 0.0 and reward[1:].all()
            torch.testing.assert_close(env._robot.data.root_pos_w.torch[0], new_spawn, atol=1e-4, rtol=0.0)
        env.step(rand_cmd(env))
        assert not env._hold_cmd.any()
    finally:
        env.close()


def test_step_metrics_recorded():
    """One full episode: step_metrics are the step response of the recorded trajectory, the logged
    means average them, and the buffers restart with the next episode."""
    env = make_env(RateHoveringEnvCfg, episode_length_s=1.0)  # 100 steps
    try:
        obs, _ = start(env)
        log = env.extras["log"]
        assert {
            "Episode_Termination/died",
            "Episode_Termination/time_out",
            "Metrics/final_distance_to_goal",
            "Curriculum/distance_reward_length",
            "Metrics/crash_rate",
        } <= log.keys()
        assert "Curriculum/progress" not in log  # the curriculum is off by default
        assert not {"Metrics/" + k for k in METRIC_KEYS} & log.keys()  # the first reset ends no episode
        spawn, goal = env._robot.data.root_pos_w.torch.clone(), env._desired_pos_w.clone()
        torch.testing.assert_close(env._spawn_pos_w, spawn)
        calls = spy_step_response(env)
        steps = env.max_episode_length - 1  # the timeout fires on this step
        pos, effort_sum = [], torch.zeros(N, device=env.device)
        for _ in range(steps):
            cmd = 1.5 * rand_cmd(env)  # partly outside [-1, 1]: the effort uses the clamped command
            env.step(cmd)
            pos.append(env._robot.data.root_pos_w.torch.clone())
            effort_sum += cmd.clamp(-1.0, 1.0).square().sum(1)
        assert len(calls) == 1  # one reset, of every env, at the timeout
        traj, m, log = calls[0]["traj"], calls[0]["step_metrics"], calls[0]["log"]

        # one row per step: the position after it (the last one is overwritten by the reset)
        torch.testing.assert_close(traj[:, : steps - 1], torch.stack(pos[:-1], dim=1))
        length = torch.full((N,), steps, device=env.device)
        assert torch.equal(m["env_ids"].sort().values, torch.arange(N, device=env.device))
        assert torch.equal(m["length"], length) and not m["died"].any()
        torch.testing.assert_close(m["start_pos_w"], spawn)
        torch.testing.assert_close(m["goal_pos_w"], goal)
        torch.testing.assert_close(m["effort"], effort_sum / steps)
        for key, value in step_response(traj, spawn, goal, length, env.step_dt).items():
            torch.testing.assert_close(m[key], value, equal_nan=True, msg=key)
        # every episode is full length: each logged mean is the NaN-skipping mean over all of them
        assert log["Metrics/crash_rate"].item() == 0.0
        for key in METRIC_KEYS:
            mean = m[key].nanmean()
            if torch.isfinite(mean):
                torch.testing.assert_close(log["Metrics/" + key], mean)
            else:
                assert "Metrics/" + key not in log
        for key, value in log.items():  # skrl logs only one-element tensors and silently drops floats
            assert isinstance(value, torch.Tensor) and value.numel() == 1, key

        # the buffers restart with the next episode, from its new random spawn
        assert torch.all(env._traj_rollout_idx == 0) and torch.all(env._effort_sum == 0.0)
        assert not torch.allclose(env._spawn_pos_w, spawn)
    finally:
        env.close()


def test_curriculum_drives_reward_and_log():
    """The env feeds its step counter to the curriculum: the reward uses the scheduled L, and both
    the progress and L are logged as one-element tensors."""
    length, length_min = 0.8, 0.05
    env = make_env(
        RateHoveringEnvCfg,
        distance_reward_curriculum_ratio=0.5,
        total_steps=200,  # 100-step curriculum
        distance_reward_length=length,
        distance_reward_length_min=length_min,
    )
    try:
        env.common_step_counter = 100  # the end of the curriculum
        env.reset()
        log = env.extras["log"]
        assert log["Curriculum/progress"].item() == pytest.approx(1.0)
        assert log["Curriculum/distance_reward_length"].item() == pytest.approx(length_min)
        for key in ("Curriculum/progress", "Curriculum/distance_reward_length"):
            assert isinstance(log[key], torch.Tensor) and log[key].numel() == 1, key
        # at d = L_min the tanh reward is 1 - tanh(1)
        d = torch.full((1,), length_min, device=env.device)
        torch.testing.assert_close(env._distance_reward(d), 1 - torch.tanh(torch.ones(1, device=env.device)))
        env.common_step_counter = 50
        assert env._distance_reward_length() == pytest.approx((length * length_min) ** 0.5)
    finally:
        env.close()


def test_crash_reaches_log():
    """A real crash (below the kill height) ends the episode as died, counted in the crash rate only."""
    env = make_env(RateHoveringEnvCfg, crashes=True, episode_length_s=3.0)
    try:
        start(env)
        calls = spy_step_response(env)
        # zero rates and the minimum thrust, 0.5 m*g: every drone sinks below the 0.1 m kill height
        fall = torch.tensor([0.0, 0.0, 0.0, -1.0], device=env.device).repeat(N, 1)
        crashed = set()
        for _ in range(env.max_episode_length - 2):  # stop before any timeout
            env.step(fall)
            crashed = {i for call in calls for i in call["step_metrics"]["env_ids"].tolist()}
            if len(crashed) == N:
                break
        assert crashed == set(range(N))
        for call in calls:
            m, log = call["step_metrics"], call["log"]
            assert m["died"].all() and torch.all(m["length"] < env.max_episode_length - 1)
            assert log["Metrics/crash_rate"].item() == 1.0
            assert not {"Metrics/" + k for k in METRIC_KEYS} & log.keys()
    finally:
        env.close()
