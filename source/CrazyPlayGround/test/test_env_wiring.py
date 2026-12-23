"""Each env class wires the shared logic of env_core correctly: config check, history and latency,
sim-to-real randomisation, and reward terms.

The maths itself (buffers, draws, reward shapes, means) is tested on the CPU in tests/test_env_core_*.py.
Here, each test runs once per env class (Rate-Hovering, Att-Tracking): the code does not branch on
the control mode, apart from the frame and action sizes that the contract tests cover.
Att-Tracking because its reset command (hover thrust) is not 0.

Run (from the repo root, needs Isaac Sim and a GPU):
    python -m pytest source/CrazyPlayGround/test/test_env_wiring.py -v
"""

from isaaclab.app import AppLauncher

simulation_app = AppLauncher(headless=True).app

import pytest  # noqa: E402
import torch  # noqa: E402
from isaaclab.utils.math import quat_apply_inverse  # noqa: E402

from sim_helpers import (  # noqa: E402
    AttTrackingEnvCfg,
    HoveringEnv,
    RateHoveringEnvCfg,
    distance_weight,
    fill,
    frame,
    held,
    make_env,
    rand_cmd,
    split,
    start,
    step_terms,
    target_w,
    window,
)

CLASSES = [pytest.param(RateHoveringEnvCfg, id="hovering"), pytest.param(AttTrackingEnvCfg, id="tracking")]


def reset_env0(env, cmd):
    """Step with env 0 forced to time out; the others go on. Returns the step's observation."""
    env.episode_length_buf[0] = env.max_episode_length - 1
    obs, *_ = env.step(cmd)
    assert env.reset_buf.tolist() == [True] + [False] * (env.num_envs - 1)
    return obs


@pytest.mark.parametrize("cfg_cls", CLASSES)
def test_constructor_validates(cfg_cls):
    """The constructor runs the config check after the late (Hydra) overrides; its rules are in tests/."""
    with pytest.raises(ValueError, match="obs_input_hist"):
        make_env(cfg_cls, obs_input_hist=0)


@pytest.mark.parametrize("cfg_cls", CLASSES)
def test_history_and_latency(cfg_cls):
    """Observation = K frames + M commanded actions, oldest first; the controller gets the command of
    step t - d (before that, the held value); a reset of env 0 clears only env 0's history."""
    k, m, d = 3, 2, 2
    env = make_env(cfg_cls, obs_input_hist=k, action_input_hist=m, action_latency_steps=d)
    try:
        a_dim = env.cfg.action_space
        f_dim = env.single_observation_space["policy"].shape[0] - m * a_dim
        assert f_dim % k == 0  # the space follows the late override: K frames + M commands
        obs, f0 = start(env)
        F, C = [f0], [fill(env)]  # F[t]: frame after step t; C[t]: clamped command of step t
        frames, acts = split(env, obs, k, m)
        torch.testing.assert_close(frames, window(F, 0, k))  # K copies of the first frame
        torch.testing.assert_close(acts, window(C, 0, m))  # the reset fill, never zeros
        for t in range(1, 7):
            a = rand_cmd(env)
            a[:, 0] = 5.0 * (-1) ** t  # out of range: clamped in the history
            obs, *_ = env.step(a)
            F.append(frame(env))
            C.append(a.clamp(-1.0, 1.0))
            frames, acts = split(env, obs, k, m)
            torch.testing.assert_close(frames, window(F, t, k))
            torch.testing.assert_close(acts, window(C, t, m))  # commanded, not delayed
            torch.testing.assert_close(env._actions, held(env) if t <= d else C[t - d])
        assert not torch.equal(F[-1], F[-2])  # the frames really change

        a = rand_cmd(env)
        obs = reset_env0(env, a)
        F.append(frame(env))
        C.append(a.clamp(-1.0, 1.0))
        t = len(F) - 1
        frames, acts = split(env, obs, k, m)
        torch.testing.assert_close(frames[0], F[t][0].expand_as(frames[0]))  # refilled from the new episode
        torch.testing.assert_close(acts[0], fill(env)[0].expand_as(acts[0]))  # old commands gone
        torch.testing.assert_close(frames[1:], window(F, t, k)[1:])
        torch.testing.assert_close(acts[1:], window(C, t, m)[1:])
        B = [fill(env)]  # env 0's new episode
        for s in range(1, d + 3):
            a = rand_cmd(env)
            env.step(a)
            C.append(a.clamp(-1.0, 1.0))
            B.append(C[-1])
            torch.testing.assert_close(env._actions[0], held(env)[0] if s <= d else B[s - d][0])
            torch.testing.assert_close(env._actions[1:], C[-1 - d][1:])
    finally:
        env.close()


@pytest.mark.parametrize("cfg_cls", CLASSES)
def test_randomisation(cfg_cls):
    """Every sim-to-real knob on: draws within the configured ranges, noise added to the observation
    only, wind (world frame, rotated into the body) and actuation scaling on the body, and a reset of
    env 0 redraws only env 0's episode parameters."""
    n, std, rho, wind_range, scale_range = 64, 0.1, 0.9, (0.01, 0.03), (0.8, 1.2)
    env = make_env(
        cfg_cls,
        num_envs=n,
        add_noise=True,
        noise_std=std,
        noise_corr=rho,
        noise_bias_std=0.05,
        wind_force_range=wind_range,
        thrust_scale_range=scale_range,
        torque_scale_range=scale_range,
        action_latency_steps=1,
        action_latency_max_steps=3,
    )
    try:
        start(env)
        assert set(env.delay_steps.tolist()) == {1, 2, 3}  # 64 draws: P(a value missing) ~ 1e-11
        strength = env.wind_force_world.norm(dim=1)
        assert ((strength >= wind_range[0] - 1e-6) & (strength <= wind_range[1] + 1e-6)).all()
        for s in (env.thrust_scale, env.torque_scale):
            assert ((s >= scale_range[0]) & (s <= scale_range[1])).all() and s.std() > 0.05
        assert env.obs_noise_bias.abs().max() > 0

        # noise: obs - clean frame = std * AR(1) state + bias; the AR(1) innovation has std sqrt(1 - rho^2)
        innovations = []
        for _ in range(4):  # > the largest delay: every env flies afterwards
            prev = env.obs_noise_state.clone()
            obs, *_ = env.step(rand_cmd(env))
            torch.testing.assert_close(obs["policy"] - frame(env), std * env.obs_noise_state + env.obs_noise_bias)
            if isinstance(env, HoveringEnv):
                torch.testing.assert_close(env.true_state, frame(env))  # the clean state stays clean
            innovations.append(env.obs_noise_state - rho * prev)
        assert abs(torch.stack(innovations).std().item() - (1 - rho**2) ** 0.5) < 0.05  # rho = 0 would give ~1.35

        # what the next physics step adds on top of the controller output (instantaneous composer)
        env._apply_action()
        composer = env._robot.instantaneous_wrench_composer
        b = env._body_id[0]
        wind_b = quat_apply_inverse(env._robot.data.body_link_quat_w.torch[:, b], env.wind_force_world)
        assert not torch.allclose(wind_b, env.wind_force_world)  # tilted drones: the frame matters
        torch.testing.assert_close(
            composer.out_force_b.torch[:, b], wind_b + (env.thrust_scale[:, None] - 1) * env._thrust[:, 0]
        )
        torch.testing.assert_close(
            composer.out_torque_b.torch[:, b], (env.torque_scale[:, None] - 1) * env._moment[:, 0]
        )
        composer.reset()  # undo the manual call

        drawn = ("wind_force_world", "thrust_scale", "torque_scale", "obs_noise_bias")
        before = {name: getattr(env, name).clone() for name in drawn}
        reset_env0(env, rand_cmd(env))
        for name in drawn:
            assert not torch.equal(getattr(env, name)[0], before[name][0]), name  # redrawn for env 0
            torch.testing.assert_close(getattr(env, name)[1:], before[name][1:], msg=name)  # kept for the others
    finally:
        env.close()


@pytest.mark.parametrize("cfg_cls", CLASSES)
def test_reward_is_sum_of_terms(cfg_cls):
    """Each logged term recomputed from the sim state; the reward is their sum. The action rate is on
    the commanded actions (latency on), from the reset fill at an episode's first step: Hovering
    gives 0 there (the fill is not a command) and rewards nothing else during its warm-up hold."""
    length, rate_w, d = 0.2, -0.5, 2  # L not the default, so a hard-coded 0.8 would fail
    env = make_env(cfg_cls, distance_reward_length=length, action_rate_reward_scale=rate_w, action_latency_steps=d)
    try:
        start(env)
        cfg, data, dt = env.cfg, env._robot.data, env.step_dt
        hovering = isinstance(env, HoveringEnv)
        prev = fill(env)
        for t in range(1, 6):
            a = rand_cmd(env)
            reward, terms = step_terms(env, a)
            torch.testing.assert_close(reward, sum(terms.values()))  # nothing added off the books
            rate = torch.zeros(env.num_envs, device=env.device) if hovering and t == 1 else (a - prev).square().sum(1)
            torch.testing.assert_close(terms["action_rate"], rate * rate_w * dt)
            prev = a
            active = 0.0 if hovering and t <= d else 1.0
            dist = torch.linalg.norm(target_w(env) - data.root_pos_w.torch, dim=1)
            expected = {
                "distance_to_goal": (1 - torch.tanh(dist / length)) * distance_weight(env),
                "lin_vel": data.root_lin_vel_b.torch.square().sum(1) * cfg.lin_vel_reward_scale,
                "ang_vel": data.root_ang_vel_b.torch.square().sum(1) * cfg.ang_vel_reward_scale,
            }
            for key, value in expected.items():
                torch.testing.assert_close(terms[key], value * dt * active, msg=key)

        # env 0 resets: its first step's rate starts again from the fill
        reset_env0(env, rand_cmd(env))
        a = rand_cmd(env)
        _, terms = step_terms(env, a)
        first = 0.0 if hovering else (rate_w * (a[0] - fill(env)[0]).square().sum() * dt).item()
        assert terms["action_rate"][0].item() == pytest.approx(first, abs=1e-7)
    finally:
        env.close()
