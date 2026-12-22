"""Helpers shared by the Isaac Sim env tests. Import only after ``AppLauncher`` has started the app."""

from __future__ import annotations

import torch

import omni.usd
from isaaclab.utils.math import matrix_from_quat, subtract_frame_transforms

import CrazyPlayGround.tasks.direct.hovering  # noqa: F401  (registers the gym IDs)
import CrazyPlayGround.tasks.direct.track  # noqa: F401
from CrazyPlayGround.tasks.direct.hovering.hovering_env import (
    AttHoveringEnvCfg,
    HoveringEnv,
    PosHoveringEnvCfg,
    RateHoveringEnvCfg,
    VelHoveringEnvCfg,
)
from CrazyPlayGround.tasks.direct.track.tracking_env import (
    AttTrackingEnvCfg,
    PosTrackingEnvCfg,
    RateTrackingEnvCfg,
    TrackingEnv,
    TrackingEnvCfg,
    VelTrackingEnvCfg,
)

N = 4  # default number of envs

# gym ID, cfg class, env class, action dim, size of one observation frame
ENVS = [
    ("Pos-Hovering", PosHoveringEnvCfg, HoveringEnv, 3, 6),
    ("Vel-Hovering", VelHoveringEnvCfg, HoveringEnv, 3, 6),
    ("Att-Hovering", AttHoveringEnvCfg, HoveringEnv, 4, 18),
    ("Rate-Hovering", RateHoveringEnvCfg, HoveringEnv, 4, 18),
    ("Pos-Tracking", PosTrackingEnvCfg, TrackingEnv, 3, 27),
    ("Vel-Tracking", VelTrackingEnvCfg, TrackingEnv, 3, 27),
    ("Att-Tracking", AttTrackingEnvCfg, TrackingEnv, 4, 27),
    ("Rate-Tracking", RateTrackingEnvCfg, TrackingEnv, 4, 27),
]


def make_env(cfg_cls, num_envs: int = N, crashes: bool = False, **knobs):
    """Build the env of ``cfg_cls`` on a fresh stage, knobs set after the cfg is built, as Hydra does.

    Args:
        cfg_cls: a Hovering or Tracking cfg class.
        num_envs: number of envs.
        crashes: keep the env's own termination. False (default) keeps only the timeout, so random
            commands cannot reset an env mid-test; the tests force resets through the timeout.
        **knobs: cfg fields to override.
    """
    omni.usd.get_context().new_stage()
    cfg = cfg_cls()
    cfg.scene.num_envs = num_envs
    cfg.debug_vis = False
    for key, value in knobs.items():
        setattr(cfg, key, value)
    env_cls = TrackingEnv if issubclass(cfg_cls, TrackingEnvCfg) else HoveringEnv
    env = env_cls(cfg)
    if not crashes:
        env._get_dones = lambda: (
            torch.zeros_like(env.reset_terminated), env.episode_length_buf >= env.max_episode_length - 1
        )
    return env


def frame(env) -> torch.Tensor:
    """Clean observation frame recomputed from the sim state, independent of the env's buffers.

    Returns:
        (num_envs, frame dim): Hovering [lin_vel_b, goal_b(, rot_mat(9), ang_vel_b)];
        Tracking [future waypoints_b (3F), lin_vel_b, ang_vel_b, rot_mat(9)].
    """
    data = env._robot.data
    pos_w, quat = data.root_pos_w.torch, data.root_quat_w.torch
    if isinstance(env, TrackingEnv):
        ids = torch.arange(env.num_envs, device=env.device)
        waypoints_w = env._compute_traj(env.cfg.future_traj_steps, ids, env.cfg.traj_step_size)
        rpos = [subtract_frame_transforms(pos_w, quat, waypoints_w[:, i])[0] for i in range(env.cfg.future_traj_steps)]
        return torch.cat(rpos + [data.root_lin_vel_b.torch, data.root_ang_vel_b.torch, matrix_from_quat(quat).reshape(env.num_envs, 9)], dim=-1)
    goal_b, _ = subtract_frame_transforms(pos_w, quat, env._desired_pos_w)
    parts = [data.root_lin_vel_b.torch, goal_b]
    if env.cfg.obs_attitude:
        parts += [matrix_from_quat(quat).reshape(env.num_envs, 9), data.root_ang_vel_b.torch]
    return torch.cat(parts, dim=-1)


def start(env):
    """Reset, return (first observation, its clean frame), then zero the episode clocks.

    The full reset randomises ``episode_length_buf``; zeroing it means no env times out during a
    test unless the test forces it (``env.episode_length_buf[i] = env.max_episode_length - 1``).
    """
    obs, _ = env.reset()
    f0 = frame(env)
    env.episode_length_buf[:] = 0
    return obs, f0


def fill(env) -> torch.Tensor:
    """(num_envs, A) value of the empty action-history slots after a reset.

    Hovering: ``history_fill_value`` (-10, never sent). Tracking: the hover command.
    """
    if isinstance(env, TrackingEnv):
        return env._hover_cmd.expand(env.num_envs, env.cfg.action_space).clone()
    return torch.full((env.num_envs, env.cfg.action_space), env.cfg.history_fill_value, device=env.device)


def held(env) -> torch.Tensor:
    """(num_envs, A) what the controller gets before the first delayed command arrives.

    Hovering: 0 (the warm-up hold replaces it by an exact m*g). Tracking: the hover command.
    """
    if isinstance(env, TrackingEnv):
        return fill(env)
    return torch.zeros(env.num_envs, env.cfg.action_space, device=env.device)


def target_w(env) -> torch.Tensor:
    """(num_envs, 3) world-frame point the distance reward is scored against, m."""
    if isinstance(env, TrackingEnv):
        return env._current_ref_w(torch.arange(env.num_envs, device=env.device))
    return env._desired_pos_w


def distance_weight(env) -> float:
    """Weight of the distance-reward term."""
    if isinstance(env, TrackingEnv):
        return env.cfg.pos_reward_scale
    return env.cfg.distance_to_goal_reward_scale


def window(seq, t: int, n: int) -> torch.Tensor:
    """seq[t-n+1..t] stacked oldest first on dim 1; indices below 0 clamp to seq[0]."""
    return torch.stack([seq[max(i, 0)] for i in range(t - n + 1, t + 1)], dim=1)


def split(env, obs, k: int, m: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Policy observation -> ((num_envs, k, frame dim) frames, (num_envs, m, A) commands), oldest first."""
    p = obs["policy"]
    d = p.shape[1] - m * env.cfg.action_space
    return p[:, :d].view(env.num_envs, k, d // k), p[:, d:].view(env.num_envs, m, env.cfg.action_space)


def rand_cmd(env, scale: float = 1.0) -> torch.Tensor:
    """(num_envs, A) command, different for every env and channel, uniform in [-scale, scale]."""
    return torch.empty(env.num_envs, env.cfg.action_space, device=env.device).uniform_(-scale, scale)


def step_terms(env, cmd):
    """Step once and return (reward, {key: how much that episode sum grew this step})."""
    before = {k: v.clone() for k, v in env._episode_sums.items()}
    _, reward, *_ = env.step(cmd)
    return reward, {k: env._episode_sums[k] - before[k] for k in before}
