"""Tensor logic shared by the Hovering and Tracking envs: config checks, command history and latency,
observation window, sim-to-real draws, distance reward, curriculum and episode means.

Pure torch, no isaaclab import, so ``tests/test_env_core_*.py`` run it on a CPU without Isaac Sim.
The envs keep their state (``cmd_history``, ``obs_window``, ...) as plain tensors and call these
functions on them. The ``draw_*`` functions consume the global torch RNG in a fixed order: call them
in the same order to reproduce a seeded run.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import torch

logger = logging.getLogger(__name__)

# ── config checks ───────────────────────────────────────────────────────────────────────────────


def _raise_first(checks: list[tuple[bool, str]]):
    for ok, msg in checks:
        if not ok:
            raise ValueError(msg)


def _warn_noise_knobs(cfg):
    if not cfg.add_noise and (cfg.noise_corr or cfg.noise_bias_std):
        logger.warning("noise_corr and noise_bias_std have no effect without add_noise=True")


def common_checks(cfg) -> list[tuple[bool, str]]:
    """(ok, message) for the knobs both envs share: history, latency, noise, wind, actuation, reward length."""
    wind_lo, wind_hi = cfg.wind_force_range
    thrust_lo, thrust_hi = cfg.thrust_scale_range
    torque_lo, torque_hi = cfg.torque_scale_range
    return [
        (cfg.obs_input_hist >= 1, f"obs_input_hist must be >= 1, got {cfg.obs_input_hist}"),
        (cfg.action_input_hist >= 0, f"action_input_hist must be >= 0, got {cfg.action_input_hist}"),
        (cfg.action_latency_steps >= 0, f"action_latency_steps must be >= 0, got {cfg.action_latency_steps}"),
        (
            not cfg.action_latency_max_steps or cfg.action_latency_max_steps >= cfg.action_latency_steps,
            f"action_latency_max_steps must be 0 or >= action_latency_steps ({cfg.action_latency_steps}), "
            f"got {cfg.action_latency_max_steps}",
        ),
        (0.0 <= cfg.noise_corr < 1.0, f"noise_corr must be in [0, 1), got {cfg.noise_corr}"),
        (cfg.noise_bias_std >= 0.0, f"noise_bias_std must be >= 0, got {cfg.noise_bias_std}"),
        (0.0 <= wind_lo <= wind_hi, f"wind_force_range must satisfy 0 <= min <= max, got {cfg.wind_force_range}"),
        (0.0 < thrust_lo <= thrust_hi, f"thrust_scale_range must satisfy 0 < min <= max, got {cfg.thrust_scale_range}"),
        (0.0 < torque_lo <= torque_hi, f"torque_scale_range must satisfy 0 < min <= max, got {cfg.torque_scale_range}"),
        (cfg.distance_reward_length > 0.0, f"distance_reward_length must be > 0, got {cfg.distance_reward_length}"),
        (
            len(cfg.distance_reward_scales) > 0 and all(s > 0.0 for s in cfg.distance_reward_scales),
            f"distance_reward_scales must be non-empty and all > 0, got {cfg.distance_reward_scales}",
        ),
    ]


HOVERING_CONTROL_MODES = ("position", "velocity", "attitude", "body_rate")


def check_hovering(cfg):
    """Reject Hovering knob values that can't work (raises ValueError); warn about inert noise knobs."""
    if cfg.control_mode not in HOVERING_CONTROL_MODES:
        raise ValueError(f"control_mode must be one of {HOVERING_CONTROL_MODES}, got {cfg.control_mode!r}")
    mode = cfg.control_mode
    checks = []
    if mode == "position":
        checks.append((cfg.max_position_delta > 0.0, f"max_position_delta must be > 0, got {cfg.max_position_delta}"))
    elif mode == "velocity":
        checks.append((cfg.max_velocity > 0.0, f"max_velocity must be > 0, got {cfg.max_velocity}"))
    elif mode == "attitude":
        checks.append((cfg.max_roll_pitch > 0.0, f"max_roll_pitch must be > 0, got {cfg.max_roll_pitch}"))
        checks.append((cfg.max_yaw_rate >= 0.0, f"max_yaw_rate must be >= 0, got {cfg.max_yaw_rate}"))
    elif mode == "body_rate":
        checks.append((cfg.max_body_rate > 0.0, f"max_body_rate must be > 0, got {cfg.max_body_rate}"))
    if mode in ("attitude", "body_rate"):
        checks.append((
            # max None is derived from the yaml cap (> 1) and checked against it in the env
            0.0 < cfg.min_thrust_scale <= 1.0 and (cfg.max_thrust_scale is None or 1.0 <= cfg.max_thrust_scale),
            "thrust scales must satisfy 0 < min_thrust_scale <= 1 <= max_thrust_scale, "
            f"got ({cfg.min_thrust_scale}, {cfg.max_thrust_scale})",
        ))
    tau_lo, tau_hi = cfg.motor_tau_range
    checks.append((0.0 <= tau_lo <= tau_hi, f"motor_tau_range must satisfy 0 <= min <= max, got {cfg.motor_tau_range}"))
    checks += common_checks(cfg)
    checks += [
        (
            not -1.0 <= cfg.history_fill_value <= 1.0,
            f"history_fill_value must lie outside the action range [-1, 1], got {cfg.history_fill_value}",
        ),
        (
            cfg.distance_reward_shape in ("tanh", "multiexp"),
            "distance_reward_shape must be 'tanh' or 'multiexp' (a single exponential is 'multiexp' "
            f"with distance_reward_scales=[1.0]), got {cfg.distance_reward_shape!r}",
        ),
        (
            0.0 <= cfg.distance_reward_curriculum_ratio <= 1.0,
            f"distance_reward_curriculum_ratio must be in [0, 1], got {cfg.distance_reward_curriculum_ratio}",
        ),
        (
            cfg.distance_reward_curriculum_ratio == 0.0 or cfg.total_steps > 0,
            f"distance_reward_curriculum_ratio > 0 requires total_steps > 0, got {cfg.total_steps}",
        ),
        (
            not cfg.distance_reward_curriculum_ratio
            or 0.0 < cfg.distance_reward_length_min <= cfg.distance_reward_length,
            f"distance_reward_length_min must be in (0, distance_reward_length={cfg.distance_reward_length}], "
            f"got {cfg.distance_reward_length_min}",
        ),
    ]
    _raise_first(checks)
    _warn_noise_knobs(cfg)


def check_tracking(cfg):
    """Reject Tracking knob values that can't work (raises ValueError); warn about inert noise knobs."""
    speed_lo, speed_hi = cfg.traj_speed_range
    checks = [
        (0.0 < speed_lo <= speed_hi, f"traj_speed_range must satisfy 0 < min <= max, got {cfg.traj_speed_range}"),
        (cfg.future_traj_steps >= 1, f"future_traj_steps must be >= 1, got {cfg.future_traj_steps}"),
        (cfg.noise_std >= 0.0, f"noise_std must be >= 0, got {cfg.noise_std}"),
    ]
    checks += common_checks(cfg)
    checks += [
        (
            cfg.distance_reward_shape in ("tanh", "exp", "multiexp"),
            f"distance_reward_shape must be 'tanh', 'exp' or 'multiexp', got {cfg.distance_reward_shape!r}",
        ),
        (cfg.traj_yaw_range[0] <= cfg.traj_yaw_range[1], f"traj_yaw_range must satisfy min <= max, got {cfg.traj_yaw_range}"),
        (cfg.spawn_xy_offset >= 0.0, f"spawn_xy_offset must be >= 0, got {cfg.spawn_xy_offset}"),
        (cfg.spawn_z_offset >= 0.0, f"spawn_z_offset must be >= 0, got {cfg.spawn_z_offset}"),
        (
            cfg.traj_phase_range[0] <= cfg.traj_phase_range[1],
            f"traj_phase_range must satisfy min <= max, got {cfg.traj_phase_range}",
        ),
    ]
    tau_lo, tau_hi = cfg.motor_tau_range
    tau_down_lo, tau_down_hi = cfg.motor_tau_down_range or (0.0, 0.0)
    checks += [
        (0.0 <= tau_lo <= tau_hi, f"motor_tau_range must satisfy 0 <= min <= max, got {cfg.motor_tau_range}"),
        (
            0.0 <= tau_down_lo <= tau_down_hi,
            f"motor_tau_down_range must be None or satisfy 0 <= min <= max, got {cfg.motor_tau_down_range}",
        ),
    ]
    mode = getattr(cfg, "control_mode", None)
    if mode in ("attitude", "body_rate"):
        # the hover command (history reset value) must be a reachable thrust;
        # max None is derived from the yaml cap (> 1) and checked against it in the env
        lo, hi = cfg.min_thrust_scale, cfg.max_thrust_scale
        checks.append((
            0.0 < lo <= 1.0 and (hi is None or (1.0 <= hi and lo < hi)),
            f"min/max_thrust_scale must satisfy 0 < min <= 1 <= max and min < max, got {lo} / {hi}",
        ))
    if mode == "body_rate":
        checks.append((cfg.max_body_rate > 0.0, f"max_body_rate must be > 0, got {cfg.max_body_rate}"))
    _raise_first(checks)
    _warn_noise_knobs(cfg)


# ── command history and latency ─────────────────────────────────────────────────────────────────


def push_command(history: torch.Tensor, commanded: torch.Tensor) -> torch.Tensor:
    """Drop the oldest slot and append the new command.

    Args:
        history: (num_envs, L, A) last commands, newest last.
        commanded: (num_envs, A) command of this step, already clamped.

    Returns:
        (num_envs, L, A) the new history.
    """
    return torch.cat([history[:, 1:], commanded.unsqueeze(1)], dim=1)


def delayed_command(history: torch.Tensor, delay_steps: torch.Tensor, env_idx: torch.Tensor) -> torch.Tensor:
    """(num_envs, A) the command sent ``delay_steps[i]`` steps ago, per env (0 = the newest)."""
    slot = history.shape[1] - 1 - delay_steps
    return history[env_idx, slot]


def newest_commands(history: torch.Tensor, m: int) -> torch.Tensor:
    """(num_envs, m, A) the m newest commands, oldest first; m = 0 gives an empty tensor."""
    return history.narrow(1, history.shape[1] - m, m)


def command_rate_sq(history: torch.Tensor) -> torch.Tensor:
    """(num_envs,) ||c_t - c_{t-1}||^2 between the two newest commands."""
    return torch.sum(torch.square(history[:, -1] - history[:, -2]), dim=1)


def command_buffer_length(action_input_hist: int, delay_max_steps: int) -> int:
    """Slots needed for the action history, the largest delay, and the action-rate term (>= 2)."""
    return max(action_input_hist, delay_max_steps + 1, 2)


# ── observation window ──────────────────────────────────────────────────────────────────────────


def push_obs_window(window: torch.Tensor, obs: torch.Tensor, fresh: torch.Tensor) -> torch.Tensor:
    """Shift ``obs`` into the window; envs flagged ``fresh`` (just reset) get K copies of it instead.

    Args:
        window: (num_envs, K, D) observation frames, oldest first.
        obs: (num_envs, D) the newest frame.
        fresh: (num_envs,) bool, True for envs whose window must not mix two episodes.

    Returns:
        (num_envs, K, D) the new window. The caller clears ``fresh``.
    """
    new = obs.unsqueeze(1)
    shifted = torch.cat([window[:, 1:], new], dim=1)
    return torch.where(fresh[:, None, None], new.expand_as(shifted), shifted)


# ── sim-to-real draws ───────────────────────────────────────────────────────────────────────────


def ar1_step(state: torch.Tensor, rho: float) -> torch.Tensor:
    """n_t = rho * n_{t-1} + sqrt(1 - rho^2) * eps_t: unit stationary variance; rho = 0 is white noise."""
    return rho * state + (1.0 - rho * rho) ** 0.5 * torch.randn_like(state)


def draw_noise_state(n: int, dim: int, device) -> torch.Tensor:
    """(n, dim) N(0, 1): the AR(1) state starts at full strength, not at 0."""
    return torch.randn(n, dim, device=device)


def draw_bias(n: int, dim: int, std: float, device) -> torch.Tensor:
    """(n, dim) constant observation offset per channel, N(0, std^2)."""
    return std * torch.randn(n, dim, device=device)


def draw_wind(n: int, force_range: Sequence[float], device) -> torch.Tensor:
    """(n, 3) world-frame force, N: strength uniform in ``force_range``, direction uniform on the sphere."""
    direction = torch.randn(n, 3, device=device)
    direction = direction / direction.norm(dim=1, keepdim=True)
    strength = torch.empty(n, 1, device=device).uniform_(*force_range)
    return strength * direction


def draw_uniform(n: int, value_range: Sequence[float], device) -> torch.Tensor:
    """(n,) uniform in ``value_range``; (a, a) gives exactly a."""
    return torch.empty(n, device=device).uniform_(*value_range)


def draw_delay(n: int, lo: int, hi: int, device) -> torch.Tensor:
    """(n,) latency in policy steps, uniform over the integers lo..hi."""
    return torch.randint(lo, hi + 1, (n,), device=device)


def actuation_extra(
    thrust: torch.Tensor,
    moment: torch.Tensor,
    thrust_scale: torch.Tensor,
    torque_scale: torch.Tensor,
    active: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Force and torque to add on top of the controller output so the body feels scale x output.

    Args:
        thrust: (num_envs, 1, 3) controller force, body frame, N.
        moment: (num_envs, 1, 3) controller torque, body frame, N m.
        thrust_scale: (num_envs,) actuation effectiveness on the force.
        torque_scale: (num_envs,) actuation effectiveness on the torque.
        active: (num_envs, 1, 1) float, 0 for envs that get nothing extra; None = every env.

    Returns:
        ((num_envs, 1, 3) extra force, (num_envs, 1, 3) extra torque), body frame.
    """
    force = (thrust_scale - 1.0).view(-1, 1, 1) * thrust
    torque = (torque_scale - 1.0).view(-1, 1, 1) * moment
    if active is not None:
        force, torque = active * force, active * torque
    return force, torque


# ── thrust maps ─────────────────────────────────────────────────────────────────────────────────


def thrust_from_action_sym(action: torch.Tensor, t_min: float, t_max: float) -> torch.Tensor:
    """Hovering and Rate-Tracking: action in [-1, 1] -> thrust in [t_min, t_max], N (a = -1 is t_min)."""
    thrust_norm = (action + 1.0) * 0.5
    return t_min + thrust_norm * (t_max - t_min)


def thrust_from_action_unit(action: torch.Tensor, t_min: float, t_max: float) -> torch.Tensor:
    """Tracking: action clamped to [0, 1] -> thrust in [t_min, t_max], N (every a <= 0 is t_min)."""
    return t_min + action.clamp(0.0, 1.0) * (t_max - t_min)


# ── reward and curriculum ───────────────────────────────────────────────────────────────────────


def distance_reward(distance: torch.Tensor, shape: str, length: float, scales) -> torch.Tensor:
    """(num_envs,) distance [m] -> (num_envs,) reward in [0, 1], 1 at distance 0.

    "tanh": 1 - tanh(d / L); "exp": exp(-d / L); "multiexp": mean_k exp(-d / (L * scales_k)).
    ``scales`` is a sequence or a tensor; only "multiexp" reads it.
    """
    if shape == "exp":
        return torch.exp(-distance / length)
    if shape == "multiexp":
        scales = torch.as_tensor(scales, dtype=distance.dtype, device=distance.device)
        return torch.exp(-distance[:, None] / (length * scales)).mean(1)
    return 1.0 - torch.tanh(distance / length)


def curriculum_progress(step_counter: int, ratio: float, total_steps: int) -> float | None:
    """Fraction in [0, 1] of a curriculum lasting ``ratio * total_steps`` steps; None when it is off."""
    duration = int(round(ratio * total_steps))
    if duration <= 0:
        return None
    return min(step_counter / duration, 1.0)


def curriculum_length(length: float, length_min: float, progress: float | None) -> float:
    """L_0 * (L_min / L_0) ** progress: L_0 at the start, L_min at the end, L_0 when off (None)."""
    if progress is None:
        return length
    return length * (length_min / length) ** progress


# ── episode means ───────────────────────────────────────────────────────────────────────────────


def episode_log_means(
    metrics: dict[str, torch.Tensor],
    died: torch.Tensor,
    timed_out: torch.Tensor,
    length: torch.Tensor,
    episode_length_buf: torch.Tensor,
    keys: Sequence[str] | None = None,
    skip_nan: bool = False,
) -> dict[str, torch.Tensor]:
    """Log entries for the episodes ending now: the crash rate, and per-metric means over full episodes.

    Full = timed out, not crashed, and as long as the episode counter (the first episodes after the
    randomised initial reset are shorter, and would bias the means). Crashes count only in the crash
    rate. A mean that is not finite is left out: a NaN would poison skrl's mean over the write interval.

    Args:
        metrics: per-episode values, each (E,).
        died: (E,) bool, the episode ended by a crash.
        timed_out: (E,) bool, the episode ended by the timeout.
        length: (E,) steps recorded in this episode.
        episode_length_buf: (E,) the env's episode counter.
        keys: metrics to average; None = all.
        skip_nan: ignore NaN values inside a metric (a threshold never crossed) instead of averaging them.

    Returns:
        {"Metrics/crash_rate": ..., "Metrics/<key>": ...}, one-element tensors.
    """
    out = {"Metrics/crash_rate": died.float().mean()}
    full = timed_out & ~died & (length == episode_length_buf)
    for key in metrics if keys is None else keys:
        values = metrics[key][full]
        mean = values.nanmean() if skip_nan else values.mean()
        if torch.isfinite(mean):
            out["Metrics/" + key] = mean
    return out
