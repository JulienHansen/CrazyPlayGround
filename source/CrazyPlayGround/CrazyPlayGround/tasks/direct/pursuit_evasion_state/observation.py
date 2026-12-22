"""Observation and action conversion of the state-based pursuit-evasion task, in pure torch.

Everything here is TorchScript-compatible and has no Isaac Lab import: the environment and the exported
flight policy call the same functions, so the policy sees the same numbers in simulation and in flight.

Inputs (batch B, float32): own position ``pos_w`` [B, 3] (m, world, z up), attitude ``quat_wxyz`` [B, 4]
(body to world, w first), velocity ``vel_w`` [B, 3] (m/s, world), body rates ``ang_vel_b`` [B, 3] (rad/s,
body x forward, y left, z up), the opponent's ``opp_pos_w`` / ``opp_vel_w`` [B, 3] and the previous action
``prev_action`` [B, 4]; the arena corners ``arena_lo`` / ``arena_hi`` [3] (m, world).

Observation, OBS_DIM = 32 values:

    0-2    own position, centred on the arena and divided by its half size
    3-11   body-to-world rotation matrix, row-major
    12-14  own velocity in the body frame / VEL_SCALE
    15-17  body rates / RATE_SCALE
    18-20  opponent position minus own, body frame / POS_SCALE
    21-23  opponent position minus own, world frame / POS_SCALE
    24-26  opponent velocity minus own, world frame / VEL_SCALE
    27     distance to the opponent / POS_SCALE
    28-31  previous action

Action [roll rate, pitch rate, yaw rate, thrust] in [-1, 1], as in Rate-Hovering: rate = a * max_body_rate
(a > 0 gives a positive body rate, FLU); thrust from ``min_thrust`` at a = -1 to ``max_thrust`` at a = +1. The flight
script maps its action differently (thrust16 = 10001 + (a + 1) * 50 * 499.99); :func:`flight_action` converts.
"""

from __future__ import annotations

import math

import torch

OBS_DIM = 32
ACTION_DIM = 4
POS_SCALE = 4.0  # m
VEL_SCALE = 3.0  # m/s
RATE_SCALE = math.pi  # rad/s
THRUST16_LOW = 10001.0  # thrust16 at a = -1 (0 %)
THRUST16_PER_PERCENT = 499.99  # thrust16 per thrust percent
# TorchScript cannot read module globals: the functions below write these values as literals.
OBS_VERSION = "pe-state-v1"


def rotation_matrix(quat_wxyz: torch.Tensor) -> torch.Tensor:
    """Body-to-world rotation matrices [B, 3, 3] of unit quaternions [B, 4] (w, x, y, z)."""
    q = quat_wxyz / torch.linalg.norm(quat_wxyz, dim=-1, keepdim=True)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    rows = [
        torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], dim=-1),
        torch.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], dim=-1),
        torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], dim=-1),
    ]
    return torch.stack(rows, dim=1)


def observe(
    pos_w: torch.Tensor,
    quat_wxyz: torch.Tensor,
    vel_w: torch.Tensor,
    ang_vel_b: torch.Tensor,
    opp_pos_w: torch.Tensor,
    opp_vel_w: torch.Tensor,
    prev_action: torch.Tensor,
    arena_lo: torch.Tensor,
    arena_hi: torch.Tensor,
) -> torch.Tensor:
    """Observation [B, OBS_DIM] (module docstring)."""
    rot = rotation_matrix(quat_wxyz)
    rot_t = rot.transpose(1, 2)
    centre = 0.5 * (arena_lo + arena_hi)
    half = 0.5 * (arena_hi - arena_lo)
    rel_w = opp_pos_w - pos_w
    rel_b = torch.bmm(rot_t, rel_w.unsqueeze(-1)).squeeze(-1)
    vel_b = torch.bmm(rot_t, vel_w.unsqueeze(-1)).squeeze(-1)
    dist = torch.linalg.norm(rel_w, dim=-1, keepdim=True)
    return torch.cat(
        [
            (pos_w - centre) / half,
            rot.reshape(-1, 9),
            vel_b / 3.0,
            ang_vel_b / 3.141592653589793,
            rel_b / 4.0,
            rel_w / 4.0,
            (opp_vel_w - vel_w) / 3.0,
            dist / 4.0,
            prev_action,
        ],
        dim=-1,
    )


def body_rate_setpoint(action: torch.Tensor, max_body_rate: float) -> torch.Tensor:
    """Body-rate setpoints [B, 3] in rad/s: the action [B, 4], clipped to [-1, 1], times ``max_body_rate`` (rad/s)."""
    return action[:, :3].clamp(-1.0, 1.0) * max_body_rate


def thrust_setpoint(action: torch.Tensor, min_thrust: float, max_thrust: float) -> torch.Tensor:
    """Collective thrust [B, 1] in N: ``min_thrust`` at a = -1, ``max_thrust`` at a = +1, linear in between."""
    a = action[:, 3:4].clamp(-1.0, 1.0)
    return min_thrust + (a + 1.0) * 0.5 * (max_thrust - min_thrust)


def flight_action(action: torch.Tensor, min_thrust: float, max_thrust: float, newton_per_thrust16: float) -> torch.Tensor:
    """Action [B, 4] for the flight script, which sends rates = a * rate_limit_dps and thrust16 = 10001 + (a + 1) * 50
    * 499.99: the rates unchanged (rate_limit_dps = max_body_rate), the thrust remapped so the drone gets the thrust
    of :func:`thrust_setpoint`, clipped to the flight range [10001, 60000]."""
    thrust16 = thrust_setpoint(action, min_thrust, max_thrust) / newton_per_thrust16
    flight_thrust = ((thrust16 - 10001.0) / 499.99 / 50.0 - 1.0).clamp(-1.0, 1.0)
    return torch.cat([action[:, :3].clamp(-1.0, 1.0), flight_thrust], dim=-1)


def flight_thrust16(flight: torch.Tensor) -> torch.Tensor:
    """thrust16 [B, 1] the flight script sends for a flight action [B, 4]."""
    percent = ((flight[:, 3:4] + 1.0) * 50.0).clamp(0.0, 100.0)
    return 10001.0 + percent * 499.99


def env_action(flight: torch.Tensor, min_thrust: float, max_thrust: float, newton_per_thrust16: float) -> torch.Tensor:
    """Action [B, 4] of the env map that gives the same rates and thrust as a flight action (inverse of
    :func:`flight_action` inside the flight range)."""
    thrust = flight_thrust16(flight) * newton_per_thrust16
    a = 2.0 * (thrust - min_thrust) / (max_thrust - min_thrust) - 1.0
    return torch.cat([flight[:, :3].clamp(-1.0, 1.0), a.clamp(-1.0, 1.0)], dim=-1)
