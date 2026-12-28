"""Reference, observation and flight to the start for exec_track.py, as TrackingEnv defines them."""

from __future__ import annotations

import logging
import math
from typing import Optional, Sequence

import torch

from .trajectories import TRAJECTORIES, build_lap, interp_waypoints
from .utils import (ARENA_FENCE, ARENA_MAX_HEIGHT_M, ARENA_MIN_HEIGHT_M, Fence, go_to_unless_landing, hover_for,
                    positive_float, quat_apply, quat_inv, quat_to_rotmat_flat, takeoff_unless_landing)

logger = logging.getLogger("CrazyflieRL")

# ── Reference (TrackingEnvCfg names in brackets) ───────────────────────────────
TRAJ_TYPE      = "lemniscate"     # [trajectory_type]
TRAJ_SCALE     = [1.5, 1.5, 1.0]  # [traj_scale_range, traj_z_scale_range] m
TRAJ_ORIGIN    = [0.0, 0.0, 1.0]  # world-frame centre, m
TRAJ_C         = 0.0              # [traj_c_range] 0: flat lap
TRAJ_SPEED     = 1.0              # m/s without traj_speed_range
FUTURE_STEPS   = 4                # [future_traj_steps] look-ahead points in the observation
TRAJ_STEP_SIZE = 5.0              # [traj_step_size] policy steps between look-ahead points
CONTROL_DT     = 0.01             # policy step, s: decimation 5 x sim.dt 0.002
REF_FENCE_MARGIN = 0.2            # m

# ── Flight to the start ────────────────────────────────────────────────────────
TAKEOFF_DURATION_S  = 3.0
GOTO_SPEED          = 0.5         # m/s
GOTO_MIN_DURATION_S = 2.0
STABILIZE_PAUSE_S   = 1.0

# ── Policy input (must match TrackingEnv._get_observations) ────────────────────
OBS_STEP_DIM = 3 * FUTURE_STEPS + 15  # 27
OBS_FIELDS = ([f"rpos{i}_b_{c}" for i in range(1, FUTURE_STEPS + 1) for c in "xyz"]
              + [f"lin_vel_b_{c}" for c in "xyz"] + [f"ang_vel_b_{c}" for c in "xyz"]
              + [f"obs_rotmat_{i}" for i in range(9)])


class Reference:
    """One lap at constant speed. scale and origin (x, y, z) in m, world frame; speed in m/s."""

    def __init__(self, traj_type: str = TRAJ_TYPE, scale: Sequence[float] = TRAJ_SCALE,
                 speed: float = TRAJ_SPEED, c: float = TRAJ_C, origin: Sequence[float] = TRAJ_ORIGIN,
                 device: torch.device = torch.device("cpu")):
        if traj_type not in TRAJECTORIES:
            raise ValueError(f"unknown trajectory {traj_type!r}; known: {sorted(TRAJECTORIES)}")
        if speed <= 0 or any(s <= 0 for s in scale):
            raise ValueError(f"speed and scale must be positive, got speed {speed}, scale {list(scale)}")
        self.traj_type, self.scale, self.speed = traj_type, [float(s) for s in scale], float(speed)
        self.c, self.origin, self.device = float(c), [float(o) for o in origin], device
        waypoints_w, length = build_lap(traj_type, self.scale, self.origin, c=self.c)
        self.waypoints_w = waypoints_w.to(device)  # (k+1, 3) world frame, m
        self.length = length.to(device)      # (), m
        self._speed = torch.tensor(self.speed, device=device)
        self._offsets = TRAJ_STEP_SIZE * torch.arange(1, FUTURE_STEPS + 1, device=device).float()

    def at_distance(self, distance: torch.Tensor) -> torch.Tensor:
        """(S,) distances along the lap, m -> (S, 3) world frame, m."""
        return interp_waypoints(self.waypoints_w[None], self.length[None], distance[None])[0]

    def waypoints(self, step: int) -> torch.Tensor:
        """(FUTURE_STEPS, 3) look-ahead points of `step`, world frame, m."""
        time = (float(step) + self._offsets) * CONTROL_DT  # s
        return self.at_distance(self._speed * time)

    def scored(self, step: int) -> torch.Tensor:
        """(3,) point TrackingEnv scores `step` against, world frame, m."""
        return self.waypoints(step)[0]

    def distance(self, step: int) -> float:
        """Distance covered by the scored point, m."""
        return self.speed * (step + TRAJ_STEP_SIZE) * CONTROL_DT

    def start(self) -> torch.Tensor:
        """(3,) start of the lap, world frame, m."""
        return self.at_distance(torch.zeros(1, device=self.device))[0]

    def limit_check(self, fence: Fence = ARENA_FENCE, margin: float = REF_FENCE_MARGIN) -> Optional[str]:
        """None if the lap stays `margin` m inside `fence`, else an error message."""
        ref = self.waypoints_w.double().cpu()
        lo = torch.tensor(fence.lo, dtype=torch.float64) + margin - 1e-9
        hi = torch.tensor(fence.hi, dtype=torch.float64) - margin + 1e-9
        if ((ref >= lo) & (ref <= hi)).all():
            return None
        ref_lo = [round(v, 2) for v in ref.min(dim=0).values.tolist()]
        ref_hi = [round(v, 2) for v in ref.max(dim=0).values.tolist()]
        return (f"{self.traj_type} at scale {self.scale} spans {ref_lo}..{ref_hi} m, closer than "
                f"{margin} m to ARENA_FENCE {fence.lo}..{fence.hi}")

    def metadata(self) -> dict:
        """For the recording's footer."""
        return {"trajectory": self.traj_type, "traj_scale_m": str(self.scale), "traj_speed_m_s": str(self.speed),
                "traj_origin_m": str(self.origin), "traj_c": str(self.c),
                "traj_lap_length_m": f"{self.length.item():.4f}", "traj_clock": "linear speed (#96)"}


def build_observation(pos_w: torch.Tensor, vel_w: torch.Tensor, ang_vel_b: torch.Tensor,
                      quat_wxyz: torch.Tensor, waypoints_w: torch.Tensor) -> torch.Tensor:
    """(27,) frame: rpos_1..4_b | lin_vel_b | ang_vel_b | rot_mat (row-major). Inputs: world frame m, m/s;
    body rad/s; wxyz."""
    q_inv = quat_inv(quat_wxyz)
    rpos_b = [quat_apply(q_inv, waypoints_w[i] - pos_w) for i in range(FUTURE_STEPS)]
    lin_vel_b = quat_apply(q_inv, vel_w)
    return torch.cat(rpos_b + [lin_vel_b, ang_vel_b, quat_to_rotmat_flat(quat_wxyz)], dim=-1)


def take_off(controller, height: float, stale_timeout_s: float) -> bool:
    """Arm and take off to `height` m; False if the flight must end."""
    controller.cf.param.set_value("commander.enHighLevel", "1")
    controller.cf.platform.send_arming_request(True)
    logger.info(f"Takeoff to {height} m ...")
    if not takeoff_unless_landing(controller, height, TAKEOFF_DURATION_S):
        return False
    if not hover_for(controller, TAKEOFF_DURATION_S + STABILIZE_PAUSE_S, stale_timeout_s):
        return False
    logger.info(f"Takeoff complete. Current pos: {controller.current_pos}")
    return True


def go_to_trajectory_start(controller, start_w: torch.Tensor, stale_timeout_s: float) -> bool:
    """Fly to `start_w` (3,) m; False if the flight must end."""
    with controller.lock:
        dist = (start_w - controller.current_pos).norm().item()
    duration = max(GOTO_MIN_DURATION_S, dist / GOTO_SPEED)
    logger.info(f"Go to trajectory start {[round(v, 2) for v in start_w.tolist()]} ({dist:.2f} m, {duration:.1f} s) ...")
    if not go_to_unless_landing(controller, start_w.tolist(), duration):
        return False
    if not hover_for(controller, duration + STABILIZE_PAUSE_S, stale_timeout_s):
        return False
    logger.info(f"At trajectory start. Current pos: {controller.current_pos}")
    return True


# ── Command line ───────────────────────────────────────────────────────────────

def add_trajectory_args(parser) -> None:
    parser.add_argument("--trajectory", choices=sorted(TRAJECTORIES), default=None,
                        help=f"Reference shape (default: the run's trajectory_type, else {TRAJ_TYPE}).")
    parser.add_argument("--traj-scale", type=float, default=TRAJ_SCALE[0], metavar="XY",
                        help=f"XY scale of the shape in m, the circle's radius (default: {TRAJ_SCALE[0]}). "
                             f"The script refuses a lap that comes closer than {REF_FENCE_MARGIN} m to the "
                             f"arena fence: the circle fits up to 1.5.")
    parser.add_argument("--traj-speed", type=positive_float, default=None, metavar="M_S",
                        help="Constant speed along the lap in m/s (default: the middle of the run's "
                             f"traj_speed_range, else {TRAJ_SPEED}). Runs trained before #96 read that "
                             "range in rad/s: they fly here at a linear speed they never saw.")
    parser.add_argument("--takeoff-height", type=float, default=None,
                        help=f"High-level-commander takeoff height in m, within the arena fence "
                             f"{ARENA_MIN_HEIGHT_M}-{ARENA_MAX_HEIGHT_M} (default: the trajectory's z, "
                             f"{TRAJ_ORIGIN[2]}). The go_to the start then reaches the trajectory.")


def _outside(value: float, bounds) -> bool:
    return isinstance(bounds, list) and len(bounds) == 2 and not bounds[0] <= value <= bounds[1]


def reference_from_args(args, env_cfg: dict, parser, device: torch.device) -> Reference:
    """Reference from the flags and the run; warns outside the training ranges."""
    if args.takeoff_height is not None and not ARENA_MIN_HEIGHT_M <= args.takeoff_height <= ARENA_MAX_HEIGHT_M:
        parser.error(f"--takeoff-height must be within the arena fence, between {ARENA_MIN_HEIGHT_M} m and "
                     f"{ARENA_MAX_HEIGHT_M} m, got {args.takeoff_height}")
    if args.traj_scale <= 0:
        parser.error(f"--traj-scale must be positive, got {args.traj_scale}")

    trained_type = env_cfg.get("trajectory_type")
    traj_type = args.trajectory or (trained_type if trained_type in TRAJECTORIES else TRAJ_TYPE)
    if trained_type and traj_type != trained_type:
        logger.warning(f"Flying a {traj_type}; the policy was trained on a {trained_type}")

    speed_range = env_cfg.get("traj_speed_range")
    if args.traj_speed is not None:
        speed = args.traj_speed
    elif isinstance(speed_range, list) and len(speed_range) == 2:
        speed = 0.5 * (speed_range[0] + speed_range[1])
    else:
        speed = TRAJ_SPEED
    if _outside(speed, speed_range):
        logger.warning(f"--traj-speed {speed} m/s is outside the run's traj_speed_range {speed_range}")
    if _outside(args.traj_scale, env_cfg.get("traj_scale_range")):
        logger.warning(f"--traj-scale {args.traj_scale} m is outside the run's traj_scale_range "
                       f"{env_cfg['traj_scale_range']}")

    reference = Reference(traj_type, [args.traj_scale, args.traj_scale, TRAJ_SCALE[2]], speed, device=device)
    error = reference.limit_check()
    if error:
        parser.error(error)
    logger.info(f"Reference: {traj_type}, scale {reference.scale} m, {speed:g} m/s, "
                f"lap {reference.length.item():.2f} m ({reference.length.item() / speed:.1f} s)")
    return reference
