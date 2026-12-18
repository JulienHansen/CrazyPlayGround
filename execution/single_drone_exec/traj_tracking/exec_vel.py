import os
import sys
import math
import time
import threading
import argparse
import logging
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

import cflib.crtp
from cflib.crazyflie import Crazyflie
from cflib.crazyflie.log import LogConfig

from skrl.models.torch import Model, GaussianMixin
from skrl.agents.torch.ppo import PPO, PPO_CFG
from skrl.resources.preprocessors.torch import RunningStandardScaler

# Make the `common` package importable; appended so it cannot shadow installed modules.
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.trajectories import TRAJECTORIES, build_lap, interp_waypoints, reference_w
from common.utils import (ARENA_FENCE, ARENA_MAX_HEIGHT_M, ARENA_MIN_HEIGHT_M, emergency_land,
                          fly_back_and_land, go_to_unless_landing, land_once, positive_float, positive_int,
                          nonnegative_int, resolve_obs_hist, takeoff_unless_landing,
                          wait_while_flight_continues)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logging.basicConfig(format="{asctime} [{levelname}] {message}",
                    style="{", datefmt="%Y-%m-%d %H:%M:%S", level=logging.INFO)
logger = logging.getLogger("CrazyflieRL")

# ── Safety thresholds ──────────────────────────────────────────────────────────
POS_STALE_TIMEOUT_S    = 0.5   # max seconds without position callback
POS_VARIANCE_THRESHOLD = 0.5   # kalman variance [m²]

# ── Trajectory parameters (within VelTrackingEnvCfg's randomisation ranges) ───
TRAJ_TYPE      = "lemniscate"    # default shape; --trajectory overrides (keys of common.trajectories.TRAJECTORIES)
TRAJ_SPEED     = 0.5             # [m/s]
# Applied to every shape, as in training (traj_scale_range 1.5-3.0 m XY); --traj-scale overrides XY.
# A unit circle is as wide in y as in x, so it fits ARENA_FENCE only up to --traj-scale 0.8.
TRAJ_SCALE     = [1.5, 1.5, 1.0] # [m] X, Y and Z scale
REF_FENCE_MARGIN = 0.2           # [m] the whole reference must stay this far inside ARENA_FENCE
TRAJ_ORIGIN    = [0.0, 0.0, 1.0] # world-frame origin [m]; z = 1 m (TRAJ_C = 0: flat); policy sees only relative positions
TRAJ_C         = 0.0             # lemniscate z-coupling parameter
FUTURE_STEPS   = 4               # lookahead waypoints in observation
TRAJ_STEP_SIZE = 5.0             # sim-steps between consecutive waypoints
CONTROL_DT     = 0.01            # policy step (s) — must match decimation*sim_dt (5*0.002)
GOTO_SPEED        = 0.5          # [m/s] mean speed of the HLC go_to the trajectory start
GOTO_MIN_DURATION_S = 2.0        # shortest go_to, even when already close

# ── Velocity action params ─────────────────────────────────────────────────────
MAX_VELOCITY = 3.0  # m/s  (must match VelTrackingEnvCfg.max_velocity)

# ── Policy input (must match TrackingEnv._get_observations) ───────────────────
OBS_STEP_DIM = 3 * FUTURE_STEPS + 10  # one frame: rpos_1..4 (12) | lin_vel_b | ang_vel_b | quat = 22
ACT_DIM      = 3                      # vx, vy, vz in [-1, 1]


# ── Trajectory utilities ───────────────────────────────────────────────────────

def trajectory_limit_checks(traj_type: str, scale) -> Optional[str]:
    """Pre-flight check: the whole reference path stays REF_FENCE_MARGIN inside ARENA_FENCE.

    Args:
        traj_type: a key of TRAJECTORIES.
        scale: (x, y, z) scale, m.

    Returns:
        None when the whole path fits, otherwise a message giving the path's extent.
    """
    t = torch.linspace(0.0, 2.0 * math.pi, 3601, dtype=torch.float64)
    ref = reference_w(t, traj_type, scale, TRAJ_ORIGIN, c=TRAJ_C)
    lo = torch.tensor(ARENA_FENCE.lo, dtype=torch.float64) + REF_FENCE_MARGIN - 1e-9
    hi = torch.tensor(ARENA_FENCE.hi, dtype=torch.float64) - REF_FENCE_MARGIN + 1e-9
    if ((ref >= lo) & (ref <= hi)).all():
        return None
    ref_lo = [round(v, 2) for v in ref.min(dim=0).values.tolist()]
    ref_hi = [round(v, 2) for v in ref.max(dim=0).values.tolist()]
    return (f"{traj_type} at scale {list(scale)} spans {ref_lo}..{ref_hi} m, closer than "
            f"{REF_FENCE_MARGIN} m to ARENA_FENCE {ARENA_FENCE.lo}..{ARENA_FENCE.hi}")


def trajectory_start_world(traj_type: str = TRAJ_TYPE, scale=TRAJ_SCALE) -> torch.Tensor:
    """Reference position at step 0, where TrackingEnv spawns the drone (_compute_traj, step_size=0).

    Returns:
        (3,) world frame, m.
    """
    return reference_w(torch.tensor(0.0, device=device), traj_type, scale, TRAJ_ORIGIN, c=TRAJ_C)


def compute_waypoints_world(step: int, lap, speed: float) -> torch.Tensor:
    """Compute FUTURE_STEPS lookahead waypoints in world frame.

    Uses the same formula as TrackingEnv._compute_traj (fixed params, no env offset).

    Returns:
        Tensor [FUTURE_STEPS, 3]
    """
    waypoints_w, length = lap
    k = torch.arange(1, FUTURE_STEPS + 1, dtype=torch.float32, device=device)
    distance = speed * (step + k * TRAJ_STEP_SIZE) * CONTROL_DT  # [4] m
    return interp_waypoints(waypoints_w[None], length[None], distance[None])[0]


# ── Quaternion math ────────────────────────────────────────────────────────────

def quat_apply(quat, vec):
    shape = vec.shape
    quat = quat.reshape(-1, 4)
    vec  = vec.reshape(-1, 3)
    xyz  = quat[:, 1:]
    t    = xyz.cross(vec, dim=-1) * 2
    return (vec + quat[:, 0:1] * t + xyz.cross(t, dim=-1)).view(shape)


def quat_conjugate(q):
    shape = q.shape
    q = q.reshape(-1, 4)
    return torch.cat((q[..., 0:1], -q[..., 1:]), dim=-1).view(shape)


def quat_inv(q, eps=1e-9):
    return quat_conjugate(q) / q.pow(2).sum(dim=-1, keepdim=True).clamp(min=eps)


# ── Observation builder ────────────────────────────────────────────────────────

def build_observation(step: int, pos: torch.Tensor, vel_w: torch.Tensor,
                      quat: torch.Tensor, ang_vel_b: torch.Tensor,
                      lap, speed: float) -> torch.Tensor:
    """Build one 22-D frame (OBS_STEP_DIM) matching TrackingEnv._get_observations().

    Layout: rpos_1..4 (3×4=12) | lin_vel_b (3) | ang_vel_b (3) | quat (4) = 22
    """
    waypoints_w = compute_waypoints_world(step, lap, speed)  # [4, 3]
    rpos_list = []
    for i in range(FUTURE_STEPS):
        rpos_b = quat_apply(quat_inv(quat), waypoints_w[i] - pos)
        rpos_list.append(rpos_b)
    lin_vel_b = quat_apply(quat_inv(quat), vel_w)
    return torch.cat(rpos_list + [lin_vel_b, ang_vel_b, quat], dim=-1)  # [22]


# ── Model definition ───────────────────────────────────────────────────────────

class Policy(GaussianMixin, Model):
    """Must match the skrl_ppo_cfg.yaml network: [256, 128, 64] with ELU."""

    def __init__(self, observation_space, action_space, device,
                 clip_actions=False, clip_log_std=True,
                 min_log_std=-20.0, max_log_std=2.0, initial_log_std=0.0):
        Model.__init__(self, observation_space=observation_space, action_space=action_space, device=device)
        GaussianMixin.__init__(self, clip_actions=clip_actions, clip_log_std=clip_log_std,
                               min_log_std=min_log_std, max_log_std=max_log_std)
        self.net_container = nn.Sequential(
            nn.Linear(self.num_observations, 256), nn.ELU(),
            nn.Linear(256, 128), nn.ELU(),
            nn.Linear(128, 64), nn.ELU(),
        )
        self.policy_layer = nn.Linear(64, self.num_actions)
        self.value_layer  = nn.Linear(64, 1)
        self.log_std_parameter = nn.Parameter(torch.ones(self.num_actions) * initial_log_std)

    def compute(self, inputs, role):
        x = self.net_container(inputs["observations"])
        mean = self.policy_layer(x) if role == "policy" else self.value_layer(x)
        return mean, {"log_std": self.log_std_parameter}


# ── Crazyflie controller ───────────────────────────────────────────────────────

class CrazyflieController:
    """Runs a trained trajectory-tracking velocity-control RL agent on the Crazyflie."""

    def __init__(self, uri: str, agent: PPO, obs_input_hist: int = 1, action_input_hist: int = 0,
                 takeoff_height: Optional[float] = None, traj_type: str = TRAJ_TYPE,
                 traj_scale=TRAJ_SCALE, traj_speed: float = TRAJ_SPEED):
        error = trajectory_limit_checks(traj_type, traj_scale)
        if error:
            raise ValueError(error)
        self.uri   = uri
        self.traj_type = traj_type
        self.traj_scale = list(traj_scale)  # (x, y, z), m
        self.traj_speed = traj_speed        # m/s
        self.lap = tuple(t.to(device) for t in build_lap(traj_type, self.traj_scale, TRAJ_ORIGIN, c=TRAJ_C))
        self.cf    = Crazyflie()
        self.agent = agent
        self.k, self.m = obs_input_hist, action_input_hist  # frames K, past actions M (see resolve_obs_hist)
        # HLC takeoff height (m); the policy then flies to the trajectory at TRAJ_ORIGIN z
        self.takeoff_height = float(TRAJ_ORIGIN[2]) if takeoff_height is None else float(takeoff_height)

        self.current_pos     = torch.zeros(3, dtype=torch.float32, device=device)
        self.current_vel_w   = torch.zeros(3, dtype=torch.float32, device=device)
        self.current_quat    = torch.tensor([1, 0, 0, 0], dtype=torch.float32, device=device)
        self.current_ang_vel = torch.zeros(3, dtype=torch.float32, device=device)  # body frame, rad/s

        self.position_received = False
        self.running = True
        self.landing = False  # set by land_once: the flight lands once
        self._last_pos_time: float = 0.0
        self._pos_variance = torch.zeros(3, dtype=torch.float32, device=device)
        self.lock = threading.Lock()
        self._setup_callbacks()

    def _setup_callbacks(self):
        self.cf.connected.add_callback(self._connected)
        self.cf.disconnected.add_callback(self._disconnected)
        self.cf.connection_failed.add_callback(self._connection_failed)
        self.cf.connection_lost.add_callback(self._connection_lost)

    def _connected(self, uri: str):
        logger.info(f"Connected to {uri}")
        self._start_logging()
        threading.Thread(target=self.control_loop, daemon=True).start()

    def _disconnected(self, uri: str): pass
    def _connection_failed(self, uri: str, msg: str): pass

    def _connection_lost(self, uri: str, msg: str):
        logger.warning(f"Connection to {uri} lost: {msg} — triggering safe landing")
        self.running = False

    def _start_logging(self):
        # 50 Hz for all primary state logs — raise if CF firmware runs out of bandwidth
        LOG_FREQ_MS = 20

        log_pos = LogConfig(name="pos", period_in_ms=LOG_FREQ_MS)
        for v in ("stateEstimate.x", "stateEstimate.y", "stateEstimate.z"):
            log_pos.add_variable(v, "float")
        self.cf.log.add_config(log_pos)
        log_pos.data_received_cb.add_callback(self._log_pos_callback)
        log_pos.start()

        log_vel = LogConfig(name="vel", period_in_ms=LOG_FREQ_MS)
        for v in ("stateEstimate.vx", "stateEstimate.vy", "stateEstimate.vz"):
            log_vel.add_variable(v, "float")
        self.cf.log.add_config(log_vel)
        log_vel.data_received_cb.add_callback(self._log_vel_callback)
        log_vel.start()

        log_quat = LogConfig(name="quat", period_in_ms=LOG_FREQ_MS)
        for v in ("stateEstimate.qw", "stateEstimate.qx", "stateEstimate.qy", "stateEstimate.qz"):
            log_quat.add_variable(v, "float")
        self.cf.log.add_config(log_quat)
        log_quat.data_received_cb.add_callback(self._log_quat_callback)
        log_quat.start()

        log_gyro = LogConfig(name="gyro", period_in_ms=LOG_FREQ_MS)
        for v in ("gyro.x", "gyro.y", "gyro.z"):
            log_gyro.add_variable(v, "float")
        self.cf.log.add_config(log_gyro)
        log_gyro.data_received_cb.add_callback(self._log_gyro_callback)
        log_gyro.start()

        log_var = LogConfig(name="quality", period_in_ms=200)
        for v in ("kalman.varPX", "kalman.varPY", "kalman.varPZ"):
            log_var.add_variable(v, "float")
        self.cf.log.add_config(log_var)
        log_var.data_received_cb.add_callback(self._log_variance_callback)
        log_var.start()

    def _log_pos_callback(self, timestamp: float, data: Dict[str, Any], logconf: LogConfig):
        with self.lock:
            self.current_pos = torch.tensor([
                data["stateEstimate.x"],
                data["stateEstimate.y"],
                data["stateEstimate.z"],
            ], dtype=torch.float32, device=device)
            self._last_pos_time = time.time()
            self.position_received = True

    def _log_vel_callback(self, timestamp: float, data: Dict[str, Any], logconf: LogConfig):
        with self.lock:
            self.current_vel_w = torch.tensor([
                data["stateEstimate.vx"],
                data["stateEstimate.vy"],
                data["stateEstimate.vz"],
            ], dtype=torch.float32, device=device)

    def _log_quat_callback(self, timestamp: float, data: Dict[str, Any], logconf: LogConfig):
        with self.lock:
            self.current_quat = torch.tensor([
                data["stateEstimate.qw"],
                data["stateEstimate.qx"],
                data["stateEstimate.qy"],
                data["stateEstimate.qz"],
            ], dtype=torch.float32, device=device)

    def _log_gyro_callback(self, timestamp: float, data: Dict[str, Any], logconf: LogConfig):
        # Crazyflie gyro logs in deg/s; simulation uses rad/s
        DEG2RAD = math.pi / 180.0
        with self.lock:
            self.current_ang_vel = torch.tensor([
                data["gyro.x"] * DEG2RAD,
                data["gyro.y"] * DEG2RAD,
                data["gyro.z"] * DEG2RAD,
            ], dtype=torch.float32, device=device)

    def _log_variance_callback(self, timestamp: float, data: Dict[str, Any], logconf: LogConfig):
        with self.lock:
            self._pos_variance = torch.tensor([
                data["kalman.varPX"],
                data["kalman.varPY"],
                data["kalman.varPZ"],
            ], dtype=torch.float32, device=device)

    def _emergency_land(self):
        emergency_land(self)  # hands over from the low-level setpoints first, or land() is ignored

    def control_loop(self):
        """Phase 1: HLC takeoff, then go_to the trajectory start. Phase 2: NN velocity-control tracking."""
        TAKEOFF_HEIGHT_M   = self.takeoff_height
        TAKEOFF_DURATION_S = 3.0
        STABILIZE_PAUSE_S  = 1.0
        # Each phase below returns early once stop() runs: stop() lands, and a takeoff or go_to
        # sent after that land would override it and leave the drone hovering.

        logger.info("Waiting for position data...")
        while not self.position_received and self.running:
            time.sleep(0.1)
        if not self.running:
            return
        logger.info(f"Position received: {self.current_pos}")

        # Enable the high-level commander; the firmware ignores takeoff/land
        # setpoints unless commander.enHighLevel == 1 (default is 0).
        self.cf.param.set_value("commander.enHighLevel", "1")
        time.sleep(0.1)

        # Arm the drone; recent firmware (>=2022.12) keeps motors locked until
        # an explicit arming request is sent (cfclient does this automatically).
        self.cf.platform.send_arming_request(True)
        time.sleep(0.5)

        # ── Phase 1: position-controlled takeoff ─────────────────────────────
        logger.info(f"Takeoff to {TAKEOFF_HEIGHT_M} m ...")
        if not takeoff_unless_landing(self, TAKEOFF_HEIGHT_M, TAKEOFF_DURATION_S):
            return
        if not wait_while_flight_continues(self, TAKEOFF_DURATION_S + STABILIZE_PAUSE_S):
            return
        logger.info(f"Takeoff complete. Current pos: {self.current_pos}")

        # ── Phase 1b: HLC go_to the trajectory start ─────────────────────────
        # TrackingEnv spawns each episode within 0.3 m of the reference at t = 0 and ends it past
        # reset_thres (0.8 m): start the policy there, with the trajectory clock at step 0.
        trajectory_start_position = trajectory_start_world(self.traj_type, self.traj_scale)
        with self.lock:
            distance_to_start_m = (trajectory_start_position - self.current_pos).norm().item()
        goto_duration_s = max(GOTO_MIN_DURATION_S, distance_to_start_m / GOTO_SPEED)
        logger.info(f"Go to trajectory start {[round(v, 2) for v in trajectory_start_position.tolist()]} "
                    f"({distance_to_start_m:.2f} m, {goto_duration_s:.1f} s) ...")
        if not go_to_unless_landing(self, trajectory_start_position.tolist(), goto_duration_s):
            return
        if not wait_while_flight_continues(self, goto_duration_s + STABILIZE_PAUSE_S):
            return
        logger.info(f"At trajectory start. Current pos: {self.current_pos}")

        # ── Phase 2: NN velocity control ──────────────────────────────────────
        logger.info(f"NN velocity-control tracking active ({self.traj_type}, scale {self.traj_scale} m).")
        # As TrackingEnv: last K frames (primed with copies of the first), then last M clamped actions (zeros first)
        window = None
        act_hist = torch.zeros(self.m, ACT_DIM, device=device)
        step = 0
        while self.cf.is_connected() and self.running:
            start_time = time.time()

            # Safety watchdog
            if self._last_pos_time > 0 and time.time() - self._last_pos_time > POS_STALE_TIMEOUT_S:
                logger.error(
                    f"Position stale ({time.time() - self._last_pos_time:.2f} s) — emergency landing"
                )
                self._emergency_land()
                break
            with self.lock:
                var = self._pos_variance.clone()
            if var.max().item() > POS_VARIANCE_THRESHOLD:
                logger.error(f"Position variance too high {var.tolist()} — emergency landing")
                self._emergency_land()
                break

            with self.lock:
                pos  = self.current_pos.clone()
                vel  = self.current_vel_w.clone()
                quat = self.current_quat.clone()
                ang  = self.current_ang_vel.clone()

            breach = ARENA_FENCE.breach(pos, vel)
            if breach:
                fly_back_and_land(self, ARENA_FENCE, breach, pos, POS_STALE_TIMEOUT_S)
                break

            obs = build_observation(step, pos, vel, quat, ang, self.lap, self.traj_speed)
            window = obs.expand(self.k, -1) if window is None else torch.cat([window[1:], obs[None]])
            policy_input = torch.cat([window.flatten(), act_hist.flatten()])

            with torch.no_grad():
                _, outputs = self.agent.act(policy_input.unsqueeze(0), None, timestep=0, timesteps=1)
                action = outputs["mean_actions"].squeeze(0)
                action = action.clamp(-1.0, 1.0)
            if self.m:  # cat([act_hist[1:], a]) would grow an empty (M=0) history to one row
                act_hist = torch.cat([act_hist[1:], action[None]])

            vel_cmd = action * MAX_VELOCITY
            logger.info(f"Step={step} | vel_cmd={[f'{v:.2f}' for v in vel_cmd.tolist()]} | pos={[f'{v:.2f}' for v in pos.tolist()]}")

            self.cf.commander.send_velocity_world_setpoint(
                vel_cmd[0].item(), vel_cmd[1].item(), vel_cmd[2].item(), 0.0
            )

            step += 1
            elapsed = time.time() - start_time
            time.sleep(max(0, CONTROL_DT - elapsed))

        land_once(self)  # at once, never send_stop_setpoint: it cuts the motors mid-air
        logger.info("Control loop stopped")

    def start(self):
        cflib.crtp.init_drivers(enable_debug_driver=False)
        self.cf.open_link(self.uri)

    def stop(self):
        logger.info("Stopping controller...")
        self.running = False
        time.sleep(0.2)
        logger.info("Landing...")
        land_once(self)  # no-op once the control loop has landed
        time.sleep(2.5)
        self.cf.close_link()
        logger.info("Link closed")


# ── Agent loading / main ───────────────────────────────────────────────────────

def load_agent(checkpoint_path: Optional[str], device: torch.device, obs_space: int = OBS_STEP_DIM) -> PPO:
    act_space = ACT_DIM
    policy = Policy(observation_space=obs_space, action_space=act_space, device=device)
    models  = {"policy": policy}
    cfg     = PPO_CFG(
        observation_preprocessor=RunningStandardScaler,
        observation_preprocessor_kwargs={"size": obs_space, "device": device},
    )
    agent   = PPO(models=models, memory=None, cfg=cfg,
                  observation_space=obs_space, action_space=act_space, device=device)
    assert checkpoint_path and os.path.exists(checkpoint_path), \
        "No valid checkpoint provided."
    agent.load(checkpoint_path)
    agent.enable_training_mode(False)
    logger.info(f"Loaded checkpoint from {checkpoint_path}")
    return agent


def main():
    parser = argparse.ArgumentParser(
        description="Trajectory tracking — velocity control (VelTrackingEnvCfg)"
    )
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to the trained model checkpoint")
    parser.add_argument("--uri", type=str, default="radio://0/40/2M/E7E7E7E7E8",
                        help="Crazyflie radio URI")
    parser.add_argument("--obs-input-hist", type=positive_int, default=None,
                        help="Observation frames K the policy was trained with. Read from <name>_params/env.yaml "
                             "beside an exported <name>.pt, or the run's params/env.yaml; only needed "
                             "for a checkpoint without either.")
    parser.add_argument("--action-input-hist", type=nonnegative_int, default=None,
                        help="Past commanded actions M the policy was trained with. Same rule as K.")
    parser.add_argument("--takeoff-height", type=float, default=None,
                        help=f"High-level-commander takeoff height in m, within the arena fence "
                             f"{ARENA_MIN_HEIGHT_M}-{ARENA_MAX_HEIGHT_M} (default: the trajectory's z, "
                             f"{TRAJ_ORIGIN[2]}). The policy then climbs or descends to the trajectory.")
    parser.add_argument("--trajectory", choices=sorted(TRAJECTORIES), default=TRAJ_TYPE,
                        help=f"Reference shape to track (default: {TRAJ_TYPE}).")
    parser.add_argument("--traj-scale", type=float, default=TRAJ_SCALE[0], metavar="XY",
                        help=f"XY scale of the shape in m, the circle's radius (default: {TRAJ_SCALE[0]}; "
                             f"training sampled 1.5-3.0). The script refuses a reference that comes closer "
                             f"than {REF_FENCE_MARGIN} m to the arena fence: the circle needs 0.8.")
    parser.add_argument("--traj-speed", type=positive_float, default=TRAJ_SPEED, metavar="M_S",
                        help=f"Reference speed in m/s (default: {TRAJ_SPEED}).")
    args = parser.parse_args()
    if args.takeoff_height is not None and not ARENA_MIN_HEIGHT_M <= args.takeoff_height <= ARENA_MAX_HEIGHT_M:
        parser.error(f"--takeoff-height must be within the arena fence, between {ARENA_MIN_HEIGHT_M} m and "
                     f"{ARENA_MAX_HEIGHT_M} m, got {args.takeoff_height}")
    if args.traj_scale <= 0:
        parser.error(f"--traj-scale must be positive, got {args.traj_scale}")
    traj_scale = [args.traj_scale, args.traj_scale, TRAJ_SCALE[2]]
    error = trajectory_limit_checks(args.trajectory, traj_scale)
    if error:
        parser.error(error)

    try:
        k, m = resolve_obs_hist(args.checkpoint, args.obs_input_hist, args.action_input_hist)
    except ValueError as e:
        parser.error(str(e))
    agent = load_agent(args.checkpoint, device, OBS_STEP_DIM * k + ACT_DIM * m)
    controller = CrazyflieController(uri=args.uri, agent=agent, obs_input_hist=k, action_input_hist=m,
                                     takeoff_height=args.takeoff_height, traj_type=args.trajectory,
                                     traj_scale=traj_scale, traj_speed=args.traj_speed)

    try:
        controller.start()
        while not controller.cf.is_connected():
            time.sleep(1)
        logger.info("Crazyflie connected!")
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
    finally:
        controller.stop()
        logger.info("Shutting down")


if __name__ == "__main__":
    main()
