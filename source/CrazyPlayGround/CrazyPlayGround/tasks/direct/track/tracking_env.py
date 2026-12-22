# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Trajectory-tracking environments for the Crazyflie drone.

Four control modes are provided via sub-configs:
  - PosTrackingEnvCfg   action_space=3  (position delta)
  - VelTrackingEnvCfg   action_space=3  (velocity setpoint)
  - AttTrackingEnvCfg   action_space=4  (roll, pitch, yaw_rate, thrust)
  - RateTrackingEnvCfg  action_space=4  (roll, pitch, yaw body rates, thrust)

Observation, identical across all modes, with F = future_traj_steps and A = action_space:
  [obs_input_hist x (rpos_1..F, lin_vel_b, ang_vel_b, quat), action_input_hist x action(A)]
  rpos_1..F  (3 each)  — relative position to future waypoints in body frame
  lin_vel_b  (3)       — body-frame linear velocity
  ang_vel_b  (3)       — body-frame angular velocity
  quat       (4)       — orientation [w, x, y, z]
The defaults (F=4, obs_input_hist=1, action_input_hist=0) give 22-D. Observation steps and actions are
stacked oldest first; after a reset the observation window holds copies of the first step.

Commands: the policy output is clamped to [-1, 1] (the commanded action) and pushed into a
history buffer. The controller gets the command sent ``delay_steps`` policy steps ago, drawn per
episode in [action_latency_steps, max(action_latency_steps, action_latency_max_steps)]. The
action history in the observation and the action-rate penalty use the commanded actions. At reset
the history is filled with the hover command: zeros for Pos/Vel, for Att a thrust channel of
(hover - min) / (max - min) thrust, and for Rate zero rates and a thrust channel of
2 (hover - min) / (max - min) - 1 (Rate maps thrust from [-1, 1], as Rate-Hovering), so delayed
steps mean hover, not free fall.

Observation noise (``add_noise=True``): each observation step becomes
``true + noise_std * state + bias``, with ``state`` an AR(1) process of unit variance and
correlation ``noise_corr`` from one policy step to the next, and ``bias`` a constant offset of std
``noise_bias_std`` drawn per episode. The noise is added before the step enters the window; the
action history, the rewards and the terminations use the true values.

Wind: a constant world-frame force per episode, with random strength and 3-D direction, added on
top of the controller's thrust.

Actuation randomisation: per episode, the thrust and moment that reach the body are the
controller's output times random factors; the cascade PID still assumes nominal motors, so the
policy has to absorb the mismatch.

Motor lag: the spin-up and spin-down time constants of the firmware motor chain are drawn per
episode, independently, from ``motor_tau_range`` and ``motor_tau_down_range``, in every mode
(``motor_tau_down_range=None``: spin-down = spin-up, as Vel/Rate-Hovering).

Clock: the trajectory follows ``episode_step``, the policy steps since the env's last reset, not
``episode_length_buf``, which the first reset randomises to spread the time-outs. Every episode,
the first one included, starts on the trajectory at its phase ``_traj_t0``, and zeroing
``episode_length_buf`` (``play.py --eval_csv``) does not move the reference.

Speed: at each reset the lap starting at ``_traj_t0`` is resampled into ``TRAJ_NUM_WAYPOINTS``
segments of equal length, and the reference moves along it at a constant linear speed drawn from
``traj_speed_range`` (m/s), lap after lap.

Metrics: per episode, from the distance e between the drone and the reference used by the reward
and the termination (``_current_ref_w``): ``tracking_rmse``, ``tracking_mean_error``,
``tracking_max_error`` (m), ``effort`` (mean ||commanded action||^2), ``length`` (policy steps)
and ``died``. See ``TrackingEnv._log_tracking_metrics``.

Recording (``record_states``, off in training, on with ``play.py --eval_csv``): each step before the
auto-reset, ``extras["data_record"]`` holds the drone state, the scored reference, the actions and
the episode's DR draws.
"""

from __future__ import annotations

import logging
import math
import pathlib as _pathlib

import gymnasium as gym
import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.envs.ui import BaseEnvWindow
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import subtract_frame_transforms, quat_from_euler_xyz
from isaaclab_assets import CRAZYFLIE_CFG  # isort: skip
from CrazyPlayGround.controllers import CascadePIDController, load_config, resolve_max_thrust_scale

from ..crazyflie_events import CrazyflieEventCfg
from .trajectories import TRAJECTORIES, apply_traj_transform, interp_waypoints, resample_by_arc_length

_DEFAULT_DRONE_CONFIG = str(
    _pathlib.Path(__file__).resolve().parents[3] / "controllers" / "crazyflie.yaml"
)

logger = logging.getLogger(__name__)

TRAJ_NUM_WAYPOINTS = 256  # equal-length segments per lap of the reference (see the module docstring)

class TrackingEnvWindow(BaseEnvWindow):
    def __init__(self, env: TrackingEnv, window_name: str = "IsaacLab"):
        super().__init__(env, window_name)
        with self.ui_window_elements["main_vstack"]:
            with self.ui_window_elements["debug_frame"]:
                with self.ui_window_elements["debug_vstack"]:
                    self._create_debug_vis_ui_element("targets", self.env)

@configclass
class TrackingEnvCfg(DirectRLEnvCfg):
    """Shared base config for all trajectory-tracking control modes."""

    episode_length_s: float = 10.0
    decimation: int = 5

    observation_space: int = 22  # recomputed in TrackingEnv.__init__
    state_space: int = 0
    debug_vis: bool = True

    ui_window_class_type = TrackingEnvWindow

    sim: SimulationCfg = SimulationCfg(
        dt=1 / 500,
        render_interval=decimation,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
    )
    terrain: TerrainImporterCfg = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
        debug_vis=False,
    )

    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=4096, env_spacing=10.0, replicate_physics=True, clone_in_fabric=True
    )

    robot: ArticulationCfg = CRAZYFLIE_CFG.replace(prim_path="/World/envs/env_.*/Robot")

    trajectory_type: str = "lemniscate"
    future_traj_steps: int = 4          # lookahead waypoints in observation
    obs_input_hist: int = 1             # K observation steps in the policy input, oldest first; 1 = no stacking
    action_input_hist: int = 0          # last M commanded actions after the observation steps; 0 = none
    action_latency_steps: int = 0       # policy steps between command and controller; min of the per-episode draw
    action_latency_max_steps: int = 0   # 0 = fixed latency; otherwise max of the uniform per-episode draw
    traj_step_size: float = 5.0         # sim steps between consecutive waypoints
    traj_origin: list = [0.0, 0.0, 1.5]

    randomize_trajectory: bool = True

    traj_speed_range: tuple = (1.0, 2.0)    # constant linear speed along the curve [m/s]; midpoint without randomize_trajectory
    traj_scale_range: tuple = (1.5, 3.0)    # x/y scale [m]
    traj_z_scale_range: tuple = (0.8, 1.5)  # z scale [m]
    traj_c_range: tuple = (-0.6, 0.6)       # lemniscate c param
    traj_yaw_range: tuple = (-math.pi, math.pi)     # rotation of the trajectory about z [rad]
    traj_phase_range: tuple = (0.0, 2.0 * math.pi)  # start phase _traj_t0 [rad]
    # spawn offset from the reference's start point, drawn uniformly per episode in [-v, v] [m];
    # 0.0 for both = every episode starts on the reference (evaluation)
    spawn_xy_offset: float = 0.3    # on x and on y
    spawn_z_offset: float = 0.2     # on z (the spawn height is then clamped to >= 0.2 m)

    record_states: bool = False  # extras["data_record"] every step (play.py --eval_csv records it)

    reset_thres: float = 0.8    # tracking error [m] that kills episode

    pos_reward_scale: float = 20.0
    # position reward r(d) in [0, 1], 1 on the reference; same knobs as Vel-Hovering (#69)
    distance_reward_shape: str = "tanh"  # "tanh": 1 - tanh(d/L), "exp": exp(-d/L), "multiexp": mean_k exp(-d/(L*s_k))
    distance_reward_length: float = 0.8  # L in metres, shared by all shapes
    distance_reward_scales: tuple[float, ...] = (1.0, 0.25, 0.0625)  # "multiexp" only: sigma = L*s = 0.8, 0.2, 0.05 m
    lin_vel_reward_scale: float = -0.1
    ang_vel_reward_scale: float = -0.05
    effort_reward_scale: float = 0.0
    action_rate_reward_scale: float = 0.0  # weight on ||a_t - a_{t-1}||^2 (commanded, before latency); negative = penalty

    # ── sim-to-real randomisation; every default reproduces the plain task ──
    add_noise: bool = False
    noise_std: float = 0.01       # std of the observation noise, one value for all channels
    noise_corr: float = 0.0       # AR(1) correlation from one policy step to the next, in [0, 1); 0 = white
    noise_bias_std: float = 0.0   # std of a constant offset per channel, drawn per episode
    # wind: strength [N] drawn uniformly from this range at each reset, direction uniform in 3-D,
    # constant in the world frame for the whole episode. (0, 0) = no wind; weight is ~0.312 N.
    wind_force_range: tuple[float, float] = (0.0, 0.0)
    # actuation effectiveness, drawn uniformly per episode; (1, 1) = off. The body gets
    # scale x the controller output (battery sag, worn props, build differences).
    thrust_scale_range: tuple[float, float] = (1.0, 1.0)
    torque_scale_range: tuple[float, float] = (1.0, 1.0)
    # motor time constants [s], drawn uniformly per episode: spin-up, spin-down (None: = spin-up),
    # fitted on real flights; old default (0.090, 0.134), None
    motor_tau_range: tuple[float, float] = (0.025, 0.05)
    motor_tau_down_range: tuple[float, float] | None = (0.08, 0.12)

    drone_config_path: str = _DEFAULT_DRONE_CONFIG
    # startup event: PhysX body mass = drone.mass of this yaml (see crazyflie_events.py)
    events: CrazyflieEventCfg = CrazyflieEventCfg()

@configclass
class PosTrackingEnvCfg(TrackingEnvCfg):
    action_space: int = 3
    control_mode: str = "position"
    max_position_delta: float = 0.5     # m

@configclass
class VelTrackingEnvCfg(TrackingEnvCfg):
    action_space: int = 3
    control_mode: str = "velocity"
    max_velocity: float = 3.0           # m/s

@configclass
class AttTrackingEnvCfg(TrackingEnvCfg):
    action_space: int = 4
    control_mode: str = "attitude"
    max_roll_pitch: float = 30.0 * math.pi / 180.0   # rad
    max_yaw_rate: float = 90.0 * math.pi / 180.0     # rad/s
    min_thrust_scale: float = 0.5
    max_thrust_scale: float | None = None  # fraction of hover thrust; None = drone.max_thrust / (m·g), the firmware cap (1.5387)

@configclass
class RateTrackingEnvCfg(TrackingEnvCfg):
    action_space: int = 4
    control_mode: str = "body_rate"
    max_body_rate: float = math.pi   # rad/s (~180 deg/s) per axis
    min_thrust_scale: float = 0.5    # fraction of hover thrust
    max_thrust_scale: float | None = None  # fraction of hover thrust; None = drone.max_thrust / (m·g), the firmware cap (1.5387)

def check_cfg(cfg: TrackingEnvCfg):
    """Reject knob values that can't work. Called by the env constructor, after Hydra overrides.
    """
    tau_lo, tau_hi = cfg.motor_tau_range
    tau_down_lo, tau_down_hi = cfg.motor_tau_down_range or (0.0, 0.0)
    wind_lo, wind_hi = cfg.wind_force_range
    thrust_lo, thrust_hi = cfg.thrust_scale_range
    torque_lo, torque_hi = cfg.torque_scale_range
    speed_lo, speed_hi = cfg.traj_speed_range
    checks = [
        (0.0 < speed_lo <= speed_hi, f"traj_speed_range must satisfy 0 < min <= max, got {cfg.traj_speed_range}"),
        (cfg.future_traj_steps >= 1, f"future_traj_steps must be >= 1, got {cfg.future_traj_steps}"),
        (cfg.obs_input_hist >= 1, f"obs_input_hist must be >= 1, got {cfg.obs_input_hist}"),
        (cfg.action_input_hist >= 0, f"action_input_hist must be >= 0, got {cfg.action_input_hist}"),
        (cfg.action_latency_steps >= 0, f"action_latency_steps must be >= 0, got {cfg.action_latency_steps}"),
        (
            not cfg.action_latency_max_steps or cfg.action_latency_max_steps >= cfg.action_latency_steps,
            f"action_latency_max_steps must be 0 or >= action_latency_steps ({cfg.action_latency_steps}), "
            f"got {cfg.action_latency_max_steps}",
        ),
        (cfg.noise_std >= 0.0, f"noise_std must be >= 0, got {cfg.noise_std}"),
        (0.0 <= cfg.noise_corr < 1.0, f"noise_corr must be in [0, 1), got {cfg.noise_corr}"),
        (cfg.noise_bias_std >= 0.0, f"noise_bias_std must be >= 0, got {cfg.noise_bias_std}"),
        (0.0 <= wind_lo <= wind_hi, f"wind_force_range must satisfy 0 <= min <= max, got {cfg.wind_force_range}"),
        (0.0 < thrust_lo <= thrust_hi, f"thrust_scale_range must satisfy 0 < min <= max, got {cfg.thrust_scale_range}"),
        (0.0 < torque_lo <= torque_hi, f"torque_scale_range must satisfy 0 < min <= max, got {cfg.torque_scale_range}"),
        (0.0 <= tau_lo <= tau_hi, f"motor_tau_range must satisfy 0 <= min <= max, got {cfg.motor_tau_range}"),
        (
            0.0 <= tau_down_lo <= tau_down_hi,
            f"motor_tau_down_range must be None or satisfy 0 <= min <= max, got {cfg.motor_tau_down_range}",
        ),
        (
            cfg.distance_reward_shape in ("tanh", "exp", "multiexp"),
            f"distance_reward_shape must be 'tanh', 'exp' or 'multiexp', got {cfg.distance_reward_shape!r}",
        ),
        (cfg.distance_reward_length > 0.0, f"distance_reward_length must be > 0, got {cfg.distance_reward_length}"),
        (
            len(cfg.distance_reward_scales) > 0 and all(s > 0.0 for s in cfg.distance_reward_scales),
            f"distance_reward_scales must be non-empty and all > 0, got {cfg.distance_reward_scales}",
        ),
        (cfg.traj_yaw_range[0] <= cfg.traj_yaw_range[1], f"traj_yaw_range must satisfy min <= max, got {cfg.traj_yaw_range}"),
        (cfg.spawn_xy_offset >= 0.0, f"spawn_xy_offset must be >= 0, got {cfg.spawn_xy_offset}"),
        (cfg.spawn_z_offset >= 0.0, f"spawn_z_offset must be >= 0, got {cfg.spawn_z_offset}"),
        (
            cfg.traj_phase_range[0] <= cfg.traj_phase_range[1],
            f"traj_phase_range must satisfy min <= max, got {cfg.traj_phase_range}",
        ),
    ]
    mode = getattr(cfg, "control_mode", None)
    if mode in ("attitude", "body_rate"):
        # the hover command (history reset value) must be a reachable thrust;
        # max None is derived from the yaml cap (> 1) and checked against it in __init__
        lo, hi = cfg.min_thrust_scale, cfg.max_thrust_scale
        checks.append(
            (0.0 < lo <= 1.0 and (hi is None or (1.0 <= hi and lo < hi)),
             f"min/max_thrust_scale must satisfy 0 < min <= 1 <= max and min < max, got {lo} / {hi}")
        )
    if mode == "body_rate":
        checks.append((cfg.max_body_rate > 0.0, f"max_body_rate must be > 0, got {cfg.max_body_rate}"))
    for ok, msg in checks:
        if not ok:
            raise ValueError(msg)
    if not cfg.add_noise and (cfg.noise_corr or cfg.noise_bias_std):
        logger.warning("noise_corr and noise_bias_std have no effect without add_noise=True")


class TrackingEnv(DirectRLEnv):
    cfg: TrackingEnvCfg

    def __init__(self, cfg: TrackingEnvCfg, render_mode: str | None = None, **kwargs):
        # Hydra applies CLI overrides after the cfg is built, so validate and size the
        # spaces here; a wrong size makes skrl silently reshape [N, D] into [N*x, D/x].
        check_cfg(cfg)
        obs_step_dim = 3 * cfg.future_traj_steps + 10  # one observation step (22-D with F=4)
        cfg.observation_space = obs_step_dim * cfg.obs_input_hist + cfg.action_space * cfg.action_input_hist
        super().__init__(cfg, render_mode, **kwargs)
        n, dev = self.num_envs, self.device
        self._obs_step_dim = obs_step_dim

        action_dim = gym.spaces.flatdim(self.single_action_space)
        self._actions     = torch.zeros(self.num_envs, action_dim, device=self.device)  # delayed, sent to the controller
        self._thrust      = torch.zeros(self.num_envs, 1, 3, device=self.device)
        self._moment      = torch.zeros(self.num_envs, 1, 3, device=self.device)

        drone_cfg = load_config(self.cfg.drone_config_path)
        self._ctrl = CascadePIDController.from_drone_config(
            drone_cfg,
            num_envs=self.num_envs,
            dt=self.cfg.sim.dt,
            device=self.device,
        )

        self._hover_thrust = drone_cfg.physics.mass * 9.81

        if self.cfg.control_mode in ("attitude", "body_rate"):
            self._thrust_pwm   = torch.zeros(self.num_envs, 1, device=self.device)
            self._max_thrust_scale = resolve_max_thrust_scale(
                self.cfg.max_thrust_scale, drone_cfg.physics.mass, drone_cfg.physics.max_thrust
            )
            self._min_thrust = self.cfg.min_thrust_scale * self._hover_thrust
            self._max_thrust = self._max_thrust_scale * self._hover_thrust

        if self.cfg.control_mode == "attitude":
            self._att_ref      = torch.zeros(self.num_envs, 3, device=self.device)
            self._yaw_rate_ref = torch.zeros(self.num_envs, 1, device=self.device)

        if self.cfg.control_mode == "body_rate":
            self._rate_ref = torch.zeros(self.num_envs, 3, device=self.device)  # body frame, rad/s

        # hover command, filling the command history at reset: all zeros, except the thrust channel
        # of Att/Rate, set to hover thrust
        self._hover_cmd = torch.zeros(action_dim, device=dev)
        if self.cfg.control_mode == "attitude":
            self._hover_cmd[3] = (self._hover_thrust - self._min_thrust) / (self._max_thrust - self._min_thrust)
        elif self.cfg.control_mode == "body_rate":  # inverse of T = T_min + (a + 1) / 2 * (T_max - T_min)
            self._hover_cmd[3] = 2.0 * (self._hover_thrust - self._min_thrust) / (self._max_thrust - self._min_thrust) - 1.0

        if self.cfg.control_mode == "position":
            self._target_pos = torch.zeros(self.num_envs, 3, device=self.device)

        if self.cfg.control_mode == "velocity":
            self._ref_vel = torch.zeros(self.num_envs, 3, device=self.device)

        self._traj_speed = torch.ones(self.num_envs, device=self.device)     # linear speed, m/s
        self._traj_scale = torch.ones(self.num_envs, 3, device=self.device)  # [N, 3]
        self._traj_rot   = torch.zeros(self.num_envs, 4, device=self.device) # quaternion wxyz
        self._traj_rot[:, 0] = 1.0  # identity
        self._traj_c     = torch.zeros(self.num_envs, device=self.device)    # lemniscate c
        self._traj_t0    = torch.zeros(self.num_envs, device=self.device)    # phase offset
        # one lap per env, resampled into equal segments at each reset (_build_traj_waypoints)
        self._traj_waypoints_w  = torch.zeros(n, TRAJ_NUM_WAYPOINTS + 1, 3, device=dev)  # world frame, m
        self._traj_length       = torch.ones(n, device=dev)       # lap length, m

        origin = self.cfg.traj_origin
        self._traj_origin = torch.tensor(origin, dtype=torch.float, device=self.device)

        self._episode_sums = {
            key: torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
            for key in ["lin_vel", "ang_vel", "distance_to_goal", "action_rate"]
        }
        # trajectory clock (see the module docstring) and per-episode metric data
        self.episode_step = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        # tracking error e of each step, m; slot t - 1 holds step t. Slots past the episode's length
        # keep values from the previous episode and are masked out in _log_tracking_metrics
        self._error = torch.zeros(self.num_envs, int(self.max_episode_length), device=self.device)
        self._effort_sum = torch.zeros(self.num_envs, device=self.device)  # sum of ||cmd||^2, cleared at reset

        self.delay_min_steps = cfg.action_latency_steps
        self.delay_max_steps = max(cfg.action_latency_steps, cfg.action_latency_max_steps)
        self.obs_window = torch.zeros(n, cfg.obs_input_hist, obs_step_dim, device=dev)
        # True for envs just reset: _get_observations refills their window (see its docstring)
        self.obs_window_fresh = torch.ones(n, dtype=torch.bool, device=dev)
        # last commanded actions, newest last; feeds the action history, the latency and the
        # action-rate penalty. Length >= 2 so the penalty always has a previous command.
        buf_len = max(cfg.action_input_hist, self.delay_max_steps + 1, 2)
        self.cmd_history = self._hover_cmd.expand(n, buf_len, action_dim).clone()
        self.delay_steps = torch.full((n,), self.delay_min_steps, dtype=torch.long, device=dev)
        self.env_idx = torch.arange(n, device=dev)
        # AR(1) noise state with unit variance, carried between steps; redrawn at every reset
        self.obs_noise_state = torch.randn(n, obs_step_dim, device=dev)
        self.obs_noise_bias = torch.zeros(n, obs_step_dim, device=dev)
        self.wind_force_world = torch.zeros(n, 3, device=dev)
        self.thrust_scale = torch.ones(n, device=dev)
        self.torque_scale = torch.ones(n, device=dev)
        # skip the extra composer call entirely when nothing is randomised (tuple: Hydra may give a list)
        self.randomize_actuation = (tuple(cfg.thrust_scale_range), tuple(cfg.torque_scale_range)) != ((1.0, 1.0),) * 2

        self._body_id = self._robot.find_bodies("body")[0]

        import omni.kit.app
        _ext_mgr = omni.kit.app.get_app().get_extension_manager()
        if not _ext_mgr.is_extension_enabled("isaacsim.util.debug_draw"):
            _ext_mgr.set_extension_enabled_immediate("isaacsim.util.debug_draw", True)
        from isaacsim.util.debug_draw import _debug_draw
        self._draw = _debug_draw.acquire_debug_draw_interface()

        self._camera_initialised = False

        self.set_debug_vis(self.cfg.debug_vis)

    def _setup_scene(self):
        self._robot = Articulation(self.cfg.robot)
        self.scene.articulations["robot"] = self._robot

        self.cfg.terrain.num_envs = self.scene.cfg.num_envs
        self.cfg.terrain.env_spacing = self.scene.cfg.env_spacing
        self._terrain = self.cfg.terrain.class_type(self.cfg.terrain)
        self.scene.clone_environments(copy_from_source=False)
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[self.cfg.terrain.prim_path])

        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

    def _compute_traj(self, steps: int, env_ids: torch.Tensor, step_size: float) -> torch.Tensor:
        """Compute `steps` consecutive waypoints for the given environments.

        Time is ``episode_step`` (policy steps since reset) plus ``step_size`` sim steps per waypoint.
        The reference has covered ``_traj_speed * time`` metres along the resampled lap.

        Returns:
            [len(env_ids), steps, 3] world-frame positions.
        """
        dt = self.cfg.sim.dt * self.cfg.decimation  # policy dt

        offsets = step_size * torch.arange(1, steps + 1, device=self.device).float()  # [steps]
        t_base = self.episode_step[env_ids].float().unsqueeze(1)                       # [N, 1] steps since reset
        time = (t_base + offsets.unsqueeze(0)) * dt                                     # [N, steps] s
        distance = self._traj_speed[env_ids].unsqueeze(1) * time                        # [N, steps] m
        return interp_waypoints(self._traj_waypoints_w[env_ids], self._traj_length[env_ids], distance)

    def _build_traj_waypoints(self, env_ids: torch.Tensor):
        """Resample the world-frame lap from ``_traj_t0`` into ``TRAJ_NUM_WAYPOINTS`` equal-length segments."""
        k = TRAJ_NUM_WAYPOINTS
        u = torch.linspace(0.0, 2.0 * math.pi, 4 * k + 1, device=self.device)  # one lap
        t = self._traj_t0[env_ids].unsqueeze(1) + u.unsqueeze(0)               # [N, 4k+1] rad

        traj_fn = TRAJECTORIES[self.cfg.trajectory_type]
        if self.cfg.trajectory_type == "lemniscate":
            raw = traj_fn(t, c=self._traj_c[env_ids].unsqueeze(1))  # [N, 4k+1, 3]
        else:
            raw = traj_fn(t)  # [N, 4k+1, 3]
        origin = self._traj_origin.unsqueeze(0) + self._terrain.env_origins[env_ids]  # [N, 3]
        dense_w = apply_traj_transform(raw, self._traj_scale[env_ids], self._traj_rot[env_ids], origin)

        waypoints_w, length = resample_by_arc_length(dense_w, k)
        self._traj_waypoints_w[env_ids] = waypoints_w
        self._traj_length[env_ids] = length

    def _current_ref_w(self, env_ids: torch.Tensor) -> torch.Tensor:
        """Reference the drone is scored against (reward, termination, metrics).

        Args:
            env_ids: environments to evaluate.

        Returns:
            (len(env_ids), 3) world-frame position of the first look-ahead waypoint, m.
        """
        return self._compute_traj(steps=1, env_ids=env_ids, step_size=self.cfg.traj_step_size)[:, 0, :]

    def _sample_traj_params(self, env_ids: torch.Tensor):
        """Sample per-episode trajectory parameters for the given envs."""
        N = len(env_ids)
        dev = self.device

        if self.cfg.randomize_trajectory:
            lo, hi = self.cfg.traj_speed_range
            self._traj_speed[env_ids] = torch.empty(N, device=dev).uniform_(lo, hi)

            lo, hi = self.cfg.traj_scale_range
            xy_scale = torch.empty(N, device=dev).uniform_(lo, hi)
            lo_z, hi_z = self.cfg.traj_z_scale_range
            z_scale = torch.empty(N, device=dev).uniform_(lo_z, hi_z)
            self._traj_scale[env_ids] = torch.stack([xy_scale, xy_scale, z_scale], dim=-1)

            yaw = torch.empty(N, device=dev).uniform_(*self.cfg.traj_yaw_range)
            zeros = torch.zeros(N, device=dev)
            self._traj_rot[env_ids] = quat_from_euler_xyz(zeros, zeros, yaw)

            lo, hi = self.cfg.traj_c_range
            self._traj_c[env_ids] = torch.empty(N, device=dev).uniform_(lo, hi)

            self._traj_t0[env_ids] = torch.empty(N, device=dev).uniform_(*self.cfg.traj_phase_range)
        else:
            self._traj_speed[env_ids] = 0.5 * sum(self.cfg.traj_speed_range)
            self._traj_scale[env_ids, :] = torch.tensor([2.0, 2.0, 1.0], device=dev)
            self._traj_rot[env_ids] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=dev)
            self._traj_c[env_ids] = 0.0
            self._traj_t0[env_ids] = 0.0

        self._build_traj_waypoints(env_ids)

    def _pre_physics_step(self, actions: torch.Tensor):
        """Record the commanded (clamped) action, then hand the controller the one sent
        ``delay_steps`` steps ago (the hover command until the episode is that old), and advance
        the trajectory clock."""
        commanded = actions.clamp(-1.0, 1.0)
        self.cmd_history = torch.cat([self.cmd_history[:, 1:], commanded.unsqueeze(1)], dim=1)
        slot = self.cmd_history.shape[1] - 1 - self.delay_steps  # [N]
        self._actions = self.cmd_history[self.env_idx, slot]     # [N, A]: env i, slot[i]
        # tick before step() runs _get_dones / _get_rewards, so episode_step == episode_length_buf there
        self.episode_step += 1

        mode = self.cfg.control_mode

        if mode == "position":
            self._target_pos = (
                self._robot.data.root_pos_w
                + self._actions[:, :3] * self.cfg.max_position_delta
            )

        elif mode == "velocity":
            self._ref_vel = self._actions[:, :3] * self.cfg.max_velocity

        elif mode == "attitude":
            roll_ref  = self._actions[:, 0] * self.cfg.max_roll_pitch
            pitch_ref = self._actions[:, 1] * self.cfg.max_roll_pitch
            self._att_ref = torch.stack(
                [roll_ref, pitch_ref, torch.zeros_like(roll_ref)], dim=-1
            )
            self._yaw_rate_ref = (self._actions[:, 2] * self.cfg.max_yaw_rate).unsqueeze(-1)
            thrust_normalized  = self._actions[:, 3].clamp(0.0, 1.0)
            thrust_ref_n = self._min_thrust + thrust_normalized * (self._max_thrust - self._min_thrust)
            self._thrust_pwm = (thrust_ref_n / self._ctrl.thrust_cmd_scale).unsqueeze(-1)

        elif mode == "body_rate":
            self._rate_ref = self._actions[:, :3] * self.cfg.max_body_rate
            thrust_normalized = (self._actions[:, 3] + 1.0) * 0.5  # [-1, 1] -> [0, 1], as Rate-Hovering
            thrust_ref_n = self._min_thrust + thrust_normalized * (self._max_thrust - self._min_thrust)
            self._thrust_pwm = (thrust_ref_n / self._ctrl.thrust_cmd_scale).unsqueeze(-1)

    def _apply_action(self):
        """The controller's thrust and moment, scaled by the episode's actuation effectiveness,
        plus the wind, for this physics step.

        The controller output goes into Isaac Lab's permanent wrench composer
        (set_external_force_and_torque); the extras go into the instantaneous composer, which
        Isaac Lab adds to it and clears after each physics step.
        """
        root_state = torch.cat(
            [
                self._robot.data.root_pos_w,
                self._robot.data.root_quat_w,
                self._robot.data.root_lin_vel_w,
                self._robot.data.root_ang_vel_b,
            ],
            dim=-1,
        )

        mode = self.cfg.control_mode

        if mode == "position":
            thrust, moment = self._ctrl(
                root_state,
                target_pos=self._target_pos,
                command_level="position",
                body_rates_in_body_frame=True,
            )
        elif mode == "velocity":
            thrust, moment = self._ctrl(
                root_state,
                target_vel=self._ref_vel,
                command_level="velocity",
                body_rates_in_body_frame=True,
            )
        elif mode == "attitude":
            thrust, moment = self._ctrl(
                root_state,
                target_attitude=self._att_ref,
                target_yaw_rate=self._yaw_rate_ref,
                thrust_cmd=self._thrust_pwm,
                command_level="attitude",
                body_rates_in_body_frame=True,
            )
        elif mode == "body_rate":
            thrust, moment = self._ctrl(
                root_state,
                target_body_rates=self._rate_ref,
                thrust_cmd=self._thrust_pwm,
                command_level="body_rate",
                body_rates_in_body_frame=True,
            )

        self._thrust[:, 0, 2] = thrust.squeeze(-1)
        self._moment[:, 0, :] = moment
        self._robot.set_external_force_and_torque(self._thrust, self._moment, body_ids=self._body_id)

        composer = self._robot.instantaneous_wrench_composer
        if self.randomize_actuation:
            # the thrust T is already applied and the composers add up, so adding
            # (scale - 1) x T makes the body feel scale x T in total (body frame, like T)
            composer.add_forces_and_torques(
                forces=(self.thrust_scale - 1.0).view(-1, 1, 1) * self._thrust,
                torques=(self.torque_scale - 1.0).view(-1, 1, 1) * self._moment,
                body_ids=self._body_id,
            )
        if self.cfg.wind_force_range[1] > 0.0:
            # with is_global=True, Isaac Lab rotates the world-frame force into the body frame
            composer.add_forces_and_torques(
                forces=self.wind_force_world.unsqueeze(1), body_ids=self._body_id, is_global=True
            )

    def _get_observations(self) -> dict:
        """Add the noise to the current observation step, push it into the window and append
        the action history.

        Envs just reset (``obs_window_fresh``) get K copies of their first step, so the window
        never mixes two episodes. This happens here, not in ``_reset_idx``, because ``step()``
        resets before it observes. The copies carry the first step's noise; the action history
        is never noised.

        Returns:
            {"policy": (num_envs, K * obs_step_dim + M * A)}: observation steps then commanded actions, oldest first.
        """
        all_env_ids = torch.arange(self.num_envs, device=self.device)

        waypoints_w = self._compute_traj(
            steps=self.cfg.future_traj_steps,
            env_ids=all_env_ids,
            step_size=self.cfg.traj_step_size,
        )

        rpos_list = []
        for i in range(self.cfg.future_traj_steps):
            rpos_b, _ = subtract_frame_transforms(
                self._robot.data.root_pos_w,
                self._robot.data.root_quat_w,
                waypoints_w[:, i, :],
            )
            rpos_list.append(rpos_b)

        true_step = torch.cat(
            rpos_list
            + [
                self._robot.data.root_lin_vel_b,  # (3)
                self._robot.data.root_ang_vel_b,  # (3)
                self._robot.data.root_quat_w,     # (4)
            ],
            dim=-1,
        )
        obs_step = true_step
        if self.cfg.add_noise:
            rho = self.cfg.noise_corr  # AR(1) with unit stationary variance; 0 = plain white noise
            self.obs_noise_state = rho * self.obs_noise_state + (1.0 - rho * rho) ** 0.5 * torch.randn_like(true_step)
            obs_step = true_step + self.cfg.noise_std * self.obs_noise_state + self.obs_noise_bias
        new_obs = obs_step.unsqueeze(1)
        window = torch.cat([self.obs_window[:, 1:], new_obs], dim=1)
        self.obs_window = torch.where(self.obs_window_fresh[:, None, None], new_obs.expand_as(window), window)
        self.obs_window_fresh[:] = False
        # the M newest commands: M slots starting at slot L - M (M = 0 -> empty, adds nothing)
        m = self.cfg.action_input_hist
        act_hist = self.cmd_history.narrow(1, self.cmd_history.shape[1] - m, m)
        return {"policy": torch.cat([self.obs_window.flatten(1), act_hist.flatten(1)], dim=-1)}

    def _get_rewards(self) -> torch.Tensor:
        current_wp = self._current_ref_w(self._robot._ALL_INDICES)  # [N, 3]

        distance = torch.linalg.norm(current_wp - self._robot.data.root_pos_w, dim=1)
        r_pos = self._distance_reward(distance)

        # tracking metrics (#56): same reference as reward and termination; logged in _reset_idx
        # episode_step is already ticked: step t goes to slot t - 1. The clamp only matters if
        # episode_length_buf is zeroed mid-episode, which lets an episode outlast the buffer
        slot = (self.episode_step - 1).clamp(0, self._error.shape[1] - 1)
        self._error[self.env_idx, slot] = distance
        self._effort_sum += torch.sum(torch.square(self.cmd_history[:, -1]), dim=1)  # commanded, before latency
        if self.cfg.record_states:  # copies: the reset that follows moves the drones and their buffers
            origin = self._terrain.env_origins
            self.extras["data_record"] = {
                "step": self.episode_step.clone(),                     # (N,) step t, slot t - 1
                "pos": self._robot.data.root_pos_w - origin,           # (N, 3) relative to the env origin, m
                "ref": current_wp - origin,                            # (N, 3) the scored reference, m
                "vel_w": self._robot.data.root_lin_vel_w.clone(),      # (N, 3) m/s
                "action_cmd": self.cmd_history[:, -1].clone(),         # (N, A) commanded, in [-1, 1]
                "action_sent": self._actions.clone(),                  # (N, A) what the controller got
                # this episode's DR draws, constant until the env's next reset
                "delay_steps": self.delay_steps.clone(),               # (N,) policy steps
                "wind_force_w": self.wind_force_world.clone(),         # (N, 3) N
                "thrust_scale": self.thrust_scale.clone(),             # (N,)
                "torque_scale": self.torque_scale.clone(),             # (N,)
            }

        lin_vel_sq = torch.sum(torch.square(self._robot.data.root_lin_vel_b), dim=1)
        ang_vel_sq = torch.sum(torch.square(self._robot.data.root_ang_vel_b), dim=1)
        # on the *commanded* actions: the delayed ones the controller gets would credit each change d steps late
        action_rate_sq = torch.sum(torch.square(self.cmd_history[:, -1] - self.cmd_history[:, -2]), dim=1)

        rewards = {
            "distance_to_goal": r_pos * self.cfg.pos_reward_scale * self.step_dt,
            "lin_vel": lin_vel_sq * self.cfg.lin_vel_reward_scale * self.step_dt,
            "ang_vel": ang_vel_sq * self.cfg.ang_vel_reward_scale * self.step_dt,
            "action_rate": action_rate_sq * self.cfg.action_rate_reward_scale * self.step_dt,
        }

        reward = torch.sum(torch.stack(list(rewards.values())), dim=0)
        for key, value in rewards.items():
            self._episode_sums[key] += value
        return reward

    def _distance_reward(self, distance: torch.Tensor) -> torch.Tensor:
        """(num_envs,) distance to the reference [m] -> (num_envs,) reward in [0, 1], 1 on the reference.

        "multiexp" averages exp(-d / (L * s)) over ``distance_reward_scales``: wide kernels keep a gradient
        far away, narrow ones reward precision near the reference.
        """
        length = self.cfg.distance_reward_length
        if self.cfg.distance_reward_shape == "exp":
            return torch.exp(-distance / length)
        if self.cfg.distance_reward_shape == "multiexp":
            scales = torch.tensor(self.cfg.distance_reward_scales, device=distance.device)
            return torch.exp(-distance[:, None] / (length * scales)).mean(1)
        return 1.0 - torch.tanh(distance / length)

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        time_out = self.episode_length_buf >= self.max_episode_length - 1

        current_wp = self._current_ref_w(self._robot._ALL_INDICES)
        tracking_error = torch.linalg.norm(current_wp - self._robot.data.root_pos_w, dim=1)

        too_low       = self._robot.data.root_pos_w[:, 2] < 0.1
        too_far       = tracking_error > self.cfg.reset_thres
        died = torch.logical_or(too_low, too_far)

        return died, time_out

    def _reset_idx(self, env_ids: torch.Tensor | None):
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = self._robot._ALL_INDICES

        extras: dict = {}
        for key in self._episode_sums.keys():
            episodic_sum_avg = torch.mean(self._episode_sums[key][env_ids])
            extras["Episode_Reward/" + key] = episodic_sum_avg / self.max_episode_length_s
            self._episode_sums[key][env_ids] = 0.0
        self.extras["log"] = {}
        self.extras["log"].update(extras)
        extras = {}
        # tensors, not .item(): skrl logs only one-element tensors and silently drops floats
        extras["Episode_Termination/died"]     = torch.count_nonzero(self.reset_terminated[env_ids])
        extras["Episode_Termination/time_out"] = torch.count_nonzero(self.reset_time_outs[env_ids])
        self.extras["log"].update(extras)
        self._log_tracking_metrics(env_ids)  # before super()._reset_idx zeroes episode_length_buf

        self._sample_traj_params(env_ids)

        self._robot.reset(env_ids)
        super()._reset_idx(env_ids)
        if len(env_ids) == self.num_envs:
            self.episode_length_buf = torch.randint_like(
                self.episode_length_buf, high=int(self.max_episode_length)
            )

        self._actions[env_ids] = self._hover_cmd

        # restart the trajectory clock before computing the spawn point below, and the effort sum
        # (_error needs no clearing: its slots past episode_step are masked)
        self.episode_step[env_ids] = 0
        self._effort_sum[env_ids] = 0.0

        traj_start = self._compute_traj(
            steps=1, env_ids=env_ids, step_size=0.0
        )[:, 0, :]  # [N, 3]

        joint_pos = self._robot.data.default_joint_pos[env_ids]
        joint_vel = self._robot.data.default_joint_vel[env_ids]
        default_root_state = self._robot.data.default_root_state[env_ids].clone()
        default_root_state[:, :3] = traj_start

        spawn = default_root_state.clone()
        xy, z = self.cfg.spawn_xy_offset, self.cfg.spawn_z_offset
        spawn[:, :2] += torch.zeros_like(spawn[:, :2]).uniform_(-xy, xy)
        spawn[:, 2]  += torch.zeros_like(spawn[:, 2]).uniform_(-z, z)
        spawn[:, 2]   = spawn[:, 2].clamp(min=0.2)

        self._robot.write_root_pose_to_sim(spawn[:, :7], env_ids)
        self._robot.write_root_velocity_to_sim(default_root_state[:, 7:], env_ids)
        self._robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids)

        self._ctrl.reset(env_ids)

        # sim-to-real knobs: clear the command history (hover command, not zeros, in Att/Rate mode),
        # draw this episode's motor tau, latency, noise offset, wind and actuation scales, and flag the
        # observation window for a refill
        n, dev = len(env_ids), self.device
        tau_up = torch.empty(n, device=dev).uniform_(*self.cfg.motor_tau_range)
        tau_down = torch.empty(n, device=dev).uniform_(*self.cfg.motor_tau_down_range) if self.cfg.motor_tau_down_range else None
        self._ctrl.set_motor_tau(tau_up, env_ids, tau_down=tau_down)
        self.cmd_history[env_ids] = self._hover_cmd
        self.delay_steps[env_ids] = torch.randint(self.delay_min_steps, self.delay_max_steps + 1, (n,), device=dev)
        # drawn from N(0, 1), not set to 0, so the noise is at full strength from the first step
        self.obs_noise_state[env_ids] = torch.randn(n, self._obs_step_dim, device=dev)
        self.obs_noise_bias[env_ids] = self.cfg.noise_bias_std * torch.randn(n, self._obs_step_dim, device=dev)
        # wind: uniform strength in the range, uniform 3-D direction (normalised Gaussian vector)
        direction = torch.randn(n, 3, device=dev)
        direction = direction / direction.norm(dim=1, keepdim=True)
        strength = torch.empty(n, 1, device=dev).uniform_(*self.cfg.wind_force_range)
        self.wind_force_world[env_ids] = strength * direction
        # actuation scales (uniform_(1, 1) gives exactly 1, so the defaults need no branch)
        self.thrust_scale[env_ids] = torch.empty(n, device=dev).uniform_(*self.cfg.thrust_scale_range)
        self.torque_scale[env_ids] = torch.empty(n, device=dev).uniform_(*self.cfg.torque_scale_range)
        self.obs_window_fresh[env_ids] = True

        if self.cfg.debug_vis and (0 in env_ids.tolist()):
            self._draw_env0_traj()
            if not self._camera_initialised:
                self._init_camera_env0()
                self._camera_initialised = True

    def _log_tracking_metrics(self, env_ids: torch.Tensor):
        """Log the tracking metrics of the episodes ending now, before their reset.

        Per-episode values go to ``extras["step_metrics"]`` (one row per entry of ``env_ids``,
        crashed episodes included) for ``play.py --eval_csv``. The training means in
        ``extras["log"]`` use only full-length episodes that timed out: crashes are counted by
        ``Metrics/crash_rate``, and the episodes cut short by the randomised first reset would
        bias the means.

        Args:
            env_ids: environments whose episode ends at this step.
        """
        length = self.episode_step[env_ids]
        e = self._error[env_ids]  # (E, T)
        valid = torch.arange(e.shape[1], device=self.device) < length.unsqueeze(1)  # this episode's steps
        e = e * valid  # stale slots -> 0, so they add nothing to the sums nor to the max (e >= 0)
        steps = valid.sum(1).clamp_min(1).float()  # 0 only at the initial reset, before any step
        metrics = {
            "tracking_rmse": (e.square().sum(1) / steps).sqrt(),
            "tracking_mean_error": e.sum(1) / steps,
            "tracking_max_error": e.amax(1),
            "effort": self._effort_sum[env_ids] / length.clamp_min(1).float(),
        }
        died = self.reset_terminated[env_ids]
        self.extras["step_metrics"] = {"env_ids": env_ids, "died": died, "length": length, **metrics}

        self.extras["log"]["Metrics/crash_rate"] = died.float().mean()
        full = self.reset_time_outs[env_ids] & ~died & (length == self.episode_length_buf[env_ids])
        for key, value in metrics.items():
            mean = value[full].mean()  # NaN when no episode in env_ids is full
            if torch.isfinite(mean):  # a NaN would poison skrl's mean over the whole write interval
                self.extras["log"]["Metrics/" + key] = mean

    def _draw_env0_traj(self):
        """Draw the full trajectory for env 0 as white lines."""
        env0 = torch.tensor([0], device=self.device)
        n_pts = 800
        traj_vis = self._compute_traj(steps=n_pts, env_ids=env0, step_size=1.0)[0]  # [n_pts, 3]
        pts = [tuple(p) for p in traj_vis.cpu().tolist()]
        p0 = pts[:-1]
        p1 = pts[1:]
        n = len(p0)
        self._draw.clear_lines()
        self._draw.draw_lines(p0, p1, [(1.0, 1.0, 1.0, 1.0)] * n, [2.0] * n)

    def _init_camera_env0(self):
        """Point the default perspective camera at env 0's trajectory centre."""
        import numpy as np
        from isaacsim.core.utils.viewports import set_camera_view

        origin = self._terrain.env_origins[0].cpu().numpy()
        traj_c = origin + np.array(self.cfg.traj_origin, dtype=np.float32)
        eye    = traj_c + np.array([6.0, -6.0, 5.0], dtype=np.float32)
        set_camera_view(eye=eye, target=traj_c)

    def _set_debug_vis_impl(self, debug_vis: bool):
        if not debug_vis:
            self._draw.clear_lines()

    def _debug_vis_callback(self, event):
        pass
