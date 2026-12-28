"""Config checks of the Hovering and Tracking envs (env_core.check_hovering / check_tracking).

The checks run on a duck-typed cfg, so a SimpleNamespace stands in for the Isaac Lab configclass.
Each row breaks one rule of a valid baseline; the sim tests only check that the env constructors
call these functions.
"""

import os
import sys
from types import SimpleNamespace

import pytest

sys.path.append(
    os.path.join(os.path.dirname(__file__), "..", "source", "CrazyPlayGround", "CrazyPlayGround", "tasks", "direct")
)
import env_core  # noqa: E402

# valid baselines: any value that passes, not the env defaults (those live in the cfg classes)
COMMON = dict(
    obs_input_hist=1,
    action_input_hist=0,
    action_latency_steps=0,
    action_latency_max_steps=0,
    add_noise=False,
    noise_std=0.01,
    noise_corr=0.0,
    noise_bias_std=0.0,
    wind_force_range=(0.0, 0.0),
    thrust_scale_range=(1.0, 1.0),
    torque_scale_range=(1.0, 1.0),
    distance_reward_shape="tanh",
    distance_reward_length=0.8,
    distance_reward_scales=(1.0, 0.1),
)
HOVERING = dict(
    COMMON,
    control_mode="body_rate",
    max_position_delta=0.1,
    max_velocity=1.0,
    max_roll_pitch=0.5,
    max_yaw_rate=1.5,
    max_body_rate=3.0,
    min_thrust_scale=0.5,
    max_thrust_scale=None,
    motor_tau_range=(0.09, 0.13),
    history_fill_value=-10.0,
    distance_reward_curriculum_ratio=0.0,
    distance_reward_length_min=0.1,
    total_steps=0,
)
TRACKING = dict(
    COMMON,
    control_mode="velocity",
    traj_speed_range=(1.0, 2.0),
    future_traj_steps=4,
    traj_yaw_range=(-3.0, 3.0),
    traj_phase_range=(0.0, 6.0),
    spawn_xy_offset=0.3,
    spawn_z_offset=0.2,
    max_body_rate=3.0,
    min_thrust_scale=0.5,
    max_thrust_scale=None,
    motor_tau_range=(0.025, 0.05),
    motor_tau_down_range=(0.08, 0.12),
)
HOVERING_MODES = ("position", "velocity", "attitude", "body_rate")
TRACKING_MODES = ("position", "velocity", "attitude", "body_rate")


def hovering(**knobs):
    return SimpleNamespace(**{**HOVERING, **knobs})


def tracking(**knobs):
    return SimpleNamespace(**{**TRACKING, **knobs})


@pytest.mark.parametrize("mode", HOVERING_MODES)
def test_hovering_baseline_passes_in_every_mode(mode):
    env_core.check_hovering(hovering(control_mode=mode))


@pytest.mark.parametrize("mode", TRACKING_MODES)
def test_tracking_baseline_passes_in_every_mode(mode):
    env_core.check_tracking(tracking(control_mode=mode))


# shared rules: each row must fail in both envs, with a message naming the field
COMMON_INVALID = [
    ({"obs_input_hist": 0}, "obs_input_hist"),
    ({"action_input_hist": -1}, "action_input_hist"),
    ({"action_latency_steps": -1}, "action_latency_steps"),
    ({"action_latency_steps": 3, "action_latency_max_steps": 2}, "action_latency_max_steps"),
    ({"noise_corr": 1.0}, "noise_corr"),
    ({"noise_corr": -0.1}, "noise_corr"),
    ({"noise_bias_std": -0.1}, "noise_bias_std"),
    ({"wind_force_range": (-0.01, 0.02)}, "wind_force_range"),
    ({"wind_force_range": (0.03, 0.02)}, "wind_force_range"),
    ({"thrust_scale_range": (0.0, 1.2)}, "thrust_scale_range"),
    ({"torque_scale_range": (1.2, 1.1)}, "torque_scale_range"),
    ({"distance_reward_length": 0.0}, "distance_reward_length"),
    ({"distance_reward_shape": "multiexp", "distance_reward_scales": ()}, "distance_reward_scales"),
    ({"distance_reward_shape": "multiexp", "distance_reward_scales": (1.0, 0.0)}, "distance_reward_scales"),
    ({"distance_reward_shape": "gauss"}, "distance_reward_shape"),
]


@pytest.mark.parametrize("knobs, field", COMMON_INVALID, ids=[str(k) for k, _ in COMMON_INVALID])
@pytest.mark.parametrize("check, make", [(env_core.check_hovering, hovering), (env_core.check_tracking, tracking)], ids=["hovering", "tracking"])
def test_common_rules_raise(check, make, knobs, field):
    with pytest.raises(ValueError, match=field):
        check(make(**knobs))


@pytest.mark.parametrize(
    "knobs",
    [
        {"control_mode": "thrust"},
        {"control_mode": "position", "max_position_delta": 0.0},
        {"control_mode": "velocity", "max_velocity": 0.0},
        {"control_mode": "attitude", "max_roll_pitch": 0.0},
        {"control_mode": "attitude", "max_yaw_rate": -0.1},
        {"control_mode": "body_rate", "max_body_rate": -1.0},
        {"control_mode": "attitude", "min_thrust_scale": 1.2},
        {"control_mode": "body_rate", "min_thrust_scale": 0.0},
        {"control_mode": "body_rate", "min_thrust_scale": 1.1},
        {"control_mode": "body_rate", "max_thrust_scale": 0.9},
        {"motor_tau_range": (0.09, 0.05)},
        {"motor_tau_range": (-0.01, 0.05)},
        {"history_fill_value": 0.0},
        {"history_fill_value": -1.0},
        {"history_fill_value": 1.0},
        {"distance_reward_shape": "exp"},  # a single exponential is multiexp with scales (1.0,)
        {"distance_reward_curriculum_ratio": -0.1},
        {"distance_reward_curriculum_ratio": 1.1},
        {"distance_reward_curriculum_ratio": 0.5, "total_steps": 0},
        {"distance_reward_curriculum_ratio": 0.5, "total_steps": 100, "distance_reward_length_min": 0.0},
        {"distance_reward_curriculum_ratio": 0.5, "total_steps": 100, "distance_reward_length": 0.2, "distance_reward_length_min": 0.3},
    ],
    ids=str,
)
def test_hovering_rules_raise(knobs):
    with pytest.raises(ValueError):
        env_core.check_hovering(hovering(**knobs))


@pytest.mark.parametrize(
    "knobs",
    [
        {"traj_speed_range": (0.0, 1.0)},
        {"traj_speed_range": (2.0, 1.0)},
        {"future_traj_steps": 0},
        {"noise_std": -0.01},
        {"traj_yaw_range": (1.0, -1.0)},
        {"traj_phase_range": (1.0, 0.0)},
        {"spawn_xy_offset": -0.1},
        {"spawn_z_offset": -0.1},
        {"control_mode": "attitude", "min_thrust_scale": 1.2},
        {"control_mode": "attitude", "min_thrust_scale": 0.0},
        {"control_mode": "attitude", "max_thrust_scale": 0.9},
        {"control_mode": "attitude", "min_thrust_scale": 1.0, "max_thrust_scale": 1.0},  # min < max
        {"control_mode": "body_rate", "max_body_rate": 0.0},
        {"control_mode": "body_rate", "min_thrust_scale": 1.2},
        {"control_mode": "body_rate", "max_thrust_scale": 0.9},
        {"motor_tau_range": (0.09, 0.05)},
        {"motor_tau_range": (-0.01, 0.05)},
        {"motor_tau_down_range": (0.12, 0.05)},
        {"motor_tau_down_range": (-0.01, 0.05)},
    ],
    ids=str,
)
def test_tracking_rules_raise(knobs):
    with pytest.raises(ValueError):
        env_core.check_tracking(tracking(**knobs))


@pytest.mark.parametrize(
    "check, make, knobs",
    [
        # boundaries that are allowed: a check must not be stricter than its message
        (env_core.check_hovering, hovering, {"action_latency_steps": 3, "action_latency_max_steps": 0}),
        (env_core.check_hovering, hovering, {"action_latency_steps": 2, "action_latency_max_steps": 2}),
        (env_core.check_hovering, hovering, {"history_fill_value": -1.5}),
        (env_core.check_hovering, hovering, {"distance_reward_shape": "multiexp", "distance_reward_scales": (1.0,)}),
        (env_core.check_hovering, hovering, {"distance_reward_curriculum_ratio": 1.0, "total_steps": 10, "distance_reward_length_min": 0.8}),
        (env_core.check_hovering, hovering, {"control_mode": "attitude", "max_yaw_rate": 0.0}),
        (env_core.check_hovering, hovering, {"control_mode": "attitude", "min_thrust_scale": 1.0, "max_thrust_scale": 1.0}),
        (env_core.check_tracking, tracking, {"distance_reward_shape": "exp"}),
        (env_core.check_tracking, tracking, {"noise_std": 0.0, "wind_force_range": (0.02, 0.02)}),
        (env_core.check_tracking, tracking, {"spawn_xy_offset": 0.0, "spawn_z_offset": 0.0}),
        (env_core.check_tracking, tracking, {"control_mode": "attitude", "max_thrust_scale": 1.2}),
        (env_core.check_tracking, tracking, {"motor_tau_down_range": None}),
    ],
    ids=lambda v: v if isinstance(v, dict) else getattr(v, "__name__", ""),
)
def test_boundaries_accepted(check, make, knobs):
    check(make(**knobs))


@pytest.mark.parametrize("check, make", [(env_core.check_hovering, hovering), (env_core.check_tracking, tracking)], ids=["hovering", "tracking"])
def test_noise_knobs_without_add_noise_warn(check, make, caplog):
    check(make(noise_corr=0.5, noise_bias_std=0.1))
    assert "no effect without add_noise" in caplog.text
    caplog.clear()
    check(make(add_noise=True, noise_corr=0.5, noise_bias_std=0.1))
    assert "no effect" not in caplog.text
