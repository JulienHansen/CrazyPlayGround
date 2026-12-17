"""Rate-PursuitEvasionState, the parts without Isaac Lab: observation conventions, action maps, evaders.

Run: python -m pytest tests/test_pursuit_evasion_state_pure.py   (torch only)
"""

import importlib
import json
import math
import os
import sys
import types

import pytest
import torch

_DIR = os.path.join(os.path.dirname(__file__), "..", "source", "CrazyPlayGround", "CrazyPlayGround", "tasks", "direct",
                    "pursuit_evasion_state")
_pkg = types.ModuleType("pes")
_pkg.__path__ = [_DIR]
sys.modules["pes"] = _pkg
ob = importlib.import_module("pes.observation")
evaders = importlib.import_module("pes.evaders")

LO = torch.tensor([-2.0, -1.0, 0.3])
HI = torch.tensor([2.0, 1.0, 1.8])
MASS_G = 0.0318 * 9.81
T_MIN, T_MAX = 0.5 * MASS_G, 0.48
N_PER_T16 = 0.48 / 65535.0


def quat_yaw(yaw: float) -> torch.Tensor:
    return torch.tensor([[math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]])


def obs_of(pos, quat, vel, rates, opp_pos, opp_vel, prev=None):
    prev = torch.zeros(1, 4) if prev is None else prev
    t = lambda v: torch.tensor([v], dtype=torch.float32)  # noqa: E731
    return ob.observe(t(pos), quat, t(vel), t(rates), t(opp_pos), t(opp_vel), prev, LO, HI)[0]


def test_the_observation_has_its_documented_size_and_layout():
    o = obs_of([0.0, 0.0, 1.05], quat_yaw(0.0), [0.0] * 3, [0.0] * 3, [1.0, 0.0, 1.05], [0.0] * 3,
               torch.tensor([[0.1, 0.2, 0.3, 0.4]]))
    assert o.shape == (ob.OBS_DIM,) == (32,)
    torch.testing.assert_close(o[0:3], torch.zeros(3))  # arena centre
    torch.testing.assert_close(o[3:12], torch.eye(3).reshape(9))
    torch.testing.assert_close(o[18:21], torch.tensor([1.0, 0.0, 0.0]) / ob.POS_SCALE)
    torch.testing.assert_close(o[27], torch.tensor(1.0 / ob.POS_SCALE))
    torch.testing.assert_close(o[28:32], torch.tensor([0.1, 0.2, 0.3, 0.4]))


def test_the_position_is_centred_and_scaled_by_the_half_arena():
    o = obs_of([2.0, -1.0, 1.8], quat_yaw(0.0), [0.0] * 3, [0.0] * 3, [0.0] * 3, [0.0] * 3)
    torch.testing.assert_close(o[0:3], torch.tensor([1.0, -1.0, 1.0]))


def test_the_quaternion_is_w_first_body_to_world():
    # yaw +90 deg about world z: the body x axis points along world +y (first column of R)
    rot = ob.rotation_matrix(quat_yaw(math.pi / 2))[0]
    torch.testing.assert_close(rot[:, 0], torch.tensor([0.0, 1.0, 0.0]), atol=1e-6, rtol=0)
    # a target on world +y is straight ahead in the body frame (x forward)
    o = obs_of([0.0, 0.0, 1.0], quat_yaw(math.pi / 2), [0.0, 1.0, 0.0], [0.0] * 3, [0.0, 2.0, 1.0], [0.0] * 3)
    torch.testing.assert_close(o[18:21], torch.tensor([2.0, 0.0, 0.0]) / ob.POS_SCALE, atol=1e-6, rtol=0)
    torch.testing.assert_close(o[12:15], torch.tensor([1.0, 0.0, 0.0]) / ob.VEL_SCALE, atol=1e-6, rtol=0)


def test_body_rates_pass_through_in_the_body_frame_flu():
    o = obs_of([0.0, 0.0, 1.0], quat_yaw(0.7), [0.0] * 3, [1.0, -2.0, 3.0], [0.0] * 3, [0.0] * 3)
    torch.testing.assert_close(o[15:18], torch.tensor([1.0, -2.0, 3.0]) / ob.RATE_SCALE)


def test_a_positive_action_is_a_positive_body_rate_at_720_dps():
    rates = ob.body_rate_setpoint(torch.tensor([[1.0, -0.5, 0.25, 0.0]]), 4 * math.pi)
    torch.testing.assert_close(rates, torch.tensor([[math.radians(720), -math.radians(360), math.radians(180)]]))


def test_the_thrust_spans_min_to_max_thrust_linearly():
    a = torch.tensor([[0.0, 0.0, 0.0, -1.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
    t = ob.thrust_setpoint(a, T_MIN, T_MAX)[:, 0]
    torch.testing.assert_close(t, torch.tensor([T_MIN, 0.5 * (T_MIN + T_MAX), T_MAX]))


def test_the_flight_action_gives_the_drone_the_same_thrust_inside_the_flight_range():
    a = torch.stack([torch.zeros(41)] * 3 + [torch.linspace(-1, 0.74, 41)], dim=-1)
    flight = ob.flight_action(a, T_MIN, T_MAX, N_PER_T16)
    torch.testing.assert_close(ob.flight_thrust16(flight) * N_PER_T16, ob.thrust_setpoint(a, T_MIN, T_MAX))
    torch.testing.assert_close(flight[:, :3], a[:, :3])
    torch.testing.assert_close(ob.env_action(flight, T_MIN, T_MAX, N_PER_T16), a, atol=1e-5, rtol=0)


def test_above_thrust16_60000_the_flight_action_is_clipped():
    a = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
    flight = ob.flight_action(a, T_MIN, T_MAX, N_PER_T16)
    assert float(flight[0, 3]) == 1.0
    assert float(ob.flight_thrust16(flight)[0, 0]) == pytest.approx(60000.0, abs=0.01)
    t16_min, t16_max = T_MIN / N_PER_T16, T_MAX / N_PER_T16
    assert t16_min == pytest.approx(21296, abs=1) and t16_max == pytest.approx(65535, abs=0.01)


def _evaders(n=256, **kw):
    cfg = evaders.ScriptedEvaderCfg(**kw)
    return evaders.ScriptedEvaders(cfg, n, LO, HI, 0.02, torch.device("cpu")), cfg


@pytest.mark.parametrize("family", range(4))
def test_each_scripted_family_gives_capped_finite_setpoints(family):
    weights = [0.0] * 4
    weights[family] = 1.0
    ev, cfg = _evaders(family_weights=tuple(weights))
    pos = LO + 0.3 + (HI - LO - 0.6) * torch.rand(256, 3)
    ev.reset(torch.arange(256), pos)
    assert bool((ev.family == family).all())
    far = pos + torch.tensor([3.0, 0.0, 0.0])
    for _ in range(50):
        v = ev.step(pos, far)
        assert bool(torch.isfinite(v).all()) and float(v.norm(dim=-1).max()) <= cfg.max_speed + 1e-5
        pos = pos + 0.02 * v


def test_a_dodge_starts_when_the_pursuer_comes_within_the_trigger_and_is_sideways():
    ev, cfg = _evaders(family_weights=(1.0, 0.0, 0.0, 0.0), dodge_share=1.0, dodge_vertical_share=0.0,
                       dodge_speed_range=(1.0, 1.2))  # room along x (2 m) for every drawn dodge
    pos = torch.tensor([[0.0, 0.0, 1.0]]).repeat(256, 1)
    ev.reset(torch.arange(256), pos)
    v = ev.step(pos, pos + torch.tensor([1.0, 0.0, 0.0]))
    assert float(v.norm(dim=-1).max()) < 1e-6  # far: holds
    v = ev.step(pos, pos + torch.tensor([0.0, 0.3, 0.0]))
    speed = v.norm(dim=-1)
    assert bool((speed >= cfg.dodge_speed_range[0] - 1e-5).all()) and bool((speed <= cfg.dodge_speed_range[1] + 1e-5).all())
    torch.testing.assert_close(v[:, 1:], torch.zeros(256, 2), atol=1e-6, rtol=0)  # along x: perpendicular, with room


def test_the_literals_of_the_scripted_functions_match_the_constants():
    o = obs_of([0.0, 0.0, 1.05], quat_yaw(0.0), [3.0, 0.0, 0.0], [math.pi, 0.0, 0.0], [4.0, 0.0, 1.05], [0.0] * 3)
    assert float(o[12]) == pytest.approx(3.0 / ob.VEL_SCALE) and float(o[15]) == pytest.approx(math.pi / ob.RATE_SCALE)
    assert float(o[27]) == pytest.approx(4.0 / ob.POS_SCALE)
    t16 = ob.flight_thrust16(torch.tensor([[0.0, 0.0, 0.0, -1.0], [0.0, 0.0, 0.0, 1.0]]))[:, 0]
    assert t16.tolist() == pytest.approx([ob.THRUST16_LOW, ob.THRUST16_LOW + 100 * ob.THRUST16_PER_PERCENT])


def _fly(ev, pos, pursuer_of, steps=1000, dt=0.02, tau=0.2):
    """Evaders tracking their setpoints through a first-order velocity lag ``tau`` (s); returns the exit mask."""
    vel = torch.zeros_like(pos)
    out = torch.zeros(len(pos), dtype=torch.bool)
    for _ in range(steps):
        sp = ev.step(pos, pursuer_of(pos))
        vel = vel + (sp - vel) * (dt / tau)
        pos = pos + vel * dt
        out |= ((pos < LO) | (pos > HI)).any(dim=-1)
    return out


@pytest.mark.parametrize("chaser", ["hover", "close"])
def test_scripted_evaders_with_dodges_stay_in_the_arena(chaser):
    torch.manual_seed(0)
    n = 2048
    ev, _ = _evaders(n, dodge_share=1.0, dodge_vertical_share=0.5)
    pos = LO + 0.3 + (HI - LO - 0.6) * torch.rand(n, 3)
    ev.reset(torch.arange(n), pos)
    offset = torch.nn.functional.normalize(torch.randn(n, 3), dim=-1)
    if chaser == "hover":
        hold = pos + 0.45 * offset
        pursuer_of = lambda p: hold  # noqa: E731
    else:
        pursuer_of = lambda p: p + 0.3 * offset  # noqa: E731  # keeps re-triggering dodges from every side, above too
    out = _fly(ev, pos, pursuer_of)
    assert float(out.float().mean()) == 0.0


def test_a_dodge_without_room_below_goes_another_way():
    ev, cfg = _evaders(512, family_weights=(1.0, 0.0, 0.0, 0.0), dodge_share=1.0, dodge_vertical_share=1.0)
    pos = torch.tensor([[0.0, 0.0, 0.62]]).repeat(512, 1)
    ev.reset(torch.arange(512), pos)
    v = ev.step(pos, pos + torch.tensor([0.0, 0.0, 0.3]))  # pursuer straight above: no horizontal side
    room_down = 0.62 - 0.3
    speed_down = (-v[:, 2]).clamp_min(0)
    assert bool((speed_down * (cfg.dodge_duration_range[1] + cfg.dodge_stop_time) <= room_down + 1e-6).all())
    assert float(v[:, 2].min()) >= 0.0  # no room below for any drawn dodge: up instead


def test_outside_the_box_the_pull_back_overrides_the_dodge():
    ev, cfg = _evaders(64, family_weights=(1.0, 0.0, 0.0, 0.0), dodge_share=1.0)
    pos = torch.tensor([[0.0, 0.0, 0.5]]).repeat(64, 1)  # below the box floor 0.3 + wall_margin
    ev.reset(torch.arange(64), pos)
    ev.dodge_left[:] = 0.3
    ev.dodge_vel[:] = torch.tensor([0.0, 0.0, -1.5])
    v = ev.step(pos, pos + torch.tensor([5.0, 0.0, 0.0]))
    assert bool((v[:, 2] > 0).all()) and bool((ev.dodge_left <= 0).all())