"""Unit tests of the geofence, the landing guards and the env.yaml reader in
execution/single_drone_exec/common/utils.py."""

import os
import sys
import threading
import time
import types

import pytest
import torch

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "execution", "single_drone_exec"))
from common import utils  # noqa: E402
from common.utils import (ARENA_FENCE, ARENA_MAX_HEIGHT_M, ARENA_MIN_HEIGHT_M, Fence,  # noqa: E402
                          fly_back_and_land, go_to_unless_landing, land_once, read_obs_hist,
                          takeoff_unless_landing, wait_while_flight_continues)

FENCE = Fence(lo=(-2.0, -1.0, 0.3), hi=(2.0, 1.0, 1.8), lookahead_s=0.1)
STILL = torch.zeros(3)


def test_inside_is_no_breach():
    assert FENCE.breach(torch.tensor([0.0, 0.0, 1.0]), STILL) is None
    assert FENCE.breach(torch.tensor([2.0, -1.0, 0.3]), STILL) is None  # on the faces is still inside


@pytest.mark.parametrize("axis", range(3))
@pytest.mark.parametrize("side", ("lo", "hi"))
def test_each_face_trips(axis, side):
    pos = torch.tensor([0.0, 0.0, 1.0])
    pos[axis] = getattr(FENCE, side)[axis] + (-0.01 if side == "lo" else 0.01)
    assert FENCE.breach(pos, STILL).startswith("Position [")


def test_lookahead_trips_before_the_face():
    pos = torch.tensor([0.0, 0.0, 0.4])
    assert FENCE.breach(pos, torch.tensor([0.0, 0.0, -0.9])) is None  # 0.31 m in 0.1 s
    assert FENCE.breach(pos, torch.tensor([0.0, 0.0, -1.5])).startswith("Position in 0.1 s")  # 0.25 m


def test_clamp_moves_onto_the_box():
    assert FENCE.clamp(torch.tensor([3.0, -0.5, 0.1])).tolist() == pytest.approx([2.0, -0.5, 0.3])
    inside = torch.tensor([0.1, 0.2, 1.0])
    assert torch.equal(FENCE.clamp(inside), inside)


def test_arena_fence_holds_its_safe_hover_point():
    assert ARENA_FENCE.breach(torch.tensor(ARENA_FENCE.safe_hover_pos), STILL) is None


def test_arena_fence_z_bounds_are_the_arena_heights():
    assert ARENA_FENCE.lo[2] == ARENA_MIN_HEIGHT_M and ARENA_FENCE.hi[2] == ARENA_MAX_HEIGHT_M


# ── Landing guards: no high-level command after a land ────────────────────────

class RecordingCommander:
    def __init__(self, sent):
        self.sent = sent

    def __getattr__(self, name):
        return lambda *args: self.sent.append((name, args))


class FakeController:
    """What the guards read: cf, lock, running, landing."""

    def __init__(self):
        self.sent = []
        self.cf = types.SimpleNamespace(commander=RecordingCommander(self.sent),
                                        high_level_commander=RecordingCommander(self.sent),
                                        is_connected=lambda: True)
        self.lock = threading.Lock()
        self.running, self.landing = True, False
        self.current_pos, self._last_pos_time = torch.zeros(3), float("inf")  # never stale

    def names(self):
        return [name for name, _ in self.sent]


@pytest.fixture
def no_sleep(monkeypatch):
    monkeypatch.setattr(utils, "time", types.SimpleNamespace(time=time.time, sleep=lambda seconds: None))


def test_takeoff_and_go_to_are_refused_after_a_land():
    controller = FakeController()
    assert takeoff_unless_landing(controller, 1.0, 3.0)
    assert go_to_unless_landing(controller, (1.0, 0.0, 1.0), 2.0)
    land_once(controller)
    assert not takeoff_unless_landing(controller, 1.0, 3.0)
    assert not go_to_unless_landing(controller, (1.0, 0.0, 1.0), 2.0, hand_over_from_low_level=True)
    assert controller.names() == ["takeoff", "go_to", "send_notify_setpoint_stop", "land"]


def test_takeoff_is_refused_once_stopped_but_a_go_to_is_not():
    """fly_back_and_land sets running False on purpose and still needs its go_tos."""
    controller = FakeController()
    controller.running = False
    assert not takeoff_unless_landing(controller, 1.0, 3.0)
    assert go_to_unless_landing(controller, (0.0, 0.0, 1.0), 2.0, hand_over_from_low_level=True)
    assert controller.names() == ["send_notify_setpoint_stop", "go_to"]


def test_wait_returns_early_when_stopped(no_sleep, monkeypatch):
    controller = FakeController()
    assert wait_while_flight_continues(controller, 1.0)
    polls = []

    def sleep_then_stop(seconds):
        polls.append(seconds)
        if len(polls) == 3:
            controller.running = False

    monkeypatch.setattr(utils, "time", types.SimpleNamespace(time=time.time, sleep=sleep_then_stop))
    assert not wait_while_flight_continues(controller, 10.0)
    assert len(polls) == 3


def test_fly_back_sends_no_go_to_once_landing(no_sleep):
    controller = FakeController()
    land_once(controller)  # stop() landed just before the breach
    fly_back_and_land(controller, ARENA_FENCE, "test breach", torch.tensor([0.0, 0.0, 2.0]), stale_timeout_s=1.0)
    assert controller.names() == ["send_notify_setpoint_stop", "land"]


# ── env.yaml: a knob the file lacks takes its default ─────────────────────────

def _run_checkpoint(tmp_path, env_yaml):
    os.makedirs(tmp_path / "params")
    (tmp_path / "params" / "env.yaml").write_text(env_yaml)
    return str(tmp_path / "checkpoints" / "best_agent.pt")


def test_obs_hist_without_action_hist_keeps_k(tmp_path):
    assert read_obs_hist(_run_checkpoint(tmp_path, "obs_input_hist: 4\n")) == (4, 0)


def test_action_hist_without_obs_hist_keeps_m(tmp_path):
    assert read_obs_hist(_run_checkpoint(tmp_path, "action_input_hist: 2\n")) == (1, 2)


def test_neither_knob_lets_the_flags_decide(tmp_path):
    assert read_obs_hist(_run_checkpoint(tmp_path, "observation_space: 6\n")) is None
