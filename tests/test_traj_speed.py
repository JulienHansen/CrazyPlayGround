"""The tracking reference moves at the requested speed (m/s), in the sim and in the deploy scripts."""

import importlib.util
import os
import sys
import types
from unittest import mock

import pytest
import torch

from test_traj_tracking_scripts import load_training_trajectories

EXECUTION = os.path.join(os.path.dirname(__file__), "..", "execution")
SCRIPTS = [f"{folder}/traj_tracking/exec_{mode}.py"
           for folder in ("single_drone_exec", "multi_drones_exec") for mode in ("vel", "pos", "att")]
DT = 0.01               # policy step, s
EPISODE_STEPS = 1000    # 10 s
NUM_SEGMENTS = 256      # tracking_env.TRAJ_NUM_WAYPOINTS
SMOOTH = ("lemniscate", "circle", "vertical_circle", "trefoil")  # no sharp corners
TOLERANCE = 0.01


def speeds(points: torch.Tensor) -> torch.Tensor:
    """Speed between consecutive (S, 3) positions one policy step apart, m/s."""
    return torch.linalg.norm(points[1:] - points[:-1], dim=-1) / DT


@pytest.mark.parametrize("traj_type", ["lemniscate", "circle", "vertical_circle", "sine_wave", "epitrochoid",
                                       "trefoil", "polygon"])
def test_sim_reference_speed(monkeypatch, traj_type):
    """Mean speed of an episode within 1 %, and every step too for the smooth shapes."""
    training = load_training_trajectories(monkeypatch)
    t = torch.linspace(0.0, 2.0 * torch.pi, 4 * NUM_SEGMENTS + 1)
    shape = training.TRAJECTORIES[traj_type]
    raws = [shape(t, c=c) for c in (-0.6, 0.0, 0.6)] if traj_type == "lemniscate" else [shape(t)]
    for raw in raws:
        for xy, z in ((1.5, 0.8), (1.5, 1.5), (3.0, 0.8), (3.0, 1.5)):  # corners of the cfg's scale ranges
            lap, length = training.resample_by_arc_length((raw * torch.tensor([xy, xy, z]))[None], NUM_SEGMENTS)
            for speed in (0.3, 1.0, 2.0):
                distance = speed * DT * torch.arange(EPISODE_STEPS + 1)
                got = speeds(training.interp_waypoints(lap, length, distance[None])[0])
                case = f"scale {xy}, {z} m, {speed} m/s"
                assert got.mean().item() == pytest.approx(speed, rel=TOLERANCE), case
                if traj_type in SMOOTH:
                    assert (got / speed - 1.0).abs().max() < TOLERANCE, case


def test_every_training_shape_is_tested(monkeypatch):
    training = load_training_trajectories(monkeypatch)
    tested = {"sine_wave", "epitrochoid", "polygon", *SMOOTH}
    assert set(training.TRAJECTORIES) == tested


def load_script(monkeypatch, path):
    """Import a script under a unique name, on the CPU and without a radio."""
    spec = importlib.util.spec_from_file_location("speed_" + path.replace("/", "_")[:-3], os.path.join(EXECUTION, path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "device", torch.device("cpu"))
    monkeypatch.setattr(mod, "Crazyflie", mock.MagicMock())
    return mod


@pytest.mark.parametrize("path", SCRIPTS)
def test_script_reference_speed(monkeypatch, path):
    """Each look-ahead point moves at the requested speed, whatever the scale, from the trajectory's start."""
    mod = load_script(monkeypatch, path)
    multi = path.startswith("multi")
    where = [0.5, -0.5, 1.2] if multi else mod.TRAJ_ORIGIN
    xy = mod.TRAJ_SCALE[0]
    for scale, speed in (([xy, xy, 1.0], mod.TRAJ_SPEED), ([xy / 2, xy / 2, 1.0], mod.TRAJ_SPEED), ([xy, xy, 1.0], 0.3)):
        monkeypatch.setattr(mod, "TRAJ_SCALE", scale)
        kwargs = dict(name="cf1", origin=where) if multi else {}
        if path == "single_drone_exec/traj_tracking/exec_vel.py":
            kwargs["traj_scale"] = scale
        controller = mod.CrazyflieController(uri="fake", agent=None, traj_speed=speed, **kwargs)
        tail = (controller.origin,) if multi else ()
        steps = range(int(controller.lap[1].item() / (speed * DT)) + 100)  # past one lap
        pts = torch.stack([mod.compute_waypoints_world(s, controller.lap, controller.traj_speed, *tail) for s in steps])
        for k in range(mod.FUTURE_STEPS):
            assert (speeds(pts[:, k]) / speed - 1.0).abs().max() < TOLERANCE
            assert torch.allclose(pts[5 * k:, 0], pts[:len(pts) - 5 * k, k], atol=1e-5)  # 5 steps apart
        start = torch.tensor([scale[0] + where[0], where[1], where[2]])
        assert torch.linalg.norm(pts[0, 0] - start) == pytest.approx(speed * 5 * DT, rel=TOLERANCE)


@pytest.mark.parametrize("path", SCRIPTS)
def test_traj_speed_flag(monkeypatch, path):
    """--traj-speed reaches every controller; 0, negative and non-finite values are refused."""
    mod = load_script(monkeypatch, path)
    drones = 2 if path.startswith("multi") else 1

    class Stop(Exception):
        pass

    made = []

    def controller(**kwargs):
        made.append(kwargs["traj_speed"])
        if len(made) == drones:
            raise Stop

    monkeypatch.setattr(mod, "CrazyflieController", controller)
    monkeypatch.setattr(mod, "load_agent", lambda *args: None)
    monkeypatch.setattr(mod, "cflib", types.SimpleNamespace(crtp=mock.MagicMock()))
    ckpts = ["--checkpoint1", "a.pt", "--checkpoint2", "b.pt"] if drones == 2 else ["--checkpoint", "a.pt"]
    for flags, expected in (([], mod.TRAJ_SPEED), (["--traj-speed", "0.4"], 0.4)):
        made.clear()
        monkeypatch.setattr(sys, "argv", ["exec", *ckpts, *flags])
        with pytest.raises(Stop):
            mod.main()
        assert made == [expected] * drones
    for bad in ("0", "-1", "nan", "inf"):
        monkeypatch.setattr(sys, "argv", ["exec", *ckpts, f"--traj-speed={bad}"])
        with pytest.raises(SystemExit):
            mod.main()
