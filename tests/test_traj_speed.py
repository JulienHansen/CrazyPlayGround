"""The tracking reference moves at the requested speed."""

import pytest
import torch

from test_traj_tracking_scripts import load_training_trajectories
from common.tracking import Reference, TRAJ_STEP_SIZE  # noqa: E402 (path set by the import above)

DT = 0.01               # policy step, s
EPISODE_STEPS = 1000
NUM_SEGMENTS = 256      # tracking_env.TRAJ_NUM_WAYPOINTS
SMOOTH = ("lemniscate", "circle", "vertical_circle", "trefoil")
TOLERANCE = 0.01


def speeds(points: torch.Tensor) -> torch.Tensor:
    """Speed between consecutive (S, 3) positions, m/s."""
    return torch.linalg.norm(points[1:] - points[:-1], dim=-1) / DT


@pytest.mark.parametrize("traj_type", ["lemniscate", "circle", "vertical_circle", "sine_wave", "epitrochoid",
                                       "trefoil", "polygon"])
def test_sim_reference_speed(monkeypatch, traj_type):
    training = load_training_trajectories(monkeypatch)
    t = torch.linspace(0.0, 2.0 * torch.pi, 4 * NUM_SEGMENTS + 1)
    shape = training.TRAJECTORIES[traj_type]
    raws = [shape(t, c=c) for c in (-0.6, 0.0, 0.6)] if traj_type == "lemniscate" else [shape(t)]
    for raw in raws:
        for xy, z in ((1.5, 0.8), (1.5, 1.5), (3.0, 0.8), (3.0, 1.5)):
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


@pytest.mark.parametrize("traj_type", ["lemniscate", "circle"])
def test_single_drone_reference_speed(traj_type):
    for xy, speed in ((1.5, 1.0), (0.75, 1.0), (1.5, 0.3)):
        ref = Reference(traj_type, [xy, xy, 1.0], speed)
        steps = range(int(ref.length.item() / (speed * DT)) + 100)
        pts = torch.stack([ref.waypoints(s) for s in steps])
        for k in range(pts.shape[1]):
            assert (speeds(pts[:, k]) / speed - 1.0).abs().max() < TOLERANCE
        assert torch.linalg.norm(pts[0, 0] - ref.start()) == pytest.approx(speed * TRAJ_STEP_SIZE * DT, rel=TOLERANCE)
