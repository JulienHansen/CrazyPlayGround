"""Helpers shared by the CPU tests. Rotations here are built without any quaternion library, for the
quaternion-order tests."""

import math

import torch

ROLL, PITCH, YAW = 0.3, -0.2, 0.7  # rad; three distinct, non-zero angles so no axis swap goes unseen


def rot_xyz(roll: float, pitch: float, yaw: float) -> torch.Tensor:
    """(3, 3) body-to-world rotation Rz(yaw) Ry(pitch) Rx(roll), angles in rad."""
    cr, sr, cp, sp, cy, sy = (f(a) for a in (roll, pitch, yaw) for f in (math.cos, math.sin))
    rx = torch.tensor([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    ry = torch.tensor([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rz = torch.tensor([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    return rz @ ry @ rx


def quat_wxyz(roll: float, pitch: float, yaw: float) -> torch.Tensor:
    """(4,) unit quaternion (w, x, y, z) of rot_xyz(roll, pitch, yaw)."""
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return torch.tensor([cr * cp * cy + sr * sp * sy,
                         sr * cp * cy - cr * sp * sy,
                         cr * sp * cy + sr * cp * sy,
                         cr * cp * sy - sr * sp * cy])


def quat_xyzw(roll: float, pitch: float, yaw: float) -> torch.Tensor:
    """(4,) unit quaternion (x, y, z, w) of rot_xyz(roll, pitch, yaw), Isaac Lab 3 order."""
    return quat_wxyz(roll, pitch, yaw).roll(-1)
