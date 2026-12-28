"""The controller's quaternion maths reads (x, y, z, w), Isaac Lab 3's order.

Every value is checked against a rotation built by hand (tests/utils.py) on three distinct
angles, so a w/x swap, a transposed matrix or a wrong rotation direction fails.
"""

import os
import sys

import pytest
import torch

HERE = os.path.dirname(__file__)
PKG = os.path.join(HERE, "..", "source", "CrazyPlayGround", "CrazyPlayGround")
sys.path.append(PKG)
from controllers import CascadePIDController, load_config  # noqa: E402
from controllers.utils.math_utils import (euler_xyz_from_quat, matrix_from_quat, quat_apply,  # noqa: E402
                                          quat_apply_inverse)
from utils import PITCH, ROLL, YAW, quat_xyzw, rot_xyz  # noqa: E402

YAML = os.path.join(PKG, "controllers", "crazyflie.yaml")
R = rot_xyz(ROLL, PITCH, YAW)
Q = quat_xyzw(ROLL, PITCH, YAW)
V = torch.tensor([0.4, -1.1, 2.3])


def test_matrix_from_quat():
    torch.testing.assert_close(matrix_from_quat(Q), R, atol=1e-6, rtol=0)


def test_euler_xyz_from_quat():
    angles = torch.stack(euler_xyz_from_quat(Q))
    torch.testing.assert_close(angles, torch.tensor([ROLL, PITCH, YAW]), atol=1e-6, rtol=0)


def test_quat_apply_is_body_to_world():
    torch.testing.assert_close(quat_apply(Q, V), R @ V, atol=1e-6, rtol=0)
    torch.testing.assert_close(quat_apply_inverse(Q, V), R.T @ V, atol=1e-6, rtol=0)


def test_identity_is_scalar_last():
    identity = torch.tensor([0.0, 0.0, 0.0, 1.0])
    torch.testing.assert_close(matrix_from_quat(identity), torch.eye(3))


def controller():
    """PID of crazyflie.yaml without motor lag, so the first step's moment is the rate PID's own."""
    ctrl = CascadePIDController.from_drone_config(load_config(YAML), num_envs=1, dt=1.0 / 500.0)
    ctrl.set_motor_tau(0.0)
    ctrl.reset()
    return ctrl


def root_state(quat, ang_vel):
    return torch.cat([torch.zeros(3), quat, torch.zeros(3), ang_vel]).unsqueeze(0)


def hover_cmd(ctrl):
    return torch.tensor([[load_config(YAML).physics.mass * 9.81 / ctrl.thrust_cmd_scale]])


@pytest.mark.parametrize("quat, still", [(Q, True), (Q.roll(1), False)], ids=["xyzw", "wxyz"])
def test_attitude_mode_holds_the_pose_it_is_given(quat, still):
    """Attitude setpoint = the pose's own angles: no moment, unless the pose is read in the wrong order."""
    ctrl = controller()
    _, moment = ctrl(root_state(quat, torch.zeros(3)), target_attitude=torch.tensor([[ROLL, PITCH, YAW]]),
                     target_yaw=torch.tensor([[YAW]]), thrust_cmd=hover_cmd(ctrl), command_level="attitude")
    largest = moment.abs().max().item()  # N m
    assert largest < 1e-6 if still else largest > 1e-4


def test_world_rates_are_rotated_into_the_body_frame():
    """A world-frame rate goes through R^T, as Isaac's quat_apply_inverse with the body quaternion."""
    w_b = torch.tensor([0.5, -0.3, 0.2])
    moments = []
    for ang_vel, in_body in ((R @ w_b, False), (w_b, True)):
        ctrl = controller()
        _, moment = ctrl(root_state(Q, ang_vel), target_body_rates=torch.zeros(1, 3), thrust_cmd=hover_cmd(ctrl),
                         command_level="body_rate", body_rates_in_body_frame=in_body)
        moments.append(moment)
    assert moments[0].abs().max() > 0
    torch.testing.assert_close(moments[0], moments[1], atol=1e-7, rtol=1e-5)
