"""The deploy scripts build the trajectory-tracking observation as TrackingEnv does.

The drone reports (w, x, y, z) (cflib's stateEstimate.q*); the sim works in (x, y, z, w). The deploy
side is computed from the wxyz quaternion, the sim side from the controller maths in xyzw, which
follows Isaac Lab 3; both are checked against a rotation built by hand.
"""

import os
import sys

import torch

HERE = os.path.dirname(__file__)
sys.path.append(os.path.join(HERE, "..", "execution", "single_drone_exec"))
sys.path.append(os.path.join(HERE, "..", "source", "CrazyPlayGround", "CrazyPlayGround"))
from common import tracking  # noqa: E402
from common.utils import quat_to_rotmat_flat  # noqa: E402
from controllers.utils.math_utils import matrix_from_quat, quat_apply_inverse  # noqa: E402
from utils import PITCH, ROLL, YAW, quat_wxyz, quat_xyzw, rot_xyz  # noqa: E402

R = rot_xyz(ROLL, PITCH, YAW)
Q_WXYZ = quat_wxyz(ROLL, PITCH, YAW)
Q_XYZW = quat_xyzw(ROLL, PITCH, YAW)


def test_deploy_rotmat_is_the_sim_rotmat_row_major():
    deploy = quat_to_rotmat_flat(Q_WXYZ)
    torch.testing.assert_close(deploy, R.reshape(9), atol=1e-6, rtol=0)
    torch.testing.assert_close(deploy, matrix_from_quat(Q_XYZW).reshape(9), atol=1e-6, rtol=0)


def test_deploy_rotmat_does_not_need_a_unit_quaternion():
    torch.testing.assert_close(quat_to_rotmat_flat(2.0 * Q_WXYZ), R.reshape(9), atol=1e-6, rtol=0)


def test_tracking_frame_layout():
    """27 values: rpos_1..F (body frame) | lin_vel_b | ang_vel_b | rot_mat, as TrackingEnv._get_observations."""
    f = tracking.FUTURE_STEPS
    pos_w = torch.tensor([0.2, -0.4, 1.1])
    vel_w = torch.tensor([0.5, 0.1, -0.2])
    ang_vel_b = torch.tensor([0.3, -0.6, 0.9])
    waypoints_w = pos_w + torch.arange(3 * f, dtype=torch.float32).reshape(f, 3) / 10 - 0.5
    obs = tracking.build_observation(pos_w, vel_w, ang_vel_b, Q_WXYZ, waypoints_w)

    expected = torch.cat([quat_apply_inverse(Q_XYZW.expand(f, 4), waypoints_w - pos_w).reshape(-1),
                          quat_apply_inverse(Q_XYZW, vel_w), ang_vel_b, R.reshape(9)])
    assert obs.shape == (tracking.OBS_STEP_DIM,) == (27,) and len(tracking.OBS_FIELDS) == 27
    torch.testing.assert_close(obs, expected, atol=1e-6, rtol=0)
    assert tracking.OBS_FIELDS[-9:] == [f"obs_rotmat_{i}" for i in range(9)]
