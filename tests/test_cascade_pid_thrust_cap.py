"""The sim controller caps a direct thrust command at 60000 PWM, as cflib's send_setpoint_manual does on
the drone, and the deploy script's thrust range matches the sim's."""

import ast
import os
import sys

import pytest
import torch

HERE = os.path.dirname(__file__)
PACKAGE = os.path.join(HERE, "..", "source", "CrazyPlayGround", "CrazyPlayGround")
sys.path.append(PACKAGE)  # import `controllers` alone: the CrazyPlayGround package needs Isaac Lab
from controllers import CascadePIDController, load_config  # noqa: E402

CFLIB_THRUST_MAX_PWM = 60000.0
HOVER_STATE = torch.tensor([[0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])  # pos, quat wxyz, vel, ang vel


@pytest.fixture
def controller():
    drone_config = load_config(os.path.join(PACKAGE, "controllers", "crazyflie.yaml"))
    return CascadePIDController.from_drone_config(drone_config, num_envs=1, dt=0.002)


def test_the_yaml_caps_the_thrust_setpoint_at_60000(controller):
    assert controller.thrust_max_cmd == CFLIB_THRUST_MAX_PWM


@pytest.mark.parametrize("command_level, target", [("body_rate", "target_body_rates"),
                                                   ("attitude", "target_attitude")])
def test_a_direct_thrust_command_is_capped(controller, command_level, target):
    for thrust_cmd_pwm, expected_pwm in ((65535.0, CFLIB_THRUST_MAX_PWM), (30000.0, 30000.0), (-5.0, 0.0)):
        thrust, _ = controller(HOVER_STATE, **{target: torch.zeros(1, 3)}, thrust_cmd=torch.tensor([[thrust_cmd_pwm]]),
                               command_level=command_level, body_rates_in_body_frame=True)
        assert thrust.item() == pytest.approx(expected_pwm * controller.thrust_cmd_scale)


def _class_attribute(path, class_name, attribute):
    for node in ast.walk(ast.parse(open(path).read())):
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for statement in node.body:
                if isinstance(statement, ast.Assign) and statement.targets[0].id == attribute:
                    return ast.literal_eval(statement.value)
    raise LookupError(f"{class_name}.{attribute} not in {path}")


def _module_constant(path, name):
    for statement in ast.parse(open(path).read()).body:
        if isinstance(statement, ast.Assign) and getattr(statement.targets[0], "id", None) == name:
            return ast.literal_eval(statement.value)
    raise LookupError(f"{name} not in {path}")


def test_exec_rate_thrust_range_matches_the_sim():
    """exec_rate.py maps the action over the range the policy was trained on."""
    sim = os.path.join(PACKAGE, "tasks", "direct", "hovering", "rate_hovering.py")
    deploy = os.path.join(HERE, "..", "execution", "single_drone_exec", "hover", "exec_rate.py")
    for sim_name, deploy_name in (("min_thrust_scale", "MIN_THRUST_SCALE"), ("max_thrust_scale", "MAX_THRUST_SCALE")):
        assert _module_constant(deploy, deploy_name) == _class_attribute(sim, "QuadcopterEnvCfg", sim_name)
