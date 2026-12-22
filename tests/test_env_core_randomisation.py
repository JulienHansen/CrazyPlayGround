"""Sim-to-real draws (noise, bias, wind, actuation, latency) and thrust maps of the envs (env_core).

Statistical checks use many samples and a fixed seed, so their tolerances are many standard errors wide.
"""

import os
import sys

import pytest
import torch

sys.path.append(
    os.path.join(os.path.dirname(__file__), "..", "source", "CrazyPlayGround", "CrazyPlayGround", "tasks", "direct")
)
import env_core  # noqa: E402


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


@pytest.mark.parametrize("rho", [0.0, 0.9])
def test_ar1_noise_unit_variance_and_correlation(rho):
    state = env_core.draw_noise_state(2000, 50, "cpu")  # full strength from the first step
    seq = [state]
    for _ in range(20):
        seq.append(env_core.ar1_step(seq[-1], rho))
    noise = torch.stack(seq)  # (21, 2000, 50), 2.1M samples
    assert abs(noise[0].std().item() - 1.0) < 0.01
    assert abs(noise[-1].std().item() - 1.0) < 0.01  # stationary: stays at unit variance
    # regression of n_t+1 on n_t: slope rho, residual std sqrt(1 - rho^2)
    rho_hat = ((noise[1:] * noise[:-1]).sum() / noise[:-1].square().sum()).item()
    assert abs(rho_hat - rho) < 0.005
    innovation = noise[1:] - rho * noise[:-1]
    assert abs(innovation.std().item() - (1.0 - rho * rho) ** 0.5) < 0.005


def test_bias_std():
    bias = env_core.draw_bias(20000, 6, 0.05, "cpu")
    assert bias.shape == (20000, 6)
    assert abs(bias.std().item() - 0.05) < 0.001
    assert not env_core.draw_bias(4, 6, 0.0, "cpu").any()  # std 0 = no bias


def test_wind_strength_in_range_direction_uniform_on_sphere():
    lo, hi = 0.01, 0.03
    wind = env_core.draw_wind(20000, (lo, hi), "cpu")
    strength = wind.norm(dim=1)
    assert ((strength >= lo - 1e-7) & (strength <= hi + 1e-7)).all()
    assert abs(strength.mean().item() - (lo + hi) / 2) < 1e-3  # uniform strength
    direction = wind / strength[:, None]
    assert direction.mean(0).abs().max() < 0.03  # no preferred direction
    assert abs(direction[:, 2].abs().mean().item() - 0.5) < 0.01  # E|z| = 1/2 on the sphere, so down and up too
    assert not env_core.draw_wind(4, (0.0, 0.0), "cpu").any()  # (0, 0) = no wind


def test_uniform_and_delay_draws():
    assert torch.all(env_core.draw_uniform(5, (1.0, 1.0), "cpu") == 1.0)  # (a, a) gives exactly a
    values = env_core.draw_uniform(10000, (0.8, 1.2), "cpu")
    assert values.min() >= 0.8 and values.max() <= 1.2 and abs(values.mean().item() - 1.0) < 0.005
    delay = env_core.draw_delay(10000, 1, 4, "cpu")
    assert set(delay.tolist()) == {1, 2, 3, 4}  # both ends included
    assert torch.all(env_core.draw_delay(10, 2, 2, "cpu") == 2)


def test_actuation_extra_makes_the_body_feel_scale_times_output():
    n = 5
    thrust = torch.zeros(n, 1, 3)
    thrust[:, 0, 2] = torch.rand(n)
    moment = torch.randn(n, 1, 3)
    k_t, k_tau = torch.empty(n).uniform_(0.8, 1.2), torch.empty(n).uniform_(0.8, 1.2)
    force, torque = env_core.actuation_extra(thrust, moment, k_t, k_tau)
    torch.testing.assert_close(thrust + force, k_t.view(-1, 1, 1) * thrust)
    torch.testing.assert_close(moment + torque, k_tau.view(-1, 1, 1) * moment)
    active = torch.tensor([1.0, 0.0, 1.0, 0.0, 1.0]).view(-1, 1, 1)  # held envs get nothing extra
    force, torque = env_core.actuation_extra(thrust, moment, k_t, k_tau, active)
    assert not force[1].any() and not torque[3].any()
    torch.testing.assert_close(thrust[0] + force[0], k_t[0] * thrust[0])


def test_thrust_maps():
    t_min, t_max = 0.15, 0.48
    a = torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0])
    torch.testing.assert_close(
        env_core.thrust_from_action_sym(a, t_min, t_max), t_min + (a + 1) / 2 * (t_max - t_min)
    )
    sym = env_core.thrust_from_action_sym(a, t_min, t_max)
    assert sym[0] == pytest.approx(t_min) and sym[-1] == pytest.approx(t_max)
    unit = env_core.thrust_from_action_unit(a, t_min, t_max)
    assert torch.all(unit[:3] == t_min)  # every a <= 0 is the minimum thrust
    assert unit[3] == pytest.approx((t_min + t_max) / 2) and unit[4] == pytest.approx(t_max)
