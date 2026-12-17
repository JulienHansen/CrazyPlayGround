"""Lighthouse measurement model: identity when ideal, delay by interpolation, AR(1) noise and per-reset bias."""

import dataclasses
import math
import os
import sys

import pytest
import torch

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "source", "CrazyPlayGround", "CrazyPlayGround"))
from sensors.lighthouse import LighthouseCfg, LighthouseMeasurement, _quat_exp, _quat_mul  # noqa: E402

DT = 0.02


def state(n, t=0.0, v=(0.3, -0.2, 0.1), w=(0.5, -1.0, 2.0)):
    """Constant velocity v from the origin and a constant body rate w from identity, at time t."""
    vel = torch.tensor(v).repeat(n, 1)
    rate = torch.tensor(w).repeat(n, 1)
    quat = _quat_exp(rate * t)
    return vel * t, vel, quat, rate


def zero_noise(**kw):
    z = (0.0, 0.0, 0.0)
    base = {f.name: z for f in dataclasses.fields(LighthouseCfg) if "noise" in f.name}
    base.update(obs_latency_range=(0.0, 0.0), policy_dt=DT)
    base.update(kw)
    return LighthouseCfg(**base)


def test_ideal_is_identity():
    m = LighthouseMeasurement(LighthouseCfg.ideal(DT), 5)
    m.reset()
    for k in range(4):
        true = state(5, k * DT)
        out = m(*true)
        for a, b in zip(out, true):
            assert torch.allclose(a, b, atol=1e-6)


@pytest.mark.parametrize("delay", [0.0, 0.0075, 0.02, 0.0311])
def test_fixed_delay_interpolates_between_policy_steps(delay):
    m = LighthouseMeasurement(zero_noise(obs_latency_range=(delay, delay)), 3)
    m.reset()
    for k in range(6):
        pos, vel, quat, rate = m(*state(3, k * DT))
    t = 5 * DT - delay
    p_true, _, q_true, _ = state(3, t)
    assert torch.allclose(pos, p_true, atol=1e-6)
    assert (q_true * quat).sum(-1).abs().min() > 1.0 - 1e-6


def test_reset_fills_history_with_the_first_state():
    m = LighthouseMeasurement(zero_noise(obs_latency_range=(0.03, 0.03)), 2)
    m.reset()
    pos, _, _, _ = m(*state(2, 1.0))
    assert torch.allclose(pos, state(2, 1.0)[0], atol=1e-6)


def test_partial_reset_leaves_other_bodies_alone():
    cfg = zero_noise(pos_noise_bias_std=(0.1, 0.1, 0.1))
    g = torch.Generator().manual_seed(0)
    m = LighthouseMeasurement(cfg, 4, generator=g)
    m.reset()
    before = m.bias.clone()
    m.reset(torch.tensor([1, 3]))
    assert torch.equal(m.bias[[0, 2]], before[[0, 2]])
    assert not torch.equal(m.bias[[1, 3]], before[[1, 3]])


def test_noise_std_and_correlation_match_the_cfg():
    std, rho = (0.01, 0.02, 0.005), (0.0, 0.5, 0.9)
    cfg = zero_noise(vel_noise_std=std, vel_noise_corr=rho)
    g = torch.Generator().manual_seed(1)
    n, steps = 4000, 60
    m = LighthouseMeasurement(cfg, n, generator=g)
    m.reset()
    true = state(n, 0.0, v=(0.0, 0.0, 0.0))
    e = torch.stack([m(*true)[1] for _ in range(steps)], 1)  # [n, steps, 3]
    assert torch.allclose(e.std((0, 1)), torch.tensor(std), rtol=0.05)
    lag1 = (e[:, 1:] * e[:, :-1]).mean((0, 1)) / (e * e).mean((0, 1))
    assert torch.allclose(lag1, torch.tensor(rho), atol=0.03)


def test_bias_is_constant_within_an_episode_and_spread_across_bodies():
    cfg = zero_noise(rate_noise_bias_std=(0.01, 0.0, 0.02))
    g = torch.Generator().manual_seed(2)
    m = LighthouseMeasurement(cfg, 5000, generator=g)
    m.reset()
    true = state(5000, 0.0, w=(0.0, 0.0, 0.0))
    a, b = m(*true)[3], m(*true)[3]
    assert torch.equal(a, b)
    assert torch.allclose(a.std(0), torch.tensor([0.01, 0.0, 0.02]), rtol=0.05, atol=1e-9)


def test_attitude_noise_is_a_body_rotation_of_the_given_size():
    cfg = zero_noise(att_noise_std=(0.0, 0.0, 0.05))
    g = torch.Generator().manual_seed(3)
    m = LighthouseMeasurement(cfg, 20000, generator=g)
    m.reset()
    _, _, q_true, _ = true = state(20000, 0.4)
    q = m(*true)[2]
    assert torch.allclose(q.norm(dim=-1), torch.ones(20000), atol=1e-6)
    conj = q_true * torch.tensor([1.0, -1.0, -1.0, -1.0])
    d = _quat_mul(conj, q)  # body-frame error rotation
    yaw_err = 2.0 * torch.atan2(d[:, 3], d[:, 0])
    assert abs(float(yaw_err.std()) - 0.05) < 0.003
    assert float(d[:, 1:3].abs().max()) < 1e-6


def test_inputs_are_not_modified_and_seed_reproduces():
    def run(seed):
        m = LighthouseMeasurement(LighthouseCfg(), 8, generator=torch.Generator().manual_seed(seed))
        m.reset()
        true = state(8, 0.1)
        copy = [x.clone() for x in true]
        out = [m(*true) for _ in range(3)][-1]
        assert all(torch.equal(a, b) for a, b in zip(true, copy))
        return out

    a, b, c = run(7), run(7), run(8)
    assert all(torch.equal(x, y) for x, y in zip(a, b))
    assert not torch.equal(a[0], c[0])


def test_default_delay_stays_in_its_range():
    cfg = zero_noise(obs_latency_range=LighthouseCfg().obs_latency_range)
    m = LighthouseMeasurement(cfg, 2000, generator=torch.Generator().manual_seed(4))
    m.reset()
    for k in range(4):
        pos = m(*state(2000, k * DT, v=(1.0, 0.0, 0.0)))[0]
    delay = 3 * DT - pos[:, 0]
    lo, hi = cfg.obs_latency_range
    assert float(delay.min()) >= lo - 1e-6 and float(delay.max()) <= hi + 1e-6
    assert float(delay.max() - delay.min()) > 0.8 * (hi - lo)


@pytest.mark.parametrize(
    "bad",
    [
        {"pos_noise_std": (-0.1, 0.0, 0.0)},
        {"att_noise_corr": (1.0, 0.0, 0.0)},
        {"obs_latency_range": (0.02, 0.01)},
        {"policy_dt": 0.0},
    ],
)
def test_bad_cfg_is_refused(bad):
    with pytest.raises(ValueError):
        LighthouseMeasurement(dataclasses.replace(LighthouseCfg(), **bad), 1)


def test_default_cfg_is_valid_and_small():
    cfg = LighthouseCfg()
    cfg.check()
    assert max(cfg.pos_noise_std) < 0.01 and max(cfg.obs_latency_range) < 0.05
    assert math.isclose(cfg.policy_dt, 0.02)
