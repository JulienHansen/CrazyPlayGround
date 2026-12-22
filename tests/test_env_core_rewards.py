"""Distance-reward shapes and the distance-length curriculum of the envs (env_core)."""

import math
import os
import sys

import pytest
import torch

sys.path.append(
    os.path.join(os.path.dirname(__file__), "..", "source", "CrazyPlayGround", "CrazyPlayGround", "tasks", "direct")
)
import env_core  # noqa: E402

D = torch.linspace(0.0, 1.0, 21)  # up to 5 L: further out, 1 - tanh rounds to 0 in float32
L = 0.2  # not a default, so a hard-coded length would fail


@pytest.mark.parametrize(
    "shape, scales, expected",
    [
        ("tanh", (1.0,), lambda d: 1 - torch.tanh(d / L)),
        ("exp", (1.0,), lambda d: torch.exp(-d / L)),
        ("multiexp", (1.0, 0.5, 0.1), lambda d: torch.stack([torch.exp(-d / (L * s)) for s in (1.0, 0.5, 0.1)]).mean(0)),
    ],
    ids=["tanh", "exp", "multiexp"],
)
def test_shapes(shape, scales, expected):
    r = env_core.distance_reward(D, shape, L, scales)
    torch.testing.assert_close(r, expected(D))
    assert r[0] == pytest.approx(1.0)  # every shape is 1 at the goal: the term's weight keeps its meaning
    assert torch.all(r[1:] < r[:-1])  # and decreases with distance
    assert torch.all((r >= 0) & (r <= 1))


def test_single_scale_multiexp_is_exp_and_scales_may_be_a_tensor():
    torch.testing.assert_close(env_core.distance_reward(D, "multiexp", L, (1.0,)), torch.exp(-D / L))
    torch.testing.assert_close(
        env_core.distance_reward(D, "multiexp", L, torch.tensor([1.0, 0.1])),
        env_core.distance_reward(D, "multiexp", L, (1.0, 0.1)),
    )


def test_curriculum_off():
    assert env_core.curriculum_progress(50, 0.0, 200) is None
    assert env_core.curriculum_progress(50, 0.5, 0) is None
    assert env_core.curriculum_length(0.8, 0.05, None) == 0.8


def test_curriculum_decays_geometrically_then_holds():
    l0, lmin = 0.8, 0.05
    steps = 100  # ratio 0.5 of 200 total steps
    for counter, progress, length in [
        (0, 0.0, l0),
        (50, 0.5, math.sqrt(l0 * lmin)),  # geometric midpoint
        (100, 1.0, lmin),
        (300, 1.0, lmin),  # stays at the minimum
    ]:
        p = env_core.curriculum_progress(counter, 0.5, 2 * steps)
        assert p == pytest.approx(progress)
        assert env_core.curriculum_length(l0, lmin, p) == pytest.approx(length)
