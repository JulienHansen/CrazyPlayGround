"""Episode means logged by the envs at reset (env_core.episode_log_means)."""

import math
import os
import sys

import torch

sys.path.append(
    os.path.join(os.path.dirname(__file__), "..", "source", "CrazyPlayGround", "CrazyPlayGround", "tasks", "direct")
)
import env_core  # noqa: E402

T = 100  # episode counter of a full episode


def means(metrics, died, timed_out, length, **kw):
    n = len(died)
    return env_core.episode_log_means(
        metrics,
        torch.tensor(died),
        torch.tensor(timed_out),
        torch.tensor(length),
        torch.full((n,), T),
        **kw,
    )


def test_only_full_timed_out_episodes_are_averaged():
    metrics = {"err": torch.tensor([1.0, 2.0, 30.0, 40.0])}
    out = means(
        metrics,
        died=[False, False, True, False],  # env 2 crashed
        timed_out=[True, True, False, True],
        length=[T, T, 10, 60],  # env 3 started late (randomised first reset): partial
    )
    assert out["Metrics/crash_rate"].item() == 0.25  # crashes count here, not in the means
    assert out["Metrics/err"].item() == 1.5


def test_no_full_episode_logs_no_mean():
    out = means({"err": torch.tensor([1.0, 2.0])}, died=[True, False], timed_out=[False, True], length=[5, 40])
    assert out.keys() == {"Metrics/crash_rate"}  # a NaN mean would poison skrl's write-interval mean


def test_nan_values_skipped_only_on_request():
    # e.g. a settling time never reached in one episode
    metrics = {"settle": torch.tensor([1.0, math.nan, 3.0])}
    full = dict(died=[False] * 3, timed_out=[True] * 3, length=[T] * 3)
    assert means(metrics, **full, skip_nan=True)["Metrics/settle"].item() == 2.0
    assert "Metrics/settle" not in means(metrics, **full)
    all_nan = {"settle": torch.full((3,), math.nan)}
    assert "Metrics/settle" not in means(all_nan, **full, skip_nan=True)


def test_keys_select_metrics_and_values_are_one_element_tensors():
    metrics = {"a": torch.tensor([1.0]), "b": torch.tensor([2.0])}
    out = means(metrics, died=[False], timed_out=[True], length=[T], keys=("b",))
    assert out.keys() == {"Metrics/crash_rate", "Metrics/b"}
    for key, value in out.items():  # skrl logs only one-element tensors and silently drops floats
        assert isinstance(value, torch.Tensor) and value.numel() == 1, key
