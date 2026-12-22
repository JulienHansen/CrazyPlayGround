"""Command history, latency slot and observation window of the envs (env_core), on the CPU."""

import os
import sys

import torch

sys.path.append(
    os.path.join(os.path.dirname(__file__), "..", "source", "CrazyPlayGround", "CrazyPlayGround", "tasks", "direct")
)
import env_core  # noqa: E402

N, A, FILL = 3, 2, -10.0


def cmd(t: int) -> torch.Tensor:
    """(N, A) a command that names its step and env: value t + env/10 + channel/100."""
    return t + torch.arange(N)[:, None] / 10 + torch.arange(A)[None, :] / 100


def history_after(steps: int, length: int) -> torch.Tensor:
    h = torch.full((N, length, A), FILL)
    for t in range(1, steps + 1):
        h = env_core.push_command(h, cmd(t))
    return h


def test_push_keeps_newest_last_and_drops_oldest():
    h = history_after(5, length=3)
    assert h.shape == (N, 3, A)
    for slot, t in enumerate((3, 4, 5)):  # oldest first
        torch.testing.assert_close(h[:, slot], cmd(t))


def test_empty_slots_keep_the_fill_until_pushed_out():
    h = history_after(1, length=3)
    assert torch.all(h[:, :2] == FILL)
    torch.testing.assert_close(h[:, 2], cmd(1))


def test_delayed_command_per_env():
    h = history_after(6, length=4)
    delay = torch.tensor([0, 2, 3])
    out = env_core.delayed_command(h, delay, torch.arange(N))
    for i, d in enumerate(delay.tolist()):
        torch.testing.assert_close(out[i], cmd(6 - d)[i])  # env i gets the command sent d steps ago


def test_newest_commands():
    h = history_after(6, length=4)
    two = env_core.newest_commands(h, 2)
    torch.testing.assert_close(two[:, 0], cmd(5))
    torch.testing.assert_close(two[:, 1], cmd(6))
    assert env_core.newest_commands(h, 0).shape == (N, 0, A)  # M = 0 adds nothing to the observation


def test_command_rate_sq():
    h = history_after(4, length=2)
    torch.testing.assert_close(env_core.command_rate_sq(h), (cmd(4) - cmd(3)).square().sum(1))


def test_buffer_length_covers_history_delay_and_rate():
    assert env_core.command_buffer_length(0, 0) == 2  # the rate term needs two commands
    assert env_core.command_buffer_length(5, 1) == 5  # the history
    assert env_core.command_buffer_length(1, 4) == 5  # slot L - 1 - d must exist for d = 4


def test_obs_window_shift_and_refill():
    K, D = 3, 2
    window = torch.zeros(N, K, D)
    fresh = torch.ones(N, dtype=torch.bool)
    frames = [torch.full((N, D), float(t)) + torch.arange(N)[:, None] for t in range(5)]

    window = env_core.push_obs_window(window, frames[0], fresh)
    fresh[:] = False
    torch.testing.assert_close(window, frames[0][:, None].expand(N, K, D))  # K copies of the first frame
    for t in (1, 2):
        window = env_core.push_obs_window(window, frames[t], fresh)
    torch.testing.assert_close(window, torch.stack([frames[0], frames[1], frames[2]], dim=1))  # oldest first

    fresh[1] = True  # env 1 was just reset: only it is refilled
    window = env_core.push_obs_window(window, frames[3], fresh)
    torch.testing.assert_close(window[1], frames[3][1].expand(K, D))
    for i in (0, 2):
        torch.testing.assert_close(window[i], torch.stack([frames[1][i], frames[2][i], frames[3][i]]))
