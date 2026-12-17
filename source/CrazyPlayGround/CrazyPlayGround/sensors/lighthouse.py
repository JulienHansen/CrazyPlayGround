"""State measurement of a Crazyflie flown with Lighthouse positioning, as the host-side policy receives it.

The policy of a deployed Crazyflie reads the onboard state estimate (position and velocity in the world frame,
attitude quaternion) and the gyro over the radio. Compared with the true state, what it reads is

    m_t = x(t - d_t) + std * n_t + b,     n_t = rho * n_{t-1} + sqrt(1 - rho^2) * eps_t,    eps_t ~ N(0, 1)

per channel, with the delay d_t ~ U(obs_latency_range) drawn at every step (linear interpolation between the two
stored policy steps that bracket t - d_t; normalised linear interpolation for the quaternion), an AR(1) noise of
unit stationary variance and lag-one correlation ``rho`` per policy step, and a constant bias b ~ N(0, bias_std^2)
drawn per channel at every reset. The attitude noise and bias are a small rotation vector [rad] in the body frame,
applied as q_m = q (x) exp(delta / 2). Rows are independent bodies: flatten (env, agent) into one batch dimension.

The low-level controller keeps the true state; only the policy observation goes through this model.

Default values: Crazyflie 2.1 with Lighthouse V2 positioning and the stock Kalman estimator, measured on the 100 Hz
logs of three pursuit flights (a fourth flight held out). The noise correlations are per step of the default
``policy_dt``, 20 ms; a task at another policy rate sets ``policy_dt`` and the correlations of its own step (the
100 Hz pursuit-evasion task: 10 ms). Delay: onboard sample time to policy use, from the
firmware and host timestamps of the radio logs (median 12 ms). Noise: residual of a centred cubic Savitzky-Golay
smoother (0.21 s; 0.07 s for the gyro) in flight; this captures the fast estimator noise only, not a slow error
of the Lighthouse fix. Bias: spread between flights of the on-ground mean before take-off (true velocity and body
rates zero), for the channels where the ground gives a reference; x, y and yaw biases are not observable that way
and default to zero. Held-out flight: noise std within -32 % / +44 % of these values per channel.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields

import torch

Vec3 = tuple[float, float, float]


@dataclass
class LighthouseCfg:
    """Measurement model parameters; SI units, rad for angles. ``*_noise_corr`` is per policy step."""

    policy_dt: float = 0.02  # policy step [s]; the correlations and the delay buffer are per step

    pos_noise_std: Vec3 = (0.0014, 0.0010, 0.0009)  # m
    pos_noise_corr: Vec3 = (0.13, 0.09, 0.15)
    pos_noise_bias_std: Vec3 = (0.0, 0.0, 0.0006)  # m; x, y not measured

    vel_noise_std: Vec3 = (0.0063, 0.0055, 0.0051)  # m/s, world frame
    vel_noise_corr: Vec3 = (0.12, 0.12, 0.17)
    vel_noise_bias_std: Vec3 = (0.0003, 0.0008, 0.0002)  # m/s

    att_noise_std: Vec3 = (0.0055, 0.0043, 0.0021)  # rad, body-frame rotation vector
    att_noise_corr: Vec3 = (0.53, 0.50, 0.14)
    att_noise_bias_std: Vec3 = (0.0051, 0.0051, 0.0)  # rad; yaw not measured

    rate_noise_std: Vec3 = (0.018, 0.020, 0.0075)  # rad/s, body frame
    rate_noise_corr: Vec3 = (0.0, 0.0, 0.0)
    rate_noise_bias_std: Vec3 = (0.00019, 0.00016, 0.00007)  # rad/s

    obs_latency_range: tuple[float, float] = (0.0075, 0.0178)  # s, drawn at every step

    def check(self) -> None:
        """Raise ValueError on a parameter outside its domain."""
        if not self.policy_dt > 0.0:
            raise ValueError(f"policy_dt must be > 0, got {self.policy_dt}")
        for f in fields(self):
            v = getattr(self, f.name)
            if f.name.endswith(("_std", "_bias_std")):
                if len(v) != 3 or any(x < 0.0 for x in v):
                    raise ValueError(f"{f.name} must be three values >= 0, got {v}")
            if f.name.endswith("_corr") and (len(v) != 3 or any(not 0.0 <= x < 1.0 for x in v)):
                raise ValueError(f"{f.name} must be three values in [0, 1), got {v}")
        lo, hi = self.obs_latency_range
        if not 0.0 <= lo <= hi:
            raise ValueError(f"obs_latency_range must satisfy 0 <= min <= max, got {self.obs_latency_range}")

    @classmethod
    def ideal(cls, policy_dt: float = 0.02) -> LighthouseCfg:
        """No delay, no noise, no bias: the measurement is the true state."""
        z = (0.0, 0.0, 0.0)
        return cls(policy_dt, z, z, z, z, z, z, z, z, z, z, z, z, (0.0, 0.0))


_GROUPS = ("pos", "vel", "att", "rate")


def _quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        dim=-1,
    )


def _quat_exp(rotvec: torch.Tensor) -> torch.Tensor:
    """Unit quaternion (w, x, y, z) of a rotation vector [rad]."""
    angle = rotvec.norm(dim=-1, keepdim=True)
    half = 0.5 * angle
    scale = torch.where(angle > 1e-9, torch.sin(half) / angle.clamp_min(1e-9), 0.5 - angle * angle / 48.0)
    return torch.cat((torch.cos(half), rotvec * scale), dim=-1)


class LighthouseMeasurement:
    """Batched delay, AR(1) noise and per-reset bias on (position, velocity, quaternion wxyz, body rates).

    Args:
        cfg: model parameters.
        num_bodies: rows of every input, e.g. num_envs * num_agents.
        device: torch device of the inputs.
        generator: random generator, for reproducible draws.
    """

    def __init__(
        self, cfg: LighthouseCfg, num_bodies: int, device: str | torch.device = "cpu", generator: torch.Generator | None = None
    ):
        cfg.check()
        self.cfg, self.n, self.device, self.gen = cfg, num_bodies, torch.device(device), generator
        t = lambda name: torch.tensor([getattr(cfg, f"{g}_{name}") for g in _GROUPS], device=self.device).reshape(12)  # noqa: E731
        self.std, self.rho, self.bias_std = t("noise_std"), t("noise_corr"), t("noise_bias_std")
        self.innov = torch.sqrt(1.0 - self.rho * self.rho)
        self.lat_lo, self.lat_hi = (x / cfg.policy_dt for x in cfg.obs_latency_range)  # in policy steps
        self.depth = int(math.floor(self.lat_hi)) + 2  # stored steps: the newest and every step a delay can reach
        self.hist = torch.zeros(num_bodies, self.depth, 13, device=self.device)  # oldest first: pos, vel, quat, rate
        self.noise = torch.zeros(num_bodies, 12, device=self.device)
        self.bias = torch.zeros(num_bodies, 12, device=self.device)
        self.fresh = torch.ones(num_bodies, dtype=torch.bool, device=self.device)

    def _randn(self, *shape: int) -> torch.Tensor:
        return torch.randn(*shape, device=self.device, generator=self.gen)

    def reset(self, ids: torch.Tensor | None = None) -> None:
        """New bias and stationary noise state for ``ids`` (all if None); their next true state fills the delay history."""
        ids = torch.arange(self.n, device=self.device) if ids is None else ids.to(self.device)
        k = ids.numel()
        self.noise[ids] = self._randn(k, 12)
        self.bias[ids] = self.bias_std * self._randn(k, 12)
        self.fresh[ids] = True

    def __call__(
        self, pos_w: torch.Tensor, vel_w: torch.Tensor, quat_wxyz: torch.Tensor, ang_vel_b: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Measure the state at this policy step; call once per step, after reset of new episodes.

        Args:
            pos_w: (num_bodies, 3) position, world frame, m.
            vel_w: (num_bodies, 3) velocity, world frame, m/s.
            quat_wxyz: (num_bodies, 4) unit quaternion, body to world.
            ang_vel_b: (num_bodies, 3) body rates, body frame, rad/s.

        Returns:
            The measured (pos_w, vel_w, quat_wxyz, ang_vel_b), same shapes, new tensors.
        """
        true = torch.cat((pos_w, vel_w, quat_wxyz, ang_vel_b), dim=-1).to(self.device)
        shifted = torch.cat((self.hist[:, 1:], true.unsqueeze(1)), dim=1)
        self.hist = torch.where(self.fresh[:, None, None], true.unsqueeze(1).expand_as(shifted), shifted)
        self.fresh.zero_()

        u = torch.rand(self.n, device=self.device, generator=self.gen)
        lag = self.lat_lo + (self.lat_hi - self.lat_lo) * u  # in steps
        k = torch.floor(lag).long()
        frac = (lag - k).unsqueeze(-1)
        rows = torch.arange(self.n, device=self.device)
        newer = self.hist[rows, self.depth - 1 - k]
        older = self.hist[rows, self.depth - 2 - k]
        x = (1.0 - frac) * newer + frac * older
        q_new, q_old = newer[:, 6:10], older[:, 6:10]
        q_old = torch.where((q_new * q_old).sum(-1, keepdim=True) < 0.0, -q_old, q_old)
        q = (1.0 - frac) * q_new + frac * q_old
        q = q / q.norm(dim=-1, keepdim=True)

        self.noise = self.rho * self.noise + self.innov * self._randn(self.n, 12)
        e = self.std * self.noise + self.bias
        pos = x[:, 0:3] + e[:, 0:3]
        vel = x[:, 3:6] + e[:, 3:6]
        quat = _quat_mul(q, _quat_exp(e[:, 6:9]))
        rate = x[:, 10:13] + e[:, 9:12]
        return pos, vel, quat / quat.norm(dim=-1, keepdim=True), rate
