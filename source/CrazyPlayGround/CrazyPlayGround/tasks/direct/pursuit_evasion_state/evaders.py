"""Scripted evaders of the state-based pursuit-evasion task: world-frame velocity setpoints, pure torch.

Each episode draws one family per env:

* ``fixed``: holds its spawn point;
* ``line``: constant velocity, reflected off a box kept ``wall_margin`` inside the arena;
* ``circle``: horizontal circle at constant speed around a centre drawn so the circle fits in the box;
* ``lemniscate``: figure eight (Gerono) in the horizontal plane, at its spawn altitude.

On top of any family, a *dodge* (in ``dodge_share`` of the episodes) jumps sideways when the pursuer comes within
a trigger distance drawn per episode: for a drawn duration the setpoint is a velocity perpendicular to the line of
sight (horizontal or vertical side, drawn per dodge). A dodge starts only along a direction with room for it inside the
arena: speed x (duration + ``dodge_stop_time``), the last term covering the velocity loop's overshoot. The drawn side
towards the box centre is tried first, then its opposite, then the other side's two directions; with no room, no dodge.
Outside the box, the pull back in (``return_gain``) replaces the setpoint on the axes that are out and ends any dodge.
Every setpoint is capped at ``max_speed`` (what the drone tracks); a position error term pulls the drone back onto its
path.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

FAMILIES = ("fixed", "line", "circle", "lemniscate")


@dataclass
class ScriptedEvaderCfg:
    family_weights: tuple[float, float, float, float] = (0.15, 0.3, 0.3, 0.25)
    """Probability of ``fixed``, ``line``, ``circle``, ``lemniscate``."""
    speed_range: tuple[float, float] = (0.3, 1.0)
    """Path speed [m/s] of line, circle and lemniscate."""
    circle_radius_range: tuple[float, float] = (0.3, 0.7)
    """Circle radius and lemniscate half-width [m]."""
    wall_margin: float = 0.3
    """Distance [m] from the arena walls at which a path turns back."""
    max_speed: float = 1.5
    """Cap on the speed setpoint [m/s]."""
    track_gain: float = 1.0
    """Gain [1/s] of the pull back onto the path."""
    dodge_share: float = 0.0
    """Fraction of episodes with dodges."""
    dodge_trigger_range: tuple[float, float] = (0.4, 0.6)
    """Pursuer distance [m] that triggers a dodge, drawn per episode."""
    dodge_speed_range: tuple[float, float] = (1.0, 1.5)
    """Dodge speed [m/s], drawn per dodge."""
    dodge_duration_range: tuple[float, float] = (0.2, 0.4)
    """Dodge duration [s], drawn per dodge."""
    dodge_vertical_share: float = 0.3
    """Fraction of dodges along the vertical side instead of the horizontal one."""
    dodge_stop_time: float = 1.0
    """Overshoot of the velocity loop after a dodge, as a time [s] at the dodge speed."""
    return_gain: float = 3.0
    """Gain [1/s] of the pull back into the box on the axes where the evader is out of it."""

    def check(self) -> None:
        """Raise ValueError on values that cannot work."""
        checks = [
            (len(self.family_weights) == 4 and min(self.family_weights) >= 0 and sum(self.family_weights) > 0,
             f"family_weights must be 4 non-negative values with a positive sum, got {self.family_weights}"),
            (0.0 <= self.speed_range[0] <= self.speed_range[1], f"bad speed_range {self.speed_range}"),
            (0.0 < self.circle_radius_range[0] <= self.circle_radius_range[1],
             f"bad circle_radius_range {self.circle_radius_range}"),
            (self.max_speed > 0.0, f"max_speed must be > 0, got {self.max_speed}"),
            (0.0 <= self.dodge_share <= 1.0, f"dodge_share must be in [0, 1], got {self.dodge_share}"),
            (0.0 < self.dodge_trigger_range[0] <= self.dodge_trigger_range[1],
             f"bad dodge_trigger_range {self.dodge_trigger_range}"),
            (0.0 < self.dodge_speed_range[0] <= self.dodge_speed_range[1] <= self.max_speed,
             f"dodge_speed_range must lie in (0, max_speed={self.max_speed}], got {self.dodge_speed_range}"),
            (0.0 < self.dodge_duration_range[0] <= self.dodge_duration_range[1],
             f"bad dodge_duration_range {self.dodge_duration_range}"),
            (self.dodge_stop_time >= 0.0, f"dodge_stop_time must be >= 0, got {self.dodge_stop_time}"),
            (self.return_gain > 0.0, f"return_gain must be > 0, got {self.return_gain}"),
        ]
        for ok, msg in checks:
            if not ok:
                raise ValueError(msg)


def _uniform(lo_hi: tuple[float, float], n: int, device: torch.device) -> torch.Tensor:
    return torch.empty(n, device=device).uniform_(lo_hi[0], lo_hi[1])


class ScriptedEvaders:
    """Velocity setpoints of ``num_envs`` scripted evaders inside the box ``[lo, hi]`` (env frame, m)."""

    def __init__(self, cfg: ScriptedEvaderCfg, num_envs: int, lo: torch.Tensor, hi: torch.Tensor, dt: float,
                 device: torch.device):
        cfg.check()
        self.cfg, self.n, self.dt, self.device = cfg, num_envs, dt, device
        self.arena_lo, self.arena_hi = lo.to(device), hi.to(device)
        self.lo = lo.to(device) + cfg.wall_margin
        self.hi = hi.to(device) - cfg.wall_margin
        if bool((self.lo >= self.hi).any()):
            raise ValueError(f"wall_margin {cfg.wall_margin} leaves no room in the arena {lo.tolist()}..{hi.tolist()}")
        n = num_envs
        self.family = torch.zeros(n, dtype=torch.long, device=device)
        self.anchor = torch.zeros(n, 3, device=device)
        self.velocity = torch.zeros(n, 3, device=device)
        self.speed = torch.zeros(n, device=device)
        self.radius = torch.zeros(n, device=device)
        self.phase = torch.zeros(n, device=device)
        self.turn = torch.ones(n, device=device)
        self.dodging_episode = torch.zeros(n, dtype=torch.bool, device=device)
        self.trigger = torch.zeros(n, device=device)
        self.dodge_left = torch.zeros(n, device=device)
        self.dodge_vel = torch.zeros(n, 3, device=device)
        self._weights = torch.tensor(cfg.family_weights, device=device, dtype=torch.float32)

    def reset(self, env_ids: torch.Tensor, start: torch.Tensor) -> None:
        """Draw the family and path of ``env_ids`` starting at ``start`` [len, 3] (env frame)."""
        k, dev, cfg = len(env_ids), self.device, self.cfg
        self.family[env_ids] = torch.multinomial(self._weights, k, replacement=True)
        self.speed[env_ids] = _uniform(cfg.speed_range, k, dev)
        radius = _uniform(cfg.circle_radius_range, k, dev)
        room = 0.5 * (self.hi[:2] - self.lo[:2]).min()
        radius = torch.minimum(radius, torch.full_like(radius, float(room) * 0.95))
        self.radius[env_ids] = radius
        heading = 2 * math.pi * torch.rand(k, device=dev)
        climb = torch.empty(k, device=dev).uniform_(-0.2, 0.2)
        direction = torch.stack([torch.cos(heading), torch.sin(heading), climb], dim=-1)
        self.velocity[env_ids] = direction / direction.norm(dim=-1, keepdim=True) * self.speed[env_ids, None]
        self.phase[env_ids] = 0.0
        self.turn[env_ids] = torch.where(torch.rand(k, device=dev) < 0.5, -1.0, 1.0)
        # circle and lemniscate: centre placed so the whole path fits in the box
        centre = start.clone()
        centre[:, :2] = torch.maximum(torch.minimum(centre[:, :2], self.hi[:2] - radius[:, None]),
                                      self.lo[:2] + radius[:, None])
        centre[:, 2] = start[:, 2].clamp(float(self.lo[2]), float(self.hi[2]))
        self.anchor[env_ids] = torch.where((self.family[env_ids] == 0).unsqueeze(-1), start, centre)
        self.dodging_episode[env_ids] = torch.rand(k, device=dev) < cfg.dodge_share
        self.trigger[env_ids] = _uniform(cfg.dodge_trigger_range, k, dev)
        self.dodge_left[env_ids] = 0.0
        self.dodge_vel[env_ids] = 0.0

    def _path(self, pos: torch.Tensor) -> torch.Tensor:
        """Path velocity setpoint [n, 3] of each family, before the dodge and the cap."""
        cfg, f = self.cfg, self.family
        gain = cfg.track_gain
        hold = gain * (self.anchor - pos)
        # line: reflect the velocity component that points out of the box
        out_lo, out_hi = pos < self.lo, pos > self.hi
        v = self.velocity
        v = torch.where(out_lo, v.abs(), torch.where(out_hi, -v.abs(), v))
        self.velocity = torch.where((f == 1).unsqueeze(-1), v, self.velocity)
        line = self.velocity
        # circle and lemniscate advance their phase by path speed / radius
        omega = self.speed / self.radius.clamp_min(1e-3)
        self.phase = self.phase + self.turn * omega * self.dt
        c, s = torch.cos(self.phase), torch.sin(self.phase)
        r = self.radius
        circle_p = self.anchor + torch.stack([r * c, r * s, torch.zeros_like(r)], dim=-1)
        circle_v = torch.stack([-r * s, r * c, torch.zeros_like(r)], dim=-1) * (self.turn * omega).unsqueeze(-1)
        lem_p = self.anchor + torch.stack([r * s, r * s * c, torch.zeros_like(r)], dim=-1)
        lem_v = torch.stack([r * c, r * (c * c - s * s), torch.zeros_like(r)], dim=-1) * (self.turn * omega).unsqueeze(-1)
        circle = circle_v + gain * (circle_p - pos)
        lemniscate = lem_v + gain * (lem_p - pos)
        out = torch.where((f == 0).unsqueeze(-1), hold, line)
        out = torch.where((f == 2).unsqueeze(-1), circle, out)
        return torch.where((f == 3).unsqueeze(-1), lemniscate, out)

    def step(self, pos: torch.Tensor, pursuer_pos: torch.Tensor) -> torch.Tensor:
        """Velocity setpoint [n, 3] (world axes) for evaders at ``pos`` chased by ``pursuer_pos`` (env frame)."""
        cfg, dev, n = self.cfg, self.device, self.n
        setpoint = self._path(pos)
        los = pos - pursuer_pos
        dist = los.norm(dim=-1)
        start = self.dodging_episode & (self.dodge_left <= 0.0) & (dist < self.trigger)
        # sides: horizontal perpendicular to the line of sight (zero when the pursuer is straight above or below), vertical
        los_h = los.clone()
        los_h[:, 2] = 0.0
        side_h = torch.stack([-los_h[:, 1], los_h[:, 0], torch.zeros(n, device=dev)], dim=-1)
        side_h = side_h / side_h.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        side_v = torch.zeros(n, 3, device=dev)
        side_v[:, 2] = 1.0
        vertical = (torch.rand(n, device=dev) < cfg.dodge_vertical_share).unsqueeze(-1)
        first = torch.where(vertical, side_v, side_h)
        other = torch.where(vertical, side_h, side_v)
        centre = 0.5 * (self.lo + self.hi)
        sign_first = self._towards(centre - pos, first)
        sign_other = self._towards(centre - pos, other)
        candidates = torch.stack([first * sign_first, -first * sign_first, other * sign_other, -other * sign_other], 1)
        speed = _uniform(cfg.dodge_speed_range, n, dev)
        duration = _uniform(cfg.dodge_duration_range, n, dev)
        need = speed * (duration + cfg.dodge_stop_time)
        fits = (self._room(pos.unsqueeze(1), candidates) >= need.unsqueeze(1)) & (candidates.norm(dim=-1) > 0.5)
        choice = fits.int().argmax(dim=1)
        direction = candidates[torch.arange(n, device=dev), choice]
        start = start & fits.any(dim=1)
        self.dodge_vel = torch.where(start.unsqueeze(-1), direction * speed.unsqueeze(-1), self.dodge_vel)
        self.dodge_left = torch.where(start, duration, self.dodge_left - self.dt)
        below, above = pos < self.lo, pos > self.hi
        outside = (below | above).any(dim=-1)
        self.dodge_left = torch.where(outside, torch.zeros_like(self.dodge_left), self.dodge_left)
        dodging = (self.dodge_left > 0.0).unsqueeze(-1)
        setpoint = torch.where(dodging, self.dodge_vel, setpoint)
        back = cfg.return_gain * (torch.maximum(torch.minimum(pos, self.hi), self.lo) - pos)
        setpoint = torch.where(below | above, back, setpoint)
        speed_now = setpoint.norm(dim=-1, keepdim=True)
        return setpoint * (cfg.max_speed / speed_now.clamp_min(cfg.max_speed))

    def _towards(self, to_centre: torch.Tensor, side: torch.Tensor) -> torch.Tensor:
        """Sign [n, 1] that turns ``side`` towards the box centre (random when ``side`` is orthogonal to it)."""
        sign = torch.sign((to_centre * side).sum(-1, keepdim=True))
        coin = torch.where(torch.rand_like(sign) < 0.5, -1.0, 1.0)
        return torch.where(sign == 0, coin, sign)

    def _room(self, pos: torch.Tensor, direction: torch.Tensor) -> torch.Tensor:
        """Distance [m] from ``pos`` to the arena boundary along unit ``direction`` (0 when out of the arena)."""
        up = (self.arena_hi - pos) / direction.clamp_min(1e-6)
        down = (pos - self.arena_lo) / (-direction).clamp_min(1e-6)
        room = torch.where(direction > 1e-6, up, torch.where(direction < -1e-6, down, torch.full_like(up, math.inf)))
        return room.min(dim=-1).values.clamp_min(0.0)
