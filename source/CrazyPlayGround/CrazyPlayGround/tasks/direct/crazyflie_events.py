"""Isaac Lab events shared by the Crazyflie envs.

``set_total_mass`` (startup) sets the PhysX mass of every Crazyflie to ``drone.mass`` of
``crazyflie.yaml``. Without it the yaml mass only drives the controller and PhysX flies the USD mass.

The Crazyflie USD is not in this repo (``isaaclab_assets.CRAZYFLIE_CFG``, downloaded by Isaac Lab),
so the mass is changed at runtime here instead of in the USD. ``spawn.mass_props`` can't do it:
``@apply_nested`` would give each of the 5 bodies the full mass.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.utils import configclass

from CrazyPlayGround.controllers import load_config

if TYPE_CHECKING:
    from isaaclab.envs import DirectMARLEnv, DirectRLEnv

logger = logging.getLogger(__name__)


def set_total_mass(
    env: DirectRLEnv | DirectMARLEnv,
    env_ids: torch.Tensor | None,
    mass: float | None = None,
) -> None:
    """Scale every articulation in the scene (all Crazyflies) to a total mass.

    Body masses and inertias are multiplied by ``mass / Σ masses``, keeping the USD mass distribution.

    Args:
        env: The environment.
        env_ids: Envs to update; None updates all.
        mass: Total mass [kg]; None reads ``drone.mass`` from ``env.cfg.drone_config_path``.
    """
    if mass is None:
        mass = load_config(env.cfg.drone_config_path).physics.mass
    for name, asset in env.scene.articulations.items():
        ids = torch.arange(env.scene.num_envs, device=asset.device) if env_ids is None else env_ids.to(asset.device)
        masses = asset.data.body_mass.torch[ids]        # (len(ids), num_bodies) [kg]
        inertias = asset.data.body_inertia.torch[ids]   # (len(ids), num_bodies, 9) [kg·m²]
        usd_total = masses.sum(dim=1, keepdim=True)     # (len(ids), 1)
        ratio = mass / usd_total
        asset.set_masses_index(masses=masses * ratio, env_ids=ids)
        asset.set_inertias_index(inertias=inertias * ratio.unsqueeze(-1), env_ids=ids)
        logger.info(
            "set_total_mass: %s total mass %.5f kg (USD) -> %.5f kg (%d envs)",
            name, usd_total.mean().item(), mass, len(ids),
        )


@configclass
class CrazyflieEventCfg:
    """Events of every Crazyflie env: ``events: CrazyflieEventCfg = CrazyflieEventCfg()`` in the env cfg."""

    set_total_mass = EventTerm(func=set_total_mass, mode="startup")
