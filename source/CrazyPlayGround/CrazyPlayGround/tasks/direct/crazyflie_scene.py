"""Scenes of the Crazyflie envs.

Isaac Lab 3 builds and clones the assets declared on ``cfg.scene`` before ``_setup_scene`` runs, so
the envs only fetch them there (``self.scene["robot"]``).
"""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim.spawners.from_files import GroundPlaneCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab_isaacsim.sim.spawners.materials import PhysxRigidBodyMaterialCfg

from isaaclab_assets import CRAZYFLIE_CFG  # isort: skip


def crazyflie(name: str = "Robot") -> ArticulationCfg:
    """A Crazyflie at ``/World/envs/env_<i>/<name>`` in every env."""
    return CRAZYFLIE_CFG.replace(prim_path=f"{{ENV_REGEX_NS}}/{name}")


def dome_light() -> AssetBaseCfg:
    return AssetBaseCfg(
        prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
    )


def ground_plane() -> AssetBaseCfg:
    """The default ground plane, shared by every env."""
    return AssetBaseCfg(prim_path="/World/ground", spawn=GroundPlaneCfg())


@configclass
class CrazyflieSceneCfg(InteractiveSceneCfg):
    """One Crazyflie per env above a flat terrain: friction 1, no bounce."""

    terrain: TerrainImporterCfg = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=PhysxRigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
        debug_vis=False,
    )
    robot: ArticulationCfg = crazyflie()
    light: AssetBaseCfg = dome_light()


@configclass
class CrazyflieGroundSceneCfg(InteractiveSceneCfg):
    """One Crazyflie per env above the default ground plane."""

    ground: AssetBaseCfg = ground_plane()
    robot: ArticulationCfg = crazyflie()
    light: AssetBaseCfg = dome_light()


@configclass
class TwoCrazyfliesSceneCfg(InteractiveSceneCfg):
    """Two Crazyflies per env (``robot_0``, ``robot_1``) above the default ground plane."""

    ground: AssetBaseCfg = ground_plane()
    robot_0: ArticulationCfg = crazyflie("Robot_0")
    robot_1: ArticulationCfg = crazyflie("Robot_1")
    light: AssetBaseCfg = dome_light()


@configclass
class FourCrazyfliesSceneCfg(TwoCrazyfliesSceneCfg):
    """Four Crazyflies per env (``robot_0`` to ``robot_3``) above the default ground plane."""

    robot_2: ArticulationCfg = crazyflie("Robot_2")
    robot_3: ArticulationCfg = crazyflie("Robot_3")
