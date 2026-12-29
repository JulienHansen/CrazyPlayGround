"""Train an Isaac Lab task with Orcax PPO (JAX), the Orcax counterpart of scripts/skrl/train.py.

Hydra overrides as in the skrl script: ``env.<field>=...`` for the env config and
``agent.agent.<field>=...`` for orcax ``PPO_CFG`` (``agent.models.*``: networks,
``agent.trainer.*``: ``TrainerCfg``). The agent config comes from the task's
``orcax_cfg_entry_point`` (e.g. ``tasks/direct/track/agents/orcax_ppo_cfg.yaml``).

``agent.trainer.timesteps`` counts steps per env, as skrl does (so the sweep tooling and the
env's ``total_steps`` curriculum read it the same way); Orcax's ``TrainerCfg.timesteps``
counts them summed over the envs, so it is set to ``timesteps * num_envs``.

Needs JAX (with its CUDA plugin) and Orcax, which the package extras do not install: add them to
the Isaac Lab 3.x environment and put the Orcax checkout on PYTHONPATH.

Fly an Orcax policy: when training ends, the policy is exported to ONNX as
``<run>/exported/policy.onnx`` (``twin.py``), which ``execution/`` loads with
``exec_track.py --checkpoint <run>/exported/policy.onnx``. ``checkpoints/*.pkl`` are resume files only;
convert an older run with ``scripts/orcax/export.py <run>/checkpoints/checkpoint.pkl``.
"""

"""Launch Isaac Sim Simulator first."""

import argparse
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Train an RL agent with Orcax PPO.")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--agent", type=str, default="orcax_cfg_entry_point", help="Agent configuration entry point.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment and the agent.")
parser.add_argument("--max_iterations", type=int, default=None, help="PPO iterations (rollouts) to train.")
parser.add_argument("--algorithm", type=str, default="PPO", choices=["PPO"], help="Only PPO is wired up.")
AppLauncher.add_app_launcher_args(parser)
parser.add_argument("--headless", action="store_true", help="Ignored: Isaac Lab 3 runs headless unless --viz kit.")
args_cli, hydra_args = parser.parse_known_args()

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import copy
import math
import os
import random
from datetime import datetime

import gymnasium as gym

import orcax
from isaaclab.envs import DirectRLEnvCfg, ManagerBasedRLEnvCfg
from isaaclab.utils.io import dump_yaml
from orcax.algorithms.single_agent.model_free.ppo import PPO
from orcax.trainers import SequentialTrainer, TrainerCfg
from orcax.wrappers import IsaacLabWrapper

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import resolve_task_config

import CrazyPlayGround.tasks  # noqa: F401

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from twin import export  # noqa: E402


class RewardScale(gym.Wrapper):
    """Multiply the reward by ``scale``: skrl's ``rewards_shaper_scale``, which Orcax does not have."""

    def __init__(self, env: gym.Env, scale: float):
        super().__init__(env)
        self.scale = scale

    def step(self, action):
        obs, reward, terminated, truncated, extras = self.env.step(action)
        return obs, reward * self.scale, terminated, truncated, extras


def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg, agent_cfg: dict):
    """Train with Orcax PPO."""
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    num_envs = env_cfg.scene.num_envs

    ppo = dict(agent_cfg["agent"])
    experiment = dict(ppo.pop("experiment"))
    trainer = dict(agent_cfg["trainer"])
    models = dict(agent_cfg["models"])

    if args_cli.max_iterations:
        trainer["timesteps"] = args_cli.max_iterations * ppo["rollout_steps"]
    if args_cli.seed == -1:
        args_cli.seed = random.randint(0, 10000)
    seed = args_cli.seed if args_cli.seed is not None else agent_cfg["seed"]
    env_cfg.seed = seed
    steps_per_env = int(trainer["timesteps"])
    # curriculum length in env steps per env, as with skrl
    if hasattr(env_cfg, "total_steps"):
        env_cfg.total_steps = steps_per_env
    total_env_steps = steps_per_env * num_envs

    # logs/orcax/<directory>/<timestamp>_ppo_orcax[_<experiment_name>]
    log_root_path = os.path.abspath(os.path.join("logs", "orcax", experiment["directory"]))
    log_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + "_ppo_orcax"
    if experiment.get("experiment_name"):
        log_dir += f'_{experiment["experiment_name"]}'
    print(f"[INFO] Logging experiment in directory: {os.path.join(log_root_path, log_dir)}")
    experiment["directory"] = log_root_path
    experiment["experiment_name"] = log_dir
    # skrl's "auto": 100 writes and 10 checkpoints per run, here in env steps summed over envs
    if not experiment.get("write_interval"):
        experiment["write_interval"] = max(num_envs, total_env_steps // 100)
    if not experiment.get("checkpoint_interval"):
        experiment["checkpoint_interval"] = max(num_envs, total_env_steps // 10)

    resolved = copy.deepcopy(agent_cfg)
    resolved["seed"] = seed
    resolved["trainer"]["timesteps"] = steps_per_env
    dump_yaml(os.path.join(log_root_path, log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_root_path, log_dir, "params", "agent.yaml"), resolved)

    # W&B: this script opens the run (name, group, sweep config as skrl_args.py / orcax_args.py
    # set them); Orcax's writer then reuses it (reinit="return_previous") and adds its own config
    wandb_kwargs = dict(experiment.pop("wandb_kwargs", None) or {})
    use_wandb = bool(experiment.get("wandb"))
    if use_wandb:
        import wandb

        run_config = dict(wandb_kwargs.pop("config", None) or {})
        run_config.update(num_envs=num_envs, seed=seed, orcax_agent=resolved)
        run = wandb.init(
            project=wandb_kwargs.get("project"),
            entity=wandb_kwargs.get("entity"),
            name=wandb_kwargs.get("name", log_dir),
            group=wandb_kwargs.get("group"),
            config=run_config,
        )
        run_path = {"entity": run.entity, "project": run.project, "id": run.id}
        experiment["wandb_kwargs"] = {"project": wandb_kwargs.get("project"), "reinit": "return_previous"}

    env = gym.make(args_cli.task, cfg=env_cfg)
    scale = float(agent_cfg.get("rewards_shaper_scale") or 1.0)
    if scale != 1.0:
        env = RewardScale(env, scale)
    env = IsaacLabWrapper(env, seed=seed)

    agent = PPO.from_env(
        env,
        "mlp",
        seed=seed,
        net_arch=list(models["net_arch"]),
        activation=models["activation"],
        policy_kwargs={"init": models["init"], "policy": {"log_std_init": float(models["log_std_init"])}},
        experiment=experiment,
        **ppo,
    )
    trainer_cfg = TrainerCfg(
        timesteps=total_env_steps,
        headless=True,
        close_environment_at_exit=False,
        rollout_mode=trainer.get("rollout_mode", "device"),
        info_log_key=trainer.get("info_log_key", "log"),
        info_log_prefix=trainer.get("info_log_prefix", ""),
    )
    print(f"[INFO] Orcax PPO: {steps_per_env} steps per env x {num_envs} envs = {total_env_steps} env steps")
    SequentialTrainer(env=env, agent=agent, cfg=trainer_cfg).train()

    # deployable policy (execution/ flies it); a failed export must not mark the run as failed
    policy_path = os.path.join(log_root_path, log_dir, "exported", "policy.onnx")
    try:
        source = {"algorithm": "orcax.PPO", "orcax_version": getattr(orcax, "__version__", "unknown"),
                  "run": log_dir, "env_steps": total_env_steps}
        export(policy_path, agent.policy_params, agent.observation_normalizer_state(), models, source)
        print(f"[INFO] Exported the policy to {policy_path}")
    except Exception as e:
        print(f"[WARN] policy export failed ({e}); run scripts/orcax/export.py on checkpoints/checkpoint.pkl")

    if use_wandb:
        import wandb

        if wandb.run is None:
            # the trainer closes its tracker, which finishes the run: reopen it for the summary
            try:
                wandb.init(**run_path, resume="must")
            except Exception as e:  # training and its logs are done: a missing summary must not fail the run
                print(f"[WARN] could not reopen W&B run {run_path['id']} for the summary: {e}")
        if wandb.run is not None:
            wandb.run.summary["completed"] = True  # experiments/wandb_check.py: the run is done
            wandb.finish()

    env.close()


if __name__ == "__main__":
    # cache folder from the job (run_in_container3.sh: JAX_COMPILATION_CACHE_DIR in scratch)
    orcax.enable_compilation_cache(os.environ.get("JAX_COMPILATION_CACHE_DIR"))
    main(*resolve_task_config(args_cli.task, args_cli.agent))
    simulation_app.close()
