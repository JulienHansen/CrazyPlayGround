"""Export the policy of a skrl PPO checkpoint to ONNX, for ``execution/`` to fly.

    python scripts/skrl/export.py logs/skrl/<dir>/<run>/checkpoints/agent_<step>.pt [-o DIR] [--check 4096]

Writes ``<run>/exported/policy.onnx`` (and ``policy.json``) by default; the exec scripts then read
K, M and the control mode from ``<run>/params/env.yaml``. With ``-o DIR`` elsewhere, the run's env.yaml
(if any) is copied to ``DIR/policy_params/env.yaml``, the path the exec scripts look for beside a
``policy.onnx``.

New runs need no export: ``scripts/skrl/train.py`` writes ``exported/policy.onnx`` from the final
agent when training ends. Fly the final policy, not ``best_agent.pt``: under a curriculum the best
return comes early.

Reads the checkpoint with ``torch.load`` (no skrl needed): the ``policy`` state dict of a skrl
Gaussian MLP (``net_container.<i>`` then ``policy_layer`` or ``output_layer``) and the
``observation_preprocessor`` (``RunningStandardScaler``). The activation, the scaler's epsilon and
clip come from ``<run>/params/agent.yaml``; without one, from ``--activation`` and skrl's defaults.
``--check`` compares with skrl's own ``agent.act`` and needs skrl.

Needs torch, onnx and onnxscript, and onnxruntime for ``--check``; no Isaac Sim.
"""

import argparse
import hashlib
import os
import re
import shutil
import sys
import warnings
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "export"))
from onnx_policy import ACTIVATIONS, MLPPolicy, onnx_actions, write_onnx  # noqa: E402

TOLERANCE = 1e-5
SCALER_EPSILON, SCALER_CLIP = 1e-8, 5.0  # RunningStandardScaler defaults
_TRUNK = re.compile(r"^net_container\.(\d+)\.weight$")
HEADS = ("policy_layer", "output_layer")


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


class _PlainLoader(yaml.SafeLoader):
    """Isaac Lab's dump_yaml writes ``!!python/...`` tags (tuples, slices): read them as plain data."""


_PlainLoader.add_multi_constructor(
    "tag:yaml.org,2002:python/",
    lambda loader, suffix, node: (loader.construct_sequence(node) if isinstance(node, yaml.SequenceNode) else
                                  loader.construct_mapping(node) if isinstance(node, yaml.MappingNode) else
                                  loader.construct_scalar(node)))


def read_agent_yaml(checkpoint_path: str) -> dict | None:
    """``<run>/params/agent.yaml`` of ``<run>/checkpoints/<file>``, or ``None`` for a loose checkpoint."""
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(checkpoint_path))), "params", "agent.yaml")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return yaml.load(f, Loader=_PlainLoader)


def policy_activation(agent_cfg: Mapping[str, Any] | None, default: str) -> str:
    """The activation of the policy network in the agent yaml (``models.policy.network``), else ``default``.

    Raises:
        NotImplementedError: Several network blocks, per-layer activations or an output expression
            other than ``ACTIONS`` (e.g. ``tanh(ACTIONS)``): no twin for those yet.
    """
    policy = ((agent_cfg or {}).get("models") or {}).get("policy")
    if not policy:
        return default
    network = policy.get("network") or []
    if len(network) != 1:
        raise NotImplementedError(f"policy with {len(network)} network blocks: only one MLP block has a twin")
    act = network[0].get("activations", default)
    if isinstance(act, (list, tuple)):
        if len(set(act)) != 1:
            raise NotImplementedError(f"per-layer activations {act}: only one activation has a twin")
        act = act[0]
    if str(policy.get("output", "ACTIONS")).replace(" ", "") != "ACTIONS":
        raise NotImplementedError(f"policy output {policy['output']!r}: only the plain ACTIONS output has a twin")
    return str(act).lower()


def scaler_settings(agent_cfg: Mapping[str, Any] | None) -> tuple[float, float]:
    """``(epsilon, clip_threshold)`` of the observation ``RunningStandardScaler``."""
    agent = (agent_cfg or {}).get("agent") or {}
    kwargs = agent.get("observation_preprocessor_kwargs") or agent.get("state_preprocessor_kwargs") or {}
    return float(kwargs.get("epsilon", SCALER_EPSILON)), float(kwargs.get("clip_threshold", SCALER_CLIP))


def policy_layers(policy_state: Mapping[str, torch.Tensor]) -> list[tuple[np.ndarray, np.ndarray]]:
    """``(weight (out, in), bias (out,))`` of a skrl Gaussian MLP policy, in call order (the mean head last).

    Raises:
        NotImplementedError: Not ``net_container.<i>`` Linear layers followed by one linear head.
    """
    trunk = sorted(int(m.group(1)) for m in map(_TRUNK.match, policy_state) if m)
    head = [h for h in HEADS if f"{h}.weight" in policy_state]
    if not trunk or len(head) != 1:
        raise NotImplementedError(f"not a skrl Gaussian MLP policy: keys {sorted(policy_state)}")
    names = [f"net_container.{i}" for i in trunk] + head
    known = {f"{n}.{p}" for n in names for p in ("weight", "bias")} | {"log_std_parameter"}
    other = [k for k in policy_state if k not in known and not k.startswith("value_layer.")]
    if other:
        raise NotImplementedError(f"policy parameters {other}: only a feed-forward MLP has a twin")
    return [(policy_state[f"{n}.weight"].detach().cpu().numpy(), policy_state[f"{n}.bias"].detach().cpu().numpy())
            for n in names]


def build_policy(checkpoint: Mapping[str, Any], agent_cfg: Mapping[str, Any] | None,
                 activation: str = "elu") -> MLPPolicy:
    """The torch twin of a skrl PPO policy.

    Args:
        checkpoint: ``{"policy": state_dict, "observation_preprocessor": state_dict | absent}``, as
            ``agent.save`` writes it (or built from a live agent).
        agent_cfg: The run's agent yaml, or ``None``.
        activation: Activation when ``agent_cfg`` does not name one.
    """
    layers = policy_layers(checkpoint["policy"])
    obs_dim = layers[0][0].shape[1]
    scaler = checkpoint.get("observation_preprocessor") or {}
    if "running_mean" in scaler:
        eps, clip = scaler_settings(agent_cfg)
        var = scaler["running_variance"].detach().cpu().float().numpy()
        mean = scaler["running_mean"].detach().cpu().float().numpy()
        denominator = np.sqrt(var) + np.float32(eps)  # skrl: (x - mean) / (sqrt(var) + eps), clipped
    else:
        mean, denominator, clip = np.zeros(obs_dim), np.ones(obs_dim), None
    return MLPPolicy(mean, denominator, clip, layers, policy_activation(agent_cfg, activation))


def agent_checkpoint(agent) -> dict:
    """The state dicts :func:`build_policy` reads, from a live skrl PPO agent (``runner.agent``)."""
    scaler = getattr(agent, "_observation_preprocessor", None)
    checkpoint = {"policy": agent.models["policy"].state_dict()}
    if isinstance(scaler, torch.nn.Module):
        checkpoint["observation_preprocessor"] = scaler.state_dict()
    return checkpoint


def export(path: str, checkpoint: Mapping[str, Any], agent_cfg: Mapping[str, Any] | None,
           source: Mapping[str, Any], activation: str = "elu") -> MLPPolicy:
    """Write the skrl policy to ``path`` (ONNX) and its provenance to ``<path stem>.json``.

    Returns:
        The torch twin that was exported.
    """
    policy = build_policy(checkpoint, agent_cfg, activation)
    write_onnx(path, policy, policy.obs_dim, policy.act_dim, source)
    return policy


def _skrl_agent(checkpoint_path: str, policy: MLPPolicy, agent_cfg, checkpoint: Mapping[str, Any]):
    """A skrl PPO agent with the checkpoint's policy, as the old exec scripts loaded it."""
    import torch.nn as nn
    from skrl.agents.torch.ppo import PPO, PPO_CFG
    from skrl.models.torch import GaussianMixin, Model
    from skrl.resources.preprocessors.torch import RunningStandardScaler

    state = checkpoint["policy"]
    layers = policy_layers(state)
    head = next(h for h in HEADS if f"{h}.weight" in state)
    activation = ACTIVATIONS[policy_activation(agent_cfg, "elu")]

    class Policy(GaussianMixin, Model):
        def __init__(self):
            Model.__init__(self, observation_space=policy.obs_dim, action_space=policy.act_dim, device="cpu")
            GaussianMixin.__init__(self, clip_actions=False, clip_log_std=True, min_log_std=-20.0, max_log_std=2.0)
            trunk = []
            for weight, _ in layers[:-1]:
                trunk += [nn.Linear(weight.shape[1], weight.shape[0]), activation()]
            self.net_container = nn.Sequential(*trunk)
            setattr(self, head, nn.Linear(layers[-1][0].shape[1], policy.act_dim))
            if "value_layer.weight" in state:
                self.value_layer = nn.Linear(*state["value_layer.weight"].shape[::-1])
            self.log_std_parameter = nn.Parameter(torch.zeros(policy.act_dim))

        def compute(self, inputs, role):
            return getattr(self, head)(self.net_container(inputs["observations"])), {"log_std": self.log_std_parameter}

    kwargs = {"size": policy.obs_dim, "device": "cpu"}
    if "running_mean" in (checkpoint.get("observation_preprocessor") or {}):
        eps, clip = scaler_settings(agent_cfg)
        cfg = PPO_CFG(observation_preprocessor=RunningStandardScaler,
                      observation_preprocessor_kwargs=dict(kwargs, epsilon=eps, clip_threshold=clip))
    else:
        cfg = PPO_CFG()
    agent = PPO(models={"policy": Policy()}, memory=None, cfg=cfg, observation_space=policy.obs_dim,
                action_space=policy.act_dim, device="cpu")
    agent.load(checkpoint_path)
    agent.enable_training_mode(False)
    return agent


def check(path: str, checkpoint_path: str, policy: MLPPolicy, agent_cfg, checkpoint, n: int, seed: int = 0) -> float:
    """Max |action difference| between skrl's ``agent.act`` mean and the ONNX file (onnxruntime) on ``n``
    observations drawn around the scaler's statistics (mean +- 3 std)."""
    agent = _skrl_agent(checkpoint_path, policy, agent_cfg, checkpoint)
    rng = np.random.default_rng(seed)
    std = policy.obs_denominator.numpy()
    obs = (policy.obs_mean.numpy() + std * rng.uniform(-3.0, 3.0, (n, policy.obs_dim))).astype(np.float32)
    with torch.no_grad():
        expected = agent.act(torch.as_tensor(obs), None, timestep=0, timesteps=1)[1]["mean_actions"].numpy()
    return float(np.abs(onnx_actions(path, obs) - expected).max())


def read_checkpoint(path: str) -> dict:
    """The state dicts of a skrl checkpoint (``agent.save``), read without unpickling objects."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if "policy" not in checkpoint:
        raise ValueError(f"{path}: no policy state dict (keys {sorted(checkpoint)}); not a skrl agent checkpoint")
    return checkpoint


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Export a skrl PPO checkpoint's policy to ONNX.")
    parser.add_argument("checkpoint", help="<run>/checkpoints/agent_<step>.pt (the final policy)")
    parser.add_argument("-o", "--output-dir", default=None, help="Directory of policy.onnx (default: <run>/exported)")
    parser.add_argument("--activation", default="elu", choices=sorted(ACTIVATIONS),
                        help="Activation when the run has no params/agent.yaml (default: elu)")
    parser.add_argument("--check", type=int, default=0, metavar="N",
                        help=f"Compare with skrl's agent.act on N observations; fail above {TOLERANCE:g}.")
    args = parser.parse_args(argv)

    ckpt = os.path.abspath(args.checkpoint)
    if os.path.basename(ckpt).startswith("best"):
        warnings.warn("best_agent.pt under a curriculum is usually an early policy: fly the last agent_<step>.pt")
    run = os.path.dirname(os.path.dirname(ckpt))
    agent_cfg = read_agent_yaml(ckpt)
    if agent_cfg is None:
        warnings.warn(f"no params/agent.yaml beside {ckpt}: activation {args.activation!r} and the scaler defaults "
                      f"(epsilon {SCALER_EPSILON:g}, clip {SCALER_CLIP:g})")
    checkpoint = read_checkpoint(ckpt)
    source = {"algorithm": "skrl.PPO", "checkpoint": ckpt, "checkpoint_sha256": _sha256(ckpt),
              "run": os.path.basename(run)}
    in_run = os.path.isdir(os.path.join(run, "params"))
    out_dir = os.path.abspath(args.output_dir or os.path.join(run if in_run else os.path.dirname(ckpt), "exported"))
    path = os.path.join(out_dir, "policy.onnx")
    policy = export(path, checkpoint, agent_cfg, source, args.activation)
    env_yaml = os.path.join(run, "params", "env.yaml")
    if out_dir != os.path.join(run, "exported") and os.path.exists(env_yaml):
        params = os.path.join(out_dir, "policy_params")
        os.makedirs(params, exist_ok=True)
        shutil.copyfile(env_yaml, os.path.join(params, "env.yaml"))
    print(f"[INFO] wrote {path} ({policy.obs_dim} obs -> {policy.act_dim} actions)")

    if args.check:
        err = check(path, ckpt, policy, agent_cfg, checkpoint, args.check)
        print(f"[INFO] max |onnx - skrl| over {args.check} observations: {err:.3g}")
        if not err <= TOLERANCE:
            sys.exit(f"[ERROR] the export differs from the skrl policy by {err:.3g} (> {TOLERANCE:g})")


if __name__ == "__main__":
    main()
