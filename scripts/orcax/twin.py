"""The torch twin of an Orcax policy, for ``scripts/export/onnx_policy.py`` to write as ONNX.

Only the feed-forward Gaussian policy of ``PPO.from_env(env, "mlp", ...)`` has one so far; a new
Orcax architecture (e.g. a recurrent policy) needs its own twin here, and nothing on the deploy side.

Needs numpy and torch only: the caller reads the parameters (``scripts/orcax/train.py`` from the
live agent, ``scripts/orcax/export.py`` from a checkpoint).
"""

import os
import re
import sys
from collections.abc import Mapping
from typing import Any

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "export"))
from onnx_policy import MLPPolicy, write_onnx  # noqa: E402

_DENSE = re.compile(r"^(Dense|TorchDense)_(\d+)$")


def _params(tree: Mapping[str, Any]) -> Mapping[str, Any]:
    """The flax parameter dict, without the ``{"params": ...}`` wrapper."""
    tree = dict(tree)
    return dict(tree["params"]) if set(tree) == {"params"} else tree


def policy_layers(policy_params: Mapping[str, Any]) -> list[tuple[np.ndarray, np.ndarray]]:
    """``(weight (out, in), bias (out,))`` of an Orcax feed-forward Gaussian policy, in call order.

    Args:
        policy_params: ``agent.policy_params`` (or the checkpoint's ``"policy_params"``):
            ``{Dense_0 | TorchDense_0: {kernel (in, out), bias}, ..., log_std}``.

    Raises:
        NotImplementedError: A recurrent or otherwise unknown policy (it needs its own torch twin).
    """
    params = _params(policy_params)
    dense = {}
    for name, leaf in params.items():
        match = _DENSE.match(name)
        if match:
            dense[int(match.group(2))] = leaf
        elif name != "log_std":
            raise NotImplementedError(f"policy parameter {name!r}: only the feed-forward Gaussian policy has a torch "
                                      f"twin (add one in scripts/orcax/twin.py)")
    if "log_std" not in params or not dense or sorted(dense) != list(range(len(dense))):
        raise NotImplementedError(f"not a feed-forward Gaussian policy: parameters {sorted(params)}")
    return [(np.asarray(dense[i]["kernel"]).T, np.asarray(dense[i]["bias"])) for i in range(len(dense))]


def build_policy(policy_params: Mapping[str, Any], obs_norm: Mapping[str, Any] | None,
                 models_cfg: Mapping[str, Any]) -> MLPPolicy:
    """The torch twin of an Orcax policy.

    Args:
        policy_params: Orcax policy parameters (see :func:`policy_layers`).
        obs_norm: Observation normaliser with ``mean``, ``denominator`` and ``clip``, as
            ``agent.observation_normalizer_state()`` gives it; ``None`` without normalisation.
        models_cfg: The agent yaml's ``models`` section (``net_arch``, ``activation``).

    Raises:
        ValueError: The parameters do not match ``models_cfg``, or the normaliser is not a single vector.
    """
    layers = policy_layers(policy_params)
    widths = [w.shape[0] for w, _ in layers[:-1]]
    net_arch = [int(w) for w in models_cfg.get("net_arch", widths)]
    if widths != net_arch:
        raise ValueError(f"policy trunk widths {widths} differ from models.net_arch {net_arch}")
    obs_dim = layers[0][0].shape[1]
    if obs_norm is None:
        mean, denominator, clip = np.zeros(obs_dim), np.ones(obs_dim), None
    else:
        if not isinstance(obs_norm, Mapping) or "denominator" not in obs_norm:
            raise ValueError("only one Box observation normaliser is supported (no Dict observations)")
        mean, denominator, clip = obs_norm["mean"], obs_norm["denominator"], obs_norm["clip"]
    return MLPPolicy(mean, denominator, clip, layers, str(models_cfg["activation"]))


def export(path: str, policy_params: Mapping[str, Any], obs_norm: Mapping[str, Any] | None,
           models_cfg: Mapping[str, Any], source: Mapping[str, Any]) -> MLPPolicy:
    """Write the Orcax policy to ``path`` (ONNX) and its provenance to ``<path stem>.json``.

    Args: see :func:`build_policy`; ``source`` is the provenance written into the file.

    Returns:
        The torch twin that was exported.
    """
    policy = build_policy(policy_params, obs_norm, models_cfg)
    write_onnx(path, policy, policy.obs_dim, policy.act_dim, source)
    return policy
