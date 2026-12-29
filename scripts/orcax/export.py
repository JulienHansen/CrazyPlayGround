"""Export the policy of an Orcax run's checkpoint to ONNX, for ``execution/`` to fly.

    python scripts/orcax/export.py logs/orcax/track/<run>/checkpoints/checkpoint.pkl [-o DIR] [--check 4096]

Writes ``<run>/exported/policy.onnx`` (and ``policy.json``) by default. ``exec_track.py --checkpoint
<run>/exported/policy.onnx`` then reads K, M and the control mode from ``<run>/params/env.yaml``. With
``-o DIR`` elsewhere, the run's env.yaml is copied to ``DIR/policy_params/env.yaml``, the path the
exec scripts look for beside a ``policy.onnx``.

New runs need no export: ``scripts/orcax/train.py`` writes ``exported/policy.onnx`` when training ends.

Needs JAX, Flax and Orcax (to read the checkpoint), torch, onnx and onnxscript, and onnxruntime
for ``--check``; no Isaac Sim. The checkpoint is a
pickle: only export checkpoints you trust.
"""

import argparse
import hashlib
import os
import shutil
import sys
import warnings

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from twin import export  # noqa: E402  (puts scripts/export on sys.path)
from onnx_policy import onnx_actions  # noqa: E402

TOLERANCE = 1e-5


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def read_agent_yaml(checkpoint_path: str) -> dict:
    """``<run>/params/agent.yaml`` of ``<run>/checkpoints/<file>``, as train.py resolved it."""
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(checkpoint_path))), "params", "agent.yaml")
    if not os.path.exists(path):
        raise FileNotFoundError(f"no {path}: the export needs the run's agent config (models, normaliser)")
    with open(path) as f:
        return yaml.safe_load(f)


def read_checkpoint(path: str) -> dict:
    """The agent state of an Orcax checkpoint: a trainer resume file or an ``agent.save`` file."""
    from orcax.trainers.sequential import load_checkpoint_file

    state = load_checkpoint_file(path)
    state = state.get("agent_state", state)
    if "policy_params" not in state:
        raise ValueError(f"{path}: no policy_params (keys {sorted(state)}); not an Orcax PPO checkpoint")
    return state


def obs_normalizer(agent_state: dict, agent_cfg: dict) -> dict | None:
    """The observation normaliser as ``agent.observation_normalizer_state()`` gives it in training.

    The checkpoint holds float64 ``RunningStats``; the agent normalises with float32 copies, so the
    denominator is computed in float32 with Orcax's own functions.
    """
    from orcax.utils.stats.normalization import RunningStats, normalizer_denominator, running_mean_var

    ppo = agent_cfg["agent"]
    stats = (agent_state.get("_normalizers") or {}).get("obs")
    if not ppo.get("obs_normalization") or stats is None:
        return None
    if not isinstance(stats, RunningStats):
        raise ValueError("only one Box observation normaliser is supported (no Dict observations)")
    stats = RunningStats(*(np.asarray(v, dtype=np.float32) for v in stats))
    mean, var = running_mean_var(stats)
    eps = float(ppo.get("normalization_epsilon", 1e-8))
    clip = ppo.get("normalization_clip")
    return {"mean": np.asarray(mean), "var": np.asarray(var), "count": float(stats.count),
            "denominator": np.asarray(normalizer_denominator(np.asarray(var), eps,
                                                             ppo.get("normalization_epsilon_placement", "var"))),
            "epsilon": eps, "clip": None if clip is None else float(clip)}


def check(path: str, policy_params, obs_norm, models_cfg: dict, obs_dim: int, act_dim: int, n: int,
          seed: int = 0) -> float:
    """Max |action difference| between the Orcax policy (JAX) and the ONNX file (onnxruntime) on ``n``
    observations drawn around the normaliser's statistics (mean +- 3 std)."""
    import jax.numpy as jnp
    from orcax.models.auto import AutoModel

    rng = np.random.default_rng(seed)
    if obs_norm is None:
        obs = rng.standard_normal((n, obs_dim)).astype(np.float32)
        y = obs
    else:
        std = np.sqrt(obs_norm["var"])
        obs = (obs_norm["mean"] + std * rng.uniform(-3.0, 3.0, (n, obs_dim))).astype(np.float32)
        y = (obs - obs_norm["mean"]) / obs_norm["denominator"]
        if obs_norm["clip"] is not None:
            y = np.clip(y, -obs_norm["clip"], obs_norm["clip"])
    model = AutoModel(head="gaussian", out_dim=act_dim, net_arch=tuple(models_cfg["net_arch"]),
                      activation=models_cfg["activation"], layer_init=models_cfg.get("init", "flax"))
    variables = policy_params if "params" in policy_params else {"params": policy_params}
    expected = np.asarray(model.apply(variables, jnp.asarray(y, dtype=jnp.float32)).mean())
    return float(np.abs(onnx_actions(path, obs) - expected).max())


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Export an Orcax checkpoint's policy to ONNX.")
    parser.add_argument("checkpoint", help="<run>/checkpoints/checkpoint.pkl (the final policy)")
    parser.add_argument("-o", "--output-dir", default=None, help="Directory of policy.onnx (default: <run>/exported)")
    parser.add_argument("--check", type=int, default=0, metavar="N",
                        help=f"Compare with the JAX policy on N observations; fail above {TOLERANCE:g}.")
    args = parser.parse_args(argv)

    ckpt = os.path.abspath(args.checkpoint)
    if os.path.basename(ckpt).startswith("best"):
        warnings.warn("best.pkl under a curriculum is usually an early policy: fly checkpoint.pkl (the final one)")
    run = os.path.dirname(os.path.dirname(ckpt))
    agent_cfg = read_agent_yaml(ckpt)
    state = read_checkpoint(ckpt)
    obs_norm = obs_normalizer(state, agent_cfg)

    import orcax

    source = {"algorithm": "orcax.PPO", "orcax_version": getattr(orcax, "__version__", "unknown"),
              "checkpoint": ckpt, "checkpoint_sha256": _sha256(ckpt), "run": os.path.basename(run)}
    out_dir = os.path.abspath(args.output_dir or os.path.join(run, "exported"))
    path = os.path.join(out_dir, "policy.onnx")
    policy = export(path, state["policy_params"], obs_norm, agent_cfg["models"], source)
    if out_dir != os.path.join(run, "exported"):
        params = os.path.join(out_dir, "policy_params")
        os.makedirs(params, exist_ok=True)
        shutil.copyfile(os.path.join(run, "params", "env.yaml"), os.path.join(params, "env.yaml"))
    print(f"[INFO] wrote {path} ({policy.obs_dim} obs -> {policy.act_dim} actions)")

    if args.check:
        err = check(path, state["policy_params"], obs_norm, agent_cfg["models"], policy.obs_dim, policy.act_dim,
                    args.check)
        print(f"[INFO] max |onnx - jax| over {args.check} observations: {err:.3g}")
        if not err <= TOLERANCE:
            sys.exit(f"[ERROR] the export differs from the JAX policy by {err:.3g} (> {TOLERANCE:g})")


if __name__ == "__main__":
    main()
