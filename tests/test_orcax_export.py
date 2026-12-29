"""scripts/orcax/twin.py and export.py: an Orcax policy as ONNX gives the JAX actions.

Needs JAX, Flax and Orcax (the Orcax image), onnx, onnxscript and onnxruntime; skipped without them.
"""

import importlib.util
import json
import os
import sys

import numpy as np
import pytest
import torch
import yaml

onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxscript")
ort = pytest.importorskip("onnxruntime")

jax = pytest.importorskip("jax")
pytest.importorskip("flax")
pytest.importorskip("orcax")
import jax.numpy as jnp  # noqa: E402
from orcax.models.auto import AutoModel  # noqa: E402
from orcax.trainers.sequential import save_checkpoint_file  # noqa: E402
from orcax.utils.stats.normalization import RunningStats, normalize  # noqa: E402

ORCAX_DIR = os.path.join(os.path.dirname(__file__), "..", "scripts", "orcax")
sys.path.insert(0, ORCAX_DIR)
from twin import build_policy, export, policy_layers  # noqa: E402
from onnx_policy import onnx_actions  # noqa: E402

# by path: scripts/skrl/export.py is another "export" module
_spec = importlib.util.spec_from_file_location("orcax_export_cli", os.path.join(ORCAX_DIR, "export.py"))
export_cli = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(export_cli)

OBS, ACT = 58, 4  # Rate-Tracking: K=2 frames of 27 + M=1 past action of 4
MODELS = {"net_arch": [256, 128, 64], "activation": "elu", "init": "torch_dense", "log_std_init": 0.0}
PPO = {"obs_normalization": True, "normalization_clip": 5.0, "normalization_epsilon": 1e-8,
       "normalization_epsilon_placement": "std"}


def _model(models=MODELS):
    return AutoModel(head="gaussian", out_dim=ACT, net_arch=tuple(models["net_arch"]),
                     activation=models["activation"], layer_init=models["init"])


def _params(models=MODELS, seed=0):
    return _model(models).init(jax.random.PRNGKey(seed), jnp.zeros((1, OBS)))


def _stats(seed=1):
    rng = np.random.default_rng(seed)
    count = 1e6
    mean = rng.normal(0.0, 2.0, OBS)
    var = rng.uniform(0.01, 4.0, OBS)
    return RunningStats(np.float64(count), mean, var * count)


def _obs(n, seed=2):
    return np.random.default_rng(seed).normal(0.0, 3.0, (n, OBS)).astype(np.float32)


def _jax_actions(params, stats, obs, ppo=PPO, models=MODELS):
    stats32 = RunningStats(*(jnp.asarray(v, dtype=jnp.float32) for v in stats))
    y = normalize(stats32, jnp.asarray(obs), ppo["normalization_clip"], ppo["normalization_epsilon"],
                  ppo["normalization_epsilon_placement"])
    return np.asarray(_model(models).apply(params, y).mean())


def _norm(stats, ppo=PPO):
    return export_cli.obs_normalizer({"_normalizers": {"obs": stats}}, {"agent": ppo})


def _metadata(path):
    return {p.key: p.value for p in onnx.load(path).metadata_props}


@pytest.mark.parametrize("models", [MODELS, dict(MODELS, activation="tanh", init="flax", net_arch=[64, 64]),
                                    dict(MODELS, activation="gelu", init="torch_module", net_arch=[32])])
@pytest.mark.parametrize("placement", ["std", "var"])
def test_onnx_gives_the_jax_actions(tmp_path, models, placement):
    ppo = dict(PPO, normalization_epsilon_placement=placement)
    params, stats, obs = _params(models), _stats(), _obs(512)
    path = str(tmp_path / "exported" / "policy.onnx")
    export(path, params, _norm(stats, ppo), models, {"algorithm": "orcax.PPO"})
    np.testing.assert_allclose(onnx_actions(path, obs), _jax_actions(params, stats, obs, ppo, models),
                               atol=1e-5, rtol=0)
    np.testing.assert_allclose(onnx_actions(path, obs[:1]), _jax_actions(params, stats, obs[:1], ppo, models),
                               atol=1e-5, rtol=0)  # dynamic batch
    meta = _metadata(path)
    assert (meta["obs_dim"], meta["act_dim"], meta["is_recurrent"]) == (str(OBS), str(ACT), "false")
    assert json.loads(meta["source"]) == {"algorithm": "orcax.PPO"}
    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    assert [i.name for i in session.get_inputs()] == ["obs"] and [o.name for o in session.get_outputs()] == ["actions"]
    info = json.load(open(str(tmp_path / "exported" / "policy.json")))
    assert info["algorithm"] == "orcax.PPO" and info["obs_dim"] == OBS


def test_no_normaliser_feeds_raw_observations():
    params, obs = _params(), _obs(64)
    policy = build_policy(params, None, MODELS)
    expected = np.asarray(_model().apply(params, jnp.asarray(obs)).mean())
    with torch.no_grad():
        np.testing.assert_allclose(policy(torch.as_tensor(obs)).numpy(), expected, atol=1e-5, rtol=0)


def test_unknown_layouts_raise():
    params = _params()
    recurrent = {"params": dict(params["params"], GRUCell_0={"kernel": np.zeros((2, 2))})}
    with pytest.raises(NotImplementedError, match="GRUCell_0"):
        policy_layers(recurrent)
    with pytest.raises(NotImplementedError, match="not a feed-forward Gaussian"):
        policy_layers({"params": {k: v for k, v in params["params"].items() if k != "log_std"}})
    with pytest.raises(ValueError, match=r"widths \[256, 128, 64\] differ from models.net_arch \[256, 256\]"):
        build_policy(params, None, dict(MODELS, net_arch=[256, 256]))
    with pytest.raises(ValueError, match="no torch twin"):
        build_policy(params, None, dict(MODELS, activation="softplus"))
    with pytest.raises(ValueError, match="normaliser of shape"):
        build_policy(params, {"mean": np.zeros(3), "denominator": np.ones(3), "clip": None}, MODELS)


def _run(tmp_path, params, stats, resume=True):
    """A run folder as scripts/orcax/train.py leaves it."""
    run = tmp_path / "2026-12-23_10-32-17_ppo_orcax_key"
    (run / "params").mkdir(parents=True)
    (run / "params" / "agent.yaml").write_text(yaml.safe_dump({"models": MODELS, "agent": PPO}))
    (run / "params" / "env.yaml").write_text("obs_input_hist: 2\naction_input_hist: 1\n")
    state = {"policy_params": params, "value_params": {}, "_normalizers": {"obs": stats, "state": None,
                                                                            "reward": None}}
    ckpt = run / "checkpoints" / "checkpoint.pkl"
    save_checkpoint_file(str(ckpt), {"timestep": 10, "agent_state": state, "trainer_state": {}} if resume else state)
    return run, str(ckpt)


@pytest.mark.parametrize("resume", [True, False])
def test_cli_exports_a_checkpoint(tmp_path, resume, capsys):
    params, stats = _params(), _stats()
    run, ckpt = _run(tmp_path, params, stats, resume)
    export_cli.main([ckpt, "--check", "256"])
    assert "max |onnx - jax|" in capsys.readouterr().out
    path = str(run / "exported" / "policy.onnx")
    obs = _obs(32)
    np.testing.assert_allclose(onnx_actions(path, obs), _jax_actions(params, stats, obs), atol=1e-5, rtol=0)
    source = json.loads(_metadata(path)["source"])
    assert source["checkpoint"] == ckpt and len(source["checkpoint_sha256"]) == 64 and source["run"] == run.name

    out = tmp_path / "flight"
    export_cli.main([ckpt, "-o", str(out)])
    assert (out / "policy.onnx").exists()
    assert (out / "policy_params" / "env.yaml").read_text() == (run / "params" / "env.yaml").read_text()


def test_cli_warns_on_best(tmp_path):
    run, ckpt = _run(tmp_path, _params(), _stats())
    best = os.path.join(os.path.dirname(ckpt), "best.pkl")
    os.replace(ckpt, best)
    with pytest.warns(UserWarning, match="early policy"):
        export_cli.main([best])
