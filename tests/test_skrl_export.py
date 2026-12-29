"""scripts/skrl/export.py: a skrl PPO checkpoint as ONNX gives skrl's own mean actions.

Needs skrl, onnx, onnxscript and onnxruntime; skipped without them.
"""

import importlib.util
import json
import os
import sys

import numpy as np
import pytest
import torch
import torch.nn as nn
import yaml

pytest.importorskip("skrl")
onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxscript")
pytest.importorskip("onnxruntime")
from skrl.agents.torch.ppo import PPO, PPO_CFG  # noqa: E402
from skrl.models.torch import GaussianMixin, Model  # noqa: E402
from skrl.resources.preprocessors.torch import RunningStandardScaler  # noqa: E402

SKRL_DIR = os.path.join(os.path.dirname(__file__), "..", "scripts", "skrl")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "export"))
from onnx_policy import onnx_actions  # noqa: E402

# by path: scripts/orcax/export.py is another "export" module
_spec = importlib.util.spec_from_file_location("skrl_export_cli", os.path.join(SKRL_DIR, "export.py"))
export_cli = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(export_cli)

OBS, ACT = 57, 3  # Vel-Tracking: K=2 frames of 27 + M=1 past action of 3
ACTS = {"elu": nn.ELU, "tanh": nn.Tanh, "relu": nn.ReLU}


class SharedPolicy(GaussianMixin, Model):
    """The shared policy/value model skrl builds from the track skrl_ppo_cfg.yaml (models.separate: False)."""

    def __init__(self, obs, act, widths=(256, 128, 64), activation="elu"):
        Model.__init__(self, observation_space=obs, action_space=act, device="cpu")
        GaussianMixin.__init__(self, clip_actions=False, clip_log_std=True, min_log_std=-20.0, max_log_std=2.0)
        layers, last = [], obs
        for w in widths:
            layers += [nn.Linear(last, w), ACTS[activation]()]
            last = w
        self.net_container = nn.Sequential(*layers)
        self.policy_layer = nn.Linear(last, act)
        self.value_layer = nn.Linear(last, 1)
        self.log_std_parameter = nn.Parameter(torch.zeros(act))

    def compute(self, inputs, role):
        x = self.net_container(inputs["observations"])
        return (self.policy_layer(x) if role == "policy" else self.value_layer(x)), {"log_std": self.log_std_parameter}


def _agent(widths=(256, 128, 64), activation="elu", scaler_kwargs=None, seed=0):
    torch.manual_seed(seed)
    kwargs = dict({"size": OBS, "device": "cpu"}, **(scaler_kwargs or {}))
    cfg = PPO_CFG(observation_preprocessor=RunningStandardScaler, observation_preprocessor_kwargs=kwargs)
    agent = PPO(models={"policy": SharedPolicy(OBS, ACT, widths, activation)}, memory=None, cfg=cfg,
                observation_space=OBS, action_space=ACT, device="cpu")
    scaler = agent._observation_preprocessor
    scaler.running_mean.copy_(torch.randn(OBS, dtype=scaler.running_mean.dtype) * 2.0)
    scaler.running_variance.copy_(torch.rand(OBS, dtype=scaler.running_variance.dtype) * 4.0 + 1e-3)
    agent.enable_training_mode(False)
    return agent


def _mean(agent, obs):
    with torch.no_grad():
        return agent.act(torch.as_tensor(obs), None, timestep=0, timesteps=1)[1]["mean_actions"].numpy()


def _obs(n, seed=1):
    return (np.random.default_rng(seed).normal(0.0, 4.0, (n, OBS))).astype(np.float32)


def _run(tmp_path, agent, models=None, ppo=None):
    """A run folder as scripts/skrl/train.py leaves it."""
    run = tmp_path / "2026-12-22_17-53-14_ppo_torch"
    (run / "params").mkdir(parents=True)
    agent_yaml = {"models": models or {"separate": False, "policy": {
        "class": "GaussianMixin", "network": [{"name": "net", "input": "OBSERVATIONS", "layers": [256, 128, 64],
                                               "activations": "elu"}], "output": "ACTIONS"}},
                  "agent": ppo or {"state_preprocessor": "RunningStandardScaler", "state_preprocessor_kwargs": None}}
    (run / "params" / "agent.yaml").write_text(yaml.safe_dump(agent_yaml))
    (run / "params" / "env.yaml").write_text("viewer:\n  eye: !!python/tuple\n  - 7.5\nobs_input_hist: 2\n")
    ckpt = run / "checkpoints" / "agent_1000.pt"
    ckpt.parent.mkdir()
    agent.save(str(ckpt))
    return run, str(ckpt)


def test_cli_gives_skrl_mean_actions(tmp_path, capsys):
    agent = _agent()
    run, ckpt = _run(tmp_path, agent)
    export_cli.main([ckpt, "--check", "512"])
    assert "max |onnx - skrl|" in capsys.readouterr().out
    path = str(run / "exported" / "policy.onnx")
    obs = _obs(256)
    np.testing.assert_allclose(onnx_actions(path, obs), _mean(agent, obs), atol=1e-5, rtol=0)
    meta = {p.key: p.value for p in onnx.load(path).metadata_props}
    assert (meta["obs_dim"], meta["act_dim"], meta["is_recurrent"]) == (str(OBS), str(ACT), "false")
    source = json.loads(meta["source"])
    assert source["algorithm"] == "skrl.PPO" and source["checkpoint"] == ckpt and len(source["checkpoint_sha256"]) == 64

    out = tmp_path / "flight"
    export_cli.main([ckpt, "-o", str(out)])
    assert (out / "policy.onnx").exists()
    assert (out / "policy_params" / "env.yaml").read_text() == (run / "params" / "env.yaml").read_text()


def test_activation_widths_and_scaler_come_from_the_run(tmp_path):
    scaler = {"epsilon": 1e-3, "clip_threshold": 2.0}
    agent = _agent(widths=(64, 64), activation="tanh", scaler_kwargs=scaler)
    models = {"separate": False, "policy": {"network": [{"name": "net", "layers": [64, 64], "activations": "tanh"}],
                                            "output": "ACTIONS"}}
    run, ckpt = _run(tmp_path, agent, models=models, ppo={"state_preprocessor_kwargs": scaler})
    export_cli.main([ckpt, "--check", "512"])
    obs = _obs(256)
    np.testing.assert_allclose(onnx_actions(str(run / "exported" / "policy.onnx"), obs), _mean(agent, obs),
                               atol=1e-5, rtol=0)


def test_live_agent_matches_its_checkpoint(tmp_path):
    """train.py exports from runner.agent; the file must equal an export of the saved checkpoint."""
    agent = _agent()
    run, ckpt = _run(tmp_path, agent)
    live = export_cli.build_policy(export_cli.agent_checkpoint(agent), export_cli.read_agent_yaml(ckpt))
    saved = export_cli.build_policy(export_cli.read_checkpoint(ckpt), export_cli.read_agent_yaml(ckpt))
    obs = torch.as_tensor(_obs(64))
    with torch.no_grad():
        assert torch.equal(live(obs), saved(obs))


def test_loose_checkpoint_warns_and_uses_defaults(tmp_path):
    agent = _agent()
    ckpt = tmp_path / "best_agent.pt"
    agent.save(str(ckpt))
    with pytest.warns(UserWarning) as record:
        export_cli.main([str(ckpt), "--check", "256"])
    messages = " ".join(str(w.message) for w in record)
    assert "early policy" in messages and "no params/agent.yaml" in messages
    assert (tmp_path / "exported" / "policy.onnx").exists()


def test_unsupported_layouts_raise():
    with pytest.raises(NotImplementedError, match="not a skrl Gaussian MLP"):
        export_cli.policy_layers({"net.0.weight": torch.zeros(2, 2)})
    state = SharedPolicy(OBS, ACT).state_dict()
    with pytest.raises(NotImplementedError, match="only a feed-forward MLP"):
        export_cli.policy_layers(dict(state, **{"rnn.weight_ih_l0": torch.zeros(2, 2)}))
    with pytest.raises(NotImplementedError, match="tanh\\(ACTIONS\\)"):
        export_cli.policy_activation({"models": {"policy": {"network": [{"activations": "elu"}],
                                                            "output": "tanh(ACTIONS)"}}}, "elu")
    with pytest.raises(NotImplementedError, match="per-layer"):
        export_cli.policy_activation({"models": {"policy": {"network": [{"activations": ["elu", "tanh"]}]}}}, "elu")
