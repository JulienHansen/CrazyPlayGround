"""Write a policy as the ONNX file that ``execution/`` flies (``common.utils.load_policy``).

The deploy contract, the same for every trainer:

* input ``obs``: float32 ``(B, obs_dim)`` raw observations; the observation normaliser is in the graph;
* output ``actions``: float32 ``(B, act_dim)`` deterministic actions (the Gaussian mean, not clamped);
* a recurrent policy also takes ``state_in`` and returns ``state_out`` (same shape, batch first);
  the runtime feeds ``state_out`` back and zeroes it at the start of a flight;
* metadata (``metadata_props``): ``obs_dim``, ``act_dim``, ``is_recurrent`` and ``source`` (JSON);
* dynamic batch, opset 18, one file (no external data).

Any runtime that reads ONNX (onnxruntime, the Rust crates ``ort`` and ``tract``, RKNN-Toolkit2) runs the
file. A trainer brings a torch twin of its policy (:class:`MLPPolicy` for feed-forward Gaussian
policies) and calls :func:`write_onnx`; see ``scripts/orcax/export.py`` and ``scripts/skrl/export.py``.

Needs numpy, torch, onnx and onnxscript (the exporter); :func:`onnx_actions` needs onnxruntime.
"""

import json
import os
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
import torch.nn as nn

OPSET = 18
OBS, ACTIONS, STATE_IN, STATE_OUT = "obs", "actions", "state_in", "state_out"

# the same functions as orcax.models.mlp.ACTIVATIONS and skrl's network activations
# (flax's gelu is the tanh approximation)
ACTIVATIONS = {
    "tanh": lambda: nn.Tanh(),
    "relu": lambda: nn.ReLU(),
    "elu": lambda: nn.ELU(),
    "gelu": lambda: nn.GELU(approximate="tanh"),
    "silu": lambda: nn.SiLU(),
}


class MLPPolicy(nn.Module):
    """Normaliser, then ``[Linear, activation] x n``, then the linear mean head.

    Args:
        obs_mean: ``(obs_dim,)`` normaliser mean.
        obs_denominator: ``(obs_dim,)`` normaliser denominator (``std + eps`` or ``sqrt(var + eps)``,
            as the trainer computes it).
        obs_clip: Clip of the normalised observation; ``None``: no clip.
        layers: ``(weight (out, in), bias (out,))`` per layer, the mean head last.
        activation: A key of :data:`ACTIVATIONS`.
    """

    is_recurrent = False

    def __init__(self, obs_mean: np.ndarray, obs_denominator: np.ndarray, obs_clip: float | None,
                 layers: Sequence[tuple[np.ndarray, np.ndarray]], activation: str):
        super().__init__()
        if activation not in ACTIVATIONS:
            raise ValueError(f"activation {activation!r} has no torch twin; expected one of {sorted(ACTIVATIONS)}")
        self.register_buffer("obs_mean", torch.tensor(np.array(obs_mean, dtype=np.float32)))
        self.register_buffer("obs_denominator", torch.tensor(np.array(obs_denominator, dtype=np.float32)))
        self.obs_clip = None if obs_clip is None else float(obs_clip)
        modules: list[nn.Module] = []
        for i, (weight, bias) in enumerate(layers):
            linear = nn.Linear(weight.shape[1], weight.shape[0])
            with torch.no_grad():
                linear.weight.copy_(torch.tensor(np.array(weight, dtype=np.float32)))
                linear.bias.copy_(torch.tensor(np.array(bias, dtype=np.float32)))
            modules.append(linear)
            if i < len(layers) - 1:
                modules.append(ACTIVATIONS[activation]())
        self.net = nn.Sequential(*modules)
        self.obs_dim = int(layers[0][0].shape[1])
        self.act_dim = int(layers[-1][0].shape[0])
        if self.obs_mean.shape != (self.obs_dim,) or self.obs_denominator.shape != (self.obs_dim,):
            raise ValueError(f"normaliser of shape {tuple(self.obs_mean.shape)} for a policy that reads "
                             f"{self.obs_dim} observations")

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        y = (obs - self.obs_mean) / self.obs_denominator
        if self.obs_clip is not None:
            y = y.clamp(-self.obs_clip, self.obs_clip)
        return self.net(y)


def write_onnx(path: str, module: nn.Module, obs_dim: int, act_dim: int, source: Mapping[str, Any],
               state_shape: Sequence[int] | None = None) -> dict:
    """Export ``module`` to ``path`` under the deploy contract, and its metadata to ``<path stem>.json``.

    Args:
        path: Output ``.onnx`` file.
        module: ``forward(obs) -> actions``, or ``forward(obs, state_in) -> (actions, state_out)``.
        obs_dim: Width of ``obs``.
        act_dim: Width of ``actions``.
        source: Provenance (trainer, checkpoint, run), stored as JSON.
        state_shape: Shape of the recurrent state without the batch dimension; ``None``: feed-forward.

    Returns:
        The metadata written into the file.
    """
    import onnx

    module = module.eval()
    batch = torch.export.Dim("batch", min=1)
    example = (torch.zeros(2, obs_dim),)
    names_in, names_out, dynamic = [OBS], [ACTIONS], {OBS: {0: batch}}
    if state_shape is not None:
        example += (torch.zeros(2, *state_shape),)
        names_in.append(STATE_IN)
        names_out.append(STATE_OUT)
        dynamic[STATE_IN] = {0: batch}
    with torch.no_grad():
        program = torch.onnx.export(module, example, input_names=names_in, output_names=names_out,
                                    dynamic_shapes=dynamic, opset_version=OPSET, dynamo=True, verbose=False)
    proto = program.model_proto
    got_in, got_out = [v.name for v in proto.graph.input], [v.name for v in proto.graph.output]
    if (got_in, got_out) != (names_in, names_out):
        raise RuntimeError(f"exported graph has inputs {got_in} and outputs {got_out}; expected {names_in}, {names_out}")
    meta = {"obs_dim": str(obs_dim), "act_dim": str(act_dim), "is_recurrent": str(state_shape is not None).lower(),
            "source": json.dumps(dict(source), sort_keys=True)}
    del proto.metadata_props[:]
    for key, value in meta.items():
        proto.metadata_props.add(key=key, value=value)
    onnx.checker.check_model(proto, full_check=True)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    onnx.save_model(proto, path, save_as_external_data=False)
    info = dict(source, obs_dim=obs_dim, act_dim=act_dim, is_recurrent=state_shape is not None,
                opset=OPSET, file=os.path.basename(path))
    with open(os.path.splitext(path)[0] + ".json", "w") as f:
        json.dump(info, f, indent=2, sort_keys=True)
    return meta


def onnx_actions(path: str, obs: np.ndarray) -> np.ndarray:
    """``actions`` of a feed-forward ONNX policy on ``obs`` ``(B, obs_dim)``, with onnxruntime on the CPU."""
    import onnxruntime as ort

    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    return session.run([ACTIONS], {OBS: np.asarray(obs, dtype=np.float32)})[0]
