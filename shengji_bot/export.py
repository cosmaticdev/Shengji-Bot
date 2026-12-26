"""Write a model's weights in formats other tools read.

Weights are float32 and shaped (outputs, inputs), as in torch.nn.Linear. Each network is
a plain stack of linear layers with ReLU between them. It takes the byte features of
engine/features.pyx divided by 100 and returns the expected (win, levels, points) after an
action, each from -1 to 1. The bot plays the action with the best average, weighted by `goal`.
The number of inputs goes with `format` and `dims` in the metadata.
A belief network, if there is one, takes the state features alone and returns, for each of
58 card slots and 6 holders (the next five players, then the kitty), how much likelier than
chance it is that the holder has the card, as a logarithm.
"""

import json
import struct
from pathlib import Path

import numpy as np

from shengji_bot.model import Model


def state_dicts(model: Model) -> dict[str, dict[str, np.ndarray]]:
    """Per network, a state dict for nn.Sequential(Linear, ReLU, Linear, ..., Linear)."""
    out = {}
    for net, layers in model.networks().items():
        if layers:
            out[net] = {}
        for i, (w, b) in enumerate(layers):
            out[net][f"{2 * i}.weight"] = np.ascontiguousarray(w.T, np.float32)
            out[net][f"{2 * i}.bias"] = np.ascontiguousarray(b, np.float32)
    return out


def _safetensors(tensors: dict[str, np.ndarray], meta: dict, path: Path) -> None:
    header, at = {"__metadata__": {k: json.dumps(v) for k, v in meta.items()}}, 0
    for name, t in tensors.items():
        header[name] = {"dtype": "F32", "shape": t.shape, "data_offsets": [at, at + t.nbytes]}
        at += t.nbytes
    text = json.dumps(header).encode()
    text += b" " * (-len(text) % 8)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(text)) + text)
        for t in tensors.values():
            f.write(t.astype("<f4").tobytes())


def export(model: Model, path: str | Path) -> None:
    """Save as .npz (this project's own format), .safetensors or .pt (PyTorch)."""
    path = Path(path)
    nets = state_dicts(model)
    if path.suffix not in (".npz", ".safetensors", ".pt"):
        raise ValueError("export to a file ending in .npz, .safetensors or .pt")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".npz":
        model.save(path)
    elif path.suffix == ".safetensors":
        flat = {f"{net}.{k}": t for net, state in nets.items() for k, t in state.items()}
        _safetensors(flat, model.meta(), path)
    else:
        import torch

        tensors = {n: {k: torch.from_numpy(t) for k, t in s.items()} for n, s in nets.items()}
        torch.save(tensors | {"meta": model.meta()}, path)
