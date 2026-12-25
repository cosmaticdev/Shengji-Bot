"""Trained models: weights plus what is needed to play with them."""

import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np

from shengji_bot.engine.agent import Agent
from shengji_bot.engine.features import DIMS, DIMS_3
from shengji_bot.engine.net import Net

BUNDLED = Path(__file__).parent / "models"
FORMAT = 4  # bump when the file layout or the meaning of the features changes
NETS = ("play", "setup", "belief")


def add_inputs(net: str, weights):
    """Give first-layer weights (..., inputs, outputs) from format 3 today's inputs.

    The new ones start at zero, so predictions stay the same. Works on arrays and tensors.
    """
    parts = {"play": ("play_state", "play_action"), "setup": ("setup",), "belief": ("play_state",)}
    old = [DIMS_3[p] for p in parts[net]]
    if weights.shape[-2] != sum(old):
        return weights
    new = [DIMS[p] for p in parts[net]]
    shape = (*weights.shape[:-2], sum(new), weights.shape[-1])
    if isinstance(weights, np.ndarray):
        out = np.zeros(shape, weights.dtype)
    else:
        out = weights.new_zeros(shape)
    a = b = 0
    for was, now in zip(old, new, strict=True):
        out[..., b : b + was, :] = weights[..., a : a + was, :]
        a, b = a + was, b + now
    return out


@dataclass
class Model:
    """`tier` is the information tier of engine/features.pyx: 4 counts cards.

    The networks predict how the round ends (win, levels, points), and `goal` says how much
    the bot cares about each. `worlds` is how many sampled deals it plays out before each
    decision (0: none), `width` how many plays it compares that way, and `depth` how many of
    its own choices it looks ahead (0: to the end of the round). `belief` is an optional
    network that makes the sampled deals realistic by guessing who holds what.
    """

    name: str
    tier: int
    play: list  # [(weights, biases)] per layer, weights shaped (inputs, outputs)
    setup: list
    goal: tuple[float, float, float]
    worlds: int = 0
    width: int = 5
    depth: int = 0
    info: dict | None = None  # how it was trained
    belief: list = field(default_factory=list)

    def agent(self, *, eps: float = 0.0, slot: int = -1, search: bool = True, **kw) -> Agent:
        return Agent(
            "net",
            Net(self.play),
            Net(self.setup),
            tier=self.tier,
            eps=eps,
            goal=self.goal,
            worlds=self.worlds if search else 0,
            width=self.width,
            depth=self.depth,
            belief=Net(self.belief) if search and self.worlds and self.belief else None,
            slot=slot,
            **kw,
        )

    def meta(self) -> dict:
        """Everything but the weights, ready for JSON."""
        meta = asdict(replace(self, **{net: [] for net in NETS}))
        return {k: v for k, v in meta.items() if k not in NETS} | {"format": FORMAT, "dims": DIMS}

    def tensors(self, dtype) -> dict[str, np.ndarray]:
        """The weights by name: play_w0, play_b0, play_w1, ..."""
        out = {}
        for net in NETS:
            for i, (w, b) in enumerate(getattr(self, net)):
                out[f"{net}_w{i}"] = np.ascontiguousarray(w, dtype)
                out[f"{net}_b{i}"] = np.ascontiguousarray(b, dtype)
        return out

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        with part.open("wb") as f:
            np.savez_compressed(
                f, meta=np.array(json.dumps(self.meta())), **self.tensors(np.float16)
            )
        part.replace(path)

    @classmethod
    def load(cls, path) -> "Model":
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            made = meta.pop("format"), meta.pop("dims")
            if made not in ((FORMAT, DIMS), (3, DIMS_3 | {"one": DIMS["one"]})):
                raise ValueError(f"{path} was made by a different version of shengji-bot")
            nets = {}
            for name in NETS:
                layers = sum(k.startswith(f"{name}_w") for k in z.files)
                nets[name] = [
                    (z[f"{name}_w{i}"].astype(np.float32), z[f"{name}_b{i}"].astype(np.float32))
                    for i in range(layers)
                ]
                if layers:
                    weights, bias = nets[name][0]
                    nets[name][0] = add_inputs(name, weights), bias
        meta["goal"] = tuple(meta["goal"])
        return cls(**nets, **meta)


def available(folder: str | Path | None = None) -> list[str]:
    """Names of the models in a folder (default: the bundled ones)."""
    return sorted(p.stem for p in Path(folder or BUNDLED).glob("*.npz"))


def load_model(name: str | Path, folder: str | Path | None = None) -> Model:
    """A model by name, or by the path of its .npz file."""
    path = Path(name)
    if path.suffix != ".npz":
        path = Path(folder or BUNDLED) / f"{name}.npz"
    if not path.exists():
        known = ", ".join(available(folder)) or "none"
        raise FileNotFoundError(f"no model at {path} (available: {known})")
    return Model.load(path)
