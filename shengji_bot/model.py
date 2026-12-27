"""Trained models: weights plus what is needed to play with them."""

import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np

from shengji_bot.engine.agent import Agent
from shengji_bot.engine.features import DIMS, OLD_DIMS
from shengji_bot.engine.net import Net

BUNDLED = Path(__file__).parent / "models"
FORMAT = 5  # bump when the file layout or the meaning of the features changes
UNTITLED = "Untitled"
NETS = ("play", "setup", "belief")


PARTS = {"play": ("play_state", "play_action"), "setup": ("setup",), "belief": ("play_state",)}


def _blocks(net: str, wide: dict, narrow: dict):
    """Where the inputs that both formats have lie in the first layer: (wide, narrow) slices."""
    a = b = 0
    for part in PARTS[net]:
        yield slice(a, a + narrow[part]), slice(b, b + narrow[part])
        a, b = a + wide[part], b + narrow[part]


def _inputs(net: str, dims: dict) -> int:
    return sum(dims[p] for p in PARTS[net])


def add_inputs(net: str, weights):
    """Give first-layer weights (..., inputs, outputs) from an earlier format today's inputs.

    The new ones start at zero, so predictions stay the same. Works on arrays and tensors.
    """
    for dims in OLD_DIMS.values():
        if weights.shape[-2] == _inputs(net, dims):
            break
    else:
        return weights
    shape = (*weights.shape[:-2], _inputs(net, DIMS), weights.shape[-1])
    if isinstance(weights, np.ndarray):
        out = np.zeros(shape, weights.dtype)
    else:
        out = weights.new_zeros(shape)
    for new, old in _blocks(net, DIMS, dims):
        out[..., new, :] = weights[..., old, :]
    return out


def added_inputs(net: str) -> np.ndarray:
    """Which inputs of a network came with the latest format, as a mask."""
    mask = np.ones(_inputs(net, DIMS), bool)
    for new, _ in _blocks(net, DIMS, OLD_DIMS[FORMAT - 1]):
        mask[new] = False
    return mask


@dataclass
class Model:
    """`tier` is the information tier of engine/features.pyx: 4 counts cards.

    The networks predict how the round ends (win, levels, points), and `goal` says how much
    the bot cares about each. `worlds` is how many sampled deals it plays out before each
    decision (0: none), `width` how many plays it compares that way, and `depth` how many of
    its own choices it looks ahead (0: to the end of the round). `belief` is an optional
    network that makes the sampled deals realistic by guessing who holds what.
    """

    name: str  # shown to people, by the online game for one; files have names of their own
    tier: int
    play: list  # [(weights, biases)] per layer, weights shaped (inputs, outputs)
    setup: list
    goal: tuple[float, float, float]
    worlds: int = 0
    width: int = 5
    depth: int = 0
    info: dict | None = None  # how it was trained
    belief: list = field(default_factory=list)

    @property
    def basics(self) -> float:
        """What training charged for straying from the rules of engine/basics.pyx.

        The networks have learnt it, but search has to be told.
        """
        return (self.info or {}).get("basics", 0.0)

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
            **(dict(basics=self.basics) | kw),
        )

    @property
    def params(self) -> int:
        """How many weights there are, in the format that `save` writes."""
        return sum(w.size + b.size for net in NETS for w, b in self.networks()[net])

    def networks(self) -> dict[str, list]:
        """The layers of each network as they are saved."""
        return self._as_saved()[1]

    def _as_saved(self) -> tuple[int, dict[str, list]]:
        """(format, networks), in the previous format if that loses nothing.

        That is so for models that have never seen the rules that came with the latest one, and
        lets programs that read the previous format use them.
        """
        nets = {net: getattr(self, net) for net in NETS}
        if any(layers and layers[0][0][added_inputs(n)].any() for n, layers in nets.items()):
            return FORMAT, nets
        for net, layers in nets.items():
            if layers:
                w, b = layers[0]
                nets[net] = [(w[~added_inputs(net)], b), *layers[1:]]
        return FORMAT - 1, nets

    def meta(self) -> dict:
        """Everything but the weights, ready for JSON."""
        made, _ = self._as_saved()
        dims = DIMS if made == FORMAT else OLD_DIMS[made] | {"one": DIMS["one"]}
        meta = asdict(replace(self, **{net: [] for net in NETS}))
        meta = {k: v for k, v in meta.items() if k not in NETS}
        meta["name"] = self.name.strip() or UNTITLED
        return meta | {"params": self.params, "format": made, "dims": dims}

    def tensors(self, dtype) -> dict[str, np.ndarray]:
        """The weights by name: play_w0, play_b0, play_w1, ..."""
        out = {}
        for net, layers in self.networks().items():
            for i, (w, b) in enumerate(layers):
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

    def summary(self, path: str | Path) -> str:
        """What the online game should show for a saved file."""
        name, size = self.name.strip() or UNTITLED, Path(path).stat().st_size
        return f"wrote {path}: {name!r}, {size:,} bytes, {self.params:,} parameters"

    @classmethod
    def load(cls, path) -> "Model":
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            made, dims = meta.pop("format"), meta.pop("dims")
            meta.pop("params", None)
            if {FORMAT: DIMS, **OLD_DIMS}.get(made, {}) | {"one": DIMS["one"]} != dims:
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
