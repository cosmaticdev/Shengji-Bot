"""The five difficulty levels, and loading and saving their trained models."""

import json
from dataclasses import asdict, dataclass, replace
from importlib import resources
from pathlib import Path

import numpy as np
from shengji_bot.engine.agent import Agent
from shengji_bot.engine.features import DIMS
from shengji_bot.engine.net import Net

FORMAT = 1  # bump when the features change meaning


@dataclass(frozen=True)
class Level:
    """What a level can perceive, how big its networks are and how long it trains.

    `tier` is the information tier of shengji_bot/engine/features.pyx: 4 counts cards.
    `worlds` is how many sampled deals the level plays out before each trick decision.
    `parent` is the level whose final population this one starts from, so its
    generations come on top of the parent's. The two must have the same shape.
    """

    number: int
    name: str
    tier: int
    hidden: tuple[int, ...]
    setup_hidden: tuple[int, ...]
    generations: int
    rounds: int  # self-play rounds per generation, over the whole population
    worlds: int = 0
    width: int = 5
    parent: int | None = None

    @property
    def counts_cards(self) -> bool:
        return self.tier >= 4


LEVELS = {
    level.number: level
    for level in (
        Level(1, "Novice", 1, (32,), (32,), 4, 20_000),
        Level(2, "Casual", 2, (64, 64), (64, 32), 12, 60_000),
        Level(3, "Regular", 3, (192, 192, 96), (128, 64), 20, 100_000),
        Level(4, "Expert", 4, (256, 256, 128), (128, 64), 30, 150_000),
        Level(5, "Master", 4, (256, 256, 128), (128, 64), 20, 150_000, worlds=24, parent=4),
    )
}


@dataclass
class Model:
    """Trained weights plus everything needed to play with them."""

    level: int
    tier: int
    play: list  # [(weights, biases)] per layer
    setup: list
    goal: tuple[float, float, float]
    worlds: int = 0
    width: int = 5
    info: dict | None = None  # how it was trained

    def agent(self, *, eps: float = 0.0, slot: int = -1, search: bool = True) -> Agent:
        return Agent(
            "net",
            Net(self.play),
            Net(self.setup),
            tier=self.tier,
            eps=eps,
            goal=self.goal,
            worlds=self.worlds if search else 0,
            width=self.width,
            slot=slot,
        )

    def save(self, path: str | Path) -> None:
        arrays = {}
        for name in ("play", "setup"):
            for i, (w, b) in enumerate(getattr(self, name)):
                arrays[f"{name}_w{i}"] = np.asarray(w, np.float16)
                arrays[f"{name}_b{i}"] = np.asarray(b, np.float16)
        meta = {k: v for k, v in asdict(replace(self, play=[], setup=[])).items()}
        meta |= {"format": FORMAT, "dims": DIMS}
        del meta["play"], meta["setup"]
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        with part.open("wb") as f:
            np.savez_compressed(f, meta=np.array(json.dumps(meta)), **arrays)
        part.replace(path)

    @classmethod
    def load(cls, path) -> "Model":
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            if meta.pop("format") != FORMAT or meta.pop("dims") != DIMS:
                raise ValueError(f"{path} was trained for a different version of the features")
            nets = {}
            for name in ("play", "setup"):
                layers = sum(k.startswith(f"{name}_w") for k in z.files)
                nets[name] = [
                    (z[f"{name}_w{i}"].astype(np.float32), z[f"{name}_b{i}"].astype(np.float32))
                    for i in range(layers)
                ]
        meta["goal"] = tuple(meta["goal"])
        return cls(**nets, **meta)


def model_path(level: int, models: str | Path | None = None) -> Path:
    root = Path(models) if models else Path(str(resources.files("shengji_bot"))) / "models"
    return root / f"level{level}.npz"


def load_level(level: int, models: str | Path | None = None) -> Model:
    if level not in LEVELS:
        raise ValueError(f"levels run from {min(LEVELS)} to {max(LEVELS)}")
    path = model_path(level, models)
    if not path.exists():
        raise FileNotFoundError(f"no model at {path}; run `shengji train --level {level}`")
    return Model.load(path)
