"""Train the five bundled difficulty levels with the general trainer.

    python train_levels.py          all five, in order
    python train_levels.py 4 5      only these

Edit LEVELS to change them. Levels are only recipes: nothing in the package knows them.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

from shengji_bot.model import BUNDLED, load_model
from shengji_bot.train.trainer import Config, Spec, Stop, train


@dataclass(frozen=True)
class Level:
    title: str
    spec: Spec
    generations: int
    rounds: int  # self-play rounds per generation
    parent: int | None = None  # start from this level's final population


LEVELS = {
    1: Level("Novice", Spec("level1", 1, (32,), (32,)), 2, 10_000),
    2: Level("Casual", Spec("level2", 2, (64, 64), (64, 32)), 4, 30_000),
    3: Level("Regular", Spec("level3", 3, (192, 192, 96), (128, 64)), 10, 80_000),
    4: Level("Expert", Spec("level4", 4, (256, 256, 128), (128, 64)), 30, 150_000),
    5: Level("Master", Spec("level5", 4, (256, 256, 128), (128, 64), worlds=24), 20, 150_000, 4),
}


def train_level(number: int, models: Path, runs: Path, *, fresh=False, **config) -> None:
    level = LEVELS[number]
    train(
        level.spec,
        Config(rounds=level.rounds, **config),
        Stop(generations=level.generations),
        models / f"{level.spec.name}.npz",
        runs=runs,
        # Practise against the two levels below as well.
        league=[load_model(LEVELS[n].spec.name, models) for n in range(max(1, number - 2), number)],
        start_from=LEVELS[level.parent].spec.name if level.parent else None,
        fresh=fresh,
    )


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("levels", type=int, nargs="*", help="default: all, in order")
    parser.add_argument("--models", type=Path, default=BUNDLED, help="where to save them")
    parser.add_argument("--runs", type=Path, default=Path("runs"), help="checkpoints and history")
    parser.add_argument("--device", default="auto", help="auto, cpu, mps or cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fresh", action="store_true", help="ignore existing checkpoints")
    args = parser.parse_args(argv)
    if unknown := set(args.levels) - set(LEVELS):
        parser.error(f"no such level: {', '.join(map(str, unknown))}")
    for number in sorted(set(args.levels or LEVELS)):
        train_level(
            number, args.models, args.runs, fresh=args.fresh, device=args.device, seed=args.seed
        )


if __name__ == "__main__":
    main()
