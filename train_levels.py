"""Train the bundled difficulty levels with the general trainer.

    python train_levels.py          all of them, in order (level 6 takes hours)
    python train_levels.py 4 5      only these
    python train_levels.py --refine 0.3
                                    go on from the bundled ones for 0.3 times as long

Edit LEVELS to change them. Levels are only recipes: nothing in the package knows them.
"""

import argparse
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path

from shengji_bot.model import BUNDLED, load_model
from shengji_bot.train.trainer import CheckpointError, Config, Spec, Stop, train
from shengji_bot.train.view import pick_view
from shengji_bot.ui import use_utf8

HOUR = 3600


@dataclass(frozen=True)
class Level:
    title: str
    spec: Spec
    stop: Stop
    config: dict = field(default_factory=dict)  # changes to the trainer's defaults
    parent: int | None = None  # start from this level's final population


LEVELS = {
    1: Level("Novice", Spec("level1", 1, (32,), (32,)), Stop(6), dict(rounds=10_000)),
    2: Level("Casual", Spec("level2", 2, (64, 64), (64, 32)), Stop(12), dict(rounds=30_000)),
    3: Level(
        "Regular", Spec("level3", 3, (192, 192, 96), (128, 64)), Stop(30), dict(rounds=80_000)
    ),
    4: Level("Expert", Spec("level4", 4, (256, 256, 128), (128, 64)), Stop(100)),
    5: Level(
        "Master",
        Spec("level5", 4, (512, 256, 128), (128, 64), worlds=60, width=6, depth=2),
        Stop(100),
        parent=4,
    ),
    # Larger networks that remember who played what and guess who holds what, a shorter but
    # smarter look-ahead, and a long run in which the members share their experience.
    6: Level(
        "Grandmaster",
        Spec(
            "level6",
            tier=5,
            hidden=(1024, 512, 256),
            setup_hidden=(256, 128),
            worlds=100,
            width=8,
            depth=2,
            belief_hidden=(512, 256),
        ),
        Stop(seconds=10 * HOUR),
        dict(population=3, rounds=400_000, batch=4096, reuse=1.0, share_data=True),
        parent=5,
    ),
}


def shorten(stop: Stop, share: float) -> Stop:
    if stop.seconds:
        return Stop(seconds=stop.seconds * share)
    return Stop(max(1, round(stop.generations * share)))


def train_level(
    number: int, models: Path, runs: Path, *, fresh=False, view=None, refine=None, **config
) -> None:
    level = LEVELS[number]
    start = LEVELS[level.parent].spec.name if level.parent else None
    if refine:
        start = str(BUNDLED / f"{level.spec.name}.npz")
    train(
        replace(level.spec, title=f"Level {number} {level.title}"),
        Config(**(level.config | config)),
        shorten(level.stop, refine) if refine else level.stop,
        models / f"{level.spec.name}.npz",
        runs=runs,
        # Practise against the two levels below as well.
        league=[load_model(LEVELS[n].spec.name, models) for n in range(max(1, number - 2), number)],
        start_from=start,
        fresh=fresh,
        view=view,
    )


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("levels", type=int, nargs="*", help="default: all, in order")
    parser.add_argument("--models", type=Path, default=BUNDLED, help="where to save them")
    parser.add_argument("--runs", type=Path, default=Path("runs"), help="checkpoints and history")
    parser.add_argument("--device", default="auto", help="default: any working GPU, else cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--refine", type=float, metavar="SHARE", help="go on from the bundled level for this share"
        " of its usual training, instead of starting over",
    )  # fmt: skip
    parser.add_argument("--fresh", action="store_true", help="ignore existing checkpoints")
    parser.add_argument("--plain", action="store_true", help="a line per generation, no dashboard")
    args = parser.parse_args(argv)
    if unknown := set(args.levels) - set(LEVELS):
        parser.error(f"no such level: {', '.join(map(str, unknown))}")
    if args.refine is not None and args.refine <= 0:
        parser.error("--refine takes a number above 0, such as 0.3")
    use_utf8()
    settings = dict(fresh=args.fresh, refine=args.refine, device=args.device, seed=args.seed)
    try:
        for number in sorted(set(args.levels or LEVELS)):
            train_level(number, args.models, args.runs, view=pick_view(args.plain), **settings)
    except CheckpointError as error:
        sys.exit(str(error))
    except KeyboardInterrupt:
        sys.exit("\nstopped; run the same command to continue")


if __name__ == "__main__":
    main()
