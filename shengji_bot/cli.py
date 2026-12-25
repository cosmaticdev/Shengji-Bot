"""Command line: shengji train | tournament | play | bench."""

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from shengji_bot import evaluate
from shengji_bot.engine.agent import Agent, run_rounds
from shengji_bot.levels import LEVELS, load_level


def parse_format(text: str) -> tuple[int, int, int]:
    """'4p2d' is four players with two decks; '5p2d-ff' plays finding friends."""
    body, _, mode = text.lower().partition("-")
    try:
        players, decks = body.removesuffix("d").split("p")
        key = int(players), int(decks), int(mode == "ff")
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"write formats like 4p2d or 5p2d-ff, not {text}"
        ) from None
    if mode not in ("", "ff") or not 4 <= key[0] <= 8 or not 2 <= key[1] <= 4:
        raise argparse.ArgumentTypeError("4-8 players, 2-4 decks, optionally -ff")
    if key[0] % 2 and not key[2]:
        raise argparse.ArgumentTypeError("an odd number of players needs -ff")
    return key


def cmd_train(args) -> int:
    try:
        from shengji_bot.train.trainer import CheckpointError, Config, train_level
    except ImportError:
        sys.exit("training needs PyTorch: pip install 'shengji-bot[train]'")
    config = Config(population=args.population, device=args.device, seed=args.seed)
    if args.format:
        config.formats = {f: 1.0 for f in args.format}
    for number in sorted(set(args.level or LEVELS)):
        level = LEVELS[number]
        level = replace(
            level,
            generations=args.generations or level.generations,
            rounds=args.rounds or level.rounds,
        )
        try:
            train_level(level, config, args.runs, args.models, resume=not args.fresh)
        except CheckpointError as error:
            sys.exit(str(error))
    return 0


def entrant(name: str, models) -> Agent:
    if name in ("random", "rules"):
        return Agent(name)
    if not name.isdigit():
        raise SystemExit(f"unknown player {name!r}: use a level number, 'rules' or 'random'")
    return load_level(int(name), models).agent()


def cmd_tournament(args) -> int:
    names = args.players or ["random", "rules", *map(str, LEVELS)]
    agents = [entrant(n, args.models) for n in names]
    formats = {args.format: 1.0}
    n = len(names)
    wins = np.full((n, n), 0.5)
    with ThreadPoolExecutor(evaluate.threads()) as pool:
        for i in range(n):
            for j in range(i + 1, n):
                score = evaluate.compare(
                    agents[j], agents[i], args.rounds, seed=args.seed, formats=formats, pool=pool
                )
                wins[j, i], wins[i, j] = score.win_rate, 1 - score.win_rate
                print(f"{names[j]:>7} vs {names[i]:<7} {score}", flush=True)
    print(f"\nRound win rate of row against column\n{'':>8}" + "".join(f"{x:>8}" for x in names))
    for i in range(n):
        cells = ("       -" if i == j else f"{wins[i, j]:8.1%}" for j in range(n))
        print(f"{names[i]:>8}" + "".join(cells))
    if n > 2:
        print("\nElo (from round wins)")
        for rating, name in sorted(zip(evaluate.elo(wins), names, strict=True), reverse=True):
            print(f"{name:>8} {rating:+6.0f}")
    return 0


def cmd_play(args) -> int:
    from shengji_bot.play import Terminal

    players, decks, ff = args.format
    levels = args.level or [3]
    if len(levels) not in (1, players - 1):
        raise SystemExit(f"give one level, or one for each of the {players - 1} bots")
    agents = {n: load_level(n, args.models).agent() for n in set(levels)}
    seats = levels * (players - 1) if len(levels) == 1 else levels
    bots = [agents[n] for n in seats]
    adviser = agents[max(levels)]
    Terminal(bots, players, decks, bool(ff), args.seed, adviser=adviser).run()
    return 0


def cmd_bench(args) -> int:
    agent = entrant(args.player, args.models)
    rng = np.random.default_rng(0)
    seats = np.zeros((args.rounds, 8), np.int32)
    games = evaluate.sample_games(rng, args.rounds)
    start = time.perf_counter()
    run_rounds([agent], games, seats, 0)
    one = args.rounds / (time.perf_counter() - start)
    workers = evaluate.threads()
    games = evaluate.sample_games(rng, args.rounds * workers)
    start = time.perf_counter()
    evaluate.play([agent], games, np.zeros((len(games), 8), np.int32), 0)
    every = len(games) / (time.perf_counter() - start)
    print(f"{args.player}: {one:,.0f} rounds/s on one thread, {every:,.0f} on {workers}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="shengji", description=__doc__)
    commands = parser.add_subparsers(required=True, metavar="command")

    def command(name, run, text):
        p = commands.add_parser(name, help=text, description=text)
        p.set_defaults(run=run)
        p.add_argument("--models", type=Path, help="folder of level*.npz (default: bundled)")
        return p

    def positive(text):
        if (value := int(text)) < 1:
            raise argparse.ArgumentTypeError("must be at least 1")
        return value

    p = command("train", cmd_train, "Train levels by population-based self-play.")
    p.add_argument("--level", type=int, nargs="+", choices=LEVELS, help="default: all, in order")
    p.add_argument("--generations", type=positive, help="override the level's own setting")
    p.add_argument("--rounds", type=positive, help="per generation, in steps of 4,000")
    p.add_argument("--population", type=positive, default=6)
    p.add_argument("--format", type=parse_format, nargs="+", help="e.g. 4p2d 5p2d-ff")
    p.add_argument("--device", default="auto", help="auto, cpu, mps or cuda")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--runs", type=Path, default=Path("runs"), help="checkpoints and history")
    p.add_argument("--fresh", action="store_true", help="ignore existing checkpoints")

    p = command("tournament", cmd_tournament, "Rank levels against each other.")
    p.add_argument("players", nargs="*", help="levels, 'rules' or 'random' (default: all)")
    p.add_argument("--rounds", type=positive, default=1000, help="rounds per pairing")
    p.add_argument("--format", type=parse_format, default=(4, 2, 0))
    p.add_argument("--seed", type=int, default=0)

    p = command("play", cmd_play, "Play against bots in the terminal.")
    p.add_argument("--level", type=int, nargs="+", choices=LEVELS, help="one, or one per bot")
    p.add_argument("--format", type=parse_format, default=(4, 2, 0))
    p.add_argument("--seed", type=int)

    p = command("bench", cmd_bench, "Measure self-play speed.")
    p.add_argument("player", nargs="?", default="rules")
    p.add_argument("--rounds", type=positive, default=500, help="rounds per thread")

    args = parser.parse_args(argv)
    try:
        return args.run(args)
    except FileNotFoundError as error:
        sys.exit(str(error))
    except KeyboardInterrupt:
        sys.exit("\nstopped")


if __name__ == "__main__":
    sys.exit(main())
