"""Command line: shengji train | compare | tournament | play | bench | export."""

import argparse
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from shengji_bot import evaluate
from shengji_bot.engine.agent import SEATS, Agent, run_rounds
from shengji_bot.engine.game import MAX_DECKS, MAX_PLAYERS, check_house
from shengji_bot.house import HouseRules, ranks_in
from shengji_bot.model import BUNDLED, UNTITLED, available, load_model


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
    fits = 4 <= key[0] <= MAX_PLAYERS and 1 <= key[1] <= min(key[0], MAX_DECKS)
    if mode not in ("", "ff") or not fits:
        raise argparse.ArgumentTypeError(
            f"4-{MAX_PLAYERS} players, from 1 deck to one per player, optionally -ff"
        )
    if key[0] % 2 and not key[2]:
        raise argparse.ArgumentTypeError("an odd number of players needs -ff")
    return key


def parse_house(text: str) -> HouseRules | str:
    try:
        return "mixed" if text == "mixed" else HouseRules.parse(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


def parse_time(text: str) -> float:
    """'90s', '45m', '2h' or '1h30m', in seconds."""
    match = re.fullmatch(r"(?:([\d.]+)h)?(?:([\d.]+)m)?(?:([\d.]+)s)?", text.lower())
    try:
        h, m, s = (float(x or 0) for x in match.groups())
        seconds = 3600 * h + 60 * m + s
    except (AttributeError, ValueError):
        seconds = 0
    if not seconds:
        raise argparse.ArgumentTypeError(f"write times like 90s, 45m or 1h30m, not {text!r}")
    return seconds


def cmd_train(args) -> int:
    try:
        from shengji_bot.train.trainer import CheckpointError, Config, Spec, Stop, train
    except ImportError:
        sys.exit("training needs PyTorch: pip install 'shengji-bot[train]'")
    if not (args.generations or args.time or args.total_rounds):
        sys.exit("say when to stop: --generations, --time or --total-rounds")
    if args.name in ("random", "rules") or not re.fullmatch(r"[\w-]+", args.name):
        sys.exit("a name has letters, digits, - and _, and is not 'random' or 'rules'")
    if args.worlds and args.tier < 4:
        sys.exit("search (--worlds) deals out unseen cards, which takes --tier 4")
    if args.belief_hidden and not args.worlds:
        sys.exit("--belief-hidden only helps search: give --worlds as well")
    spec = Spec(
        args.name,
        args.tier,
        tuple(args.hidden),
        tuple(args.setup_hidden),
        args.worlds,
        args.width,
        args.depth,
        tuple(args.belief_hidden),
        args.title,
    )
    config = Config(
        population=args.population, rounds=args.rounds, device=args.device, seed=args.seed
    )
    config.house = args.house
    if args.format:
        config.formats = {f: 1.0 for f in args.format}
    check_tables(config.house, config.formats)
    stop = Stop(args.generations, args.time, args.total_rounds)
    league = [load_model(n, args.models) for n in args.against]
    out = (args.models or BUNDLED) / f"{args.name}.npz"
    try:
        train(
            spec, config, stop, out,
            runs=args.runs, league=league, start_from=args.start_from, fresh=args.fresh,
        )  # fmt: skip
    except CheckpointError as error:
        sys.exit(str(error))
    except KeyboardInterrupt:
        sys.exit(
            f"\nstopped; run the same command to continue."
            f" The best bot so far is {args.runs / args.name / 'latest.npz'}"
        )
    return 0


def cmd_export(args) -> int:
    from shengji_bot.export import export

    model = load_model(args.model, args.models)
    if args.title is not None:
        model.name = args.title
    try:
        export(model, args.out)
    except (ValueError, ImportError) as error:
        sys.exit(str(error))
    print(model.summary(args.out))
    return 0


def entrant(name: str, models) -> Agent:
    return Agent(name) if name in ("random", "rules") else load_model(name, models).agent()


HOUSE_HELP = "page, site or mixed; or changes to them such as site,friends=2,power"


TITLE_HELP = f"display name, which the online game shows (default: {UNTITLED})"


def check_tables(house, formats) -> None:
    """Exit with a message if the house rules do not fit one of the tables."""
    for key in formats if house != "mixed" else ():
        try:
            check_house(house, *key, (ranks_in(house, key[1]).start,))
        except ValueError as error:
            sys.exit(f"--house does not fit {format_name(key)}: {error}; see --format")


def format_name(key: tuple[int, int, int]) -> str:
    return f"{key[0]}p{key[1]}d{'-ff' if key[2] else ''}"


def cmd_compare(args) -> int:
    agents = []
    for name in (args.a, args.b):
        if name in ("random", "rules"):
            agents.append(Agent(name))
        else:
            agents.append(load_model(name, args.models).agent(search=not args.no_search))
    formats = evaluate.EVERY if args.every_format else dict.fromkeys(args.format, 1.0)
    check_tables(args.house, formats)

    def progress(v):
        if sys.stderr.isatty():
            print(f"\r{v.total.rounds:,} rounds: {v.total}", end=" ", file=sys.stderr, flush=True)

    v = evaluate.settle(
        *agents, formats=formats, house=args.house, rounds=args.rounds,
        seconds=args.time, seed=args.seed, early=not args.full, progress=progress,
    )  # fmt: skip
    if sys.stderr.isatty():
        print(file=sys.stderr)
    t = v.total
    if len(formats) > 1:
        print(f"{'':>8}  {args.a} against {args.b}")
        for key, s in v.formats.items():
            print(f"{format_name(key):>8}  {s}")
        print()
    if v.settled:
        better, worse = (args.a, args.b) if t.levels > 0 else (args.b, args.a)
        rate = t.win_rate if t.levels > 0 else 1 - t.win_rate
        print(f"{better} is better than {worse}.")
        print(
            f"It wins {rate:.1%} of rounds and gains {abs(t.levels):.2f} levels per round", end=""
        )
    else:
        print("Too close to call: the difference could still be luck.")
        print(
            f"{args.a} wins {t.win_rate:.1%} of rounds and gains {t.levels:+.2f} levels per round",
            end="",
        )
    print(f" (± {evaluate.SURE * t.error:.2f}).")
    print(f"{t.rounds:,} rounds in {v.seconds:.0f} s; every deal was played twice, sides swapped.")
    return 0


def cmd_tournament(args) -> int:
    names = args.players or ["random", "rules", *available(args.models)]
    agents = [entrant(n, args.models) for n in names]
    formats = {args.format: 1.0}
    check_tables(args.house, formats)
    n, w = len(names), max(7, *map(len, names))
    wins = np.full((n, n), 0.5)
    with ThreadPoolExecutor(evaluate.threads()) as pool:
        for i in range(n):
            for j in range(i + 1, n):
                score = evaluate.compare(
                    agents[j],
                    agents[i],
                    args.rounds,
                    seed=args.seed,
                    formats=formats,
                    house=args.house,
                    pool=pool,
                )
                wins[j, i], wins[i, j] = score.win_rate, 1 - score.win_rate
                print(f"{names[j]:>{w}} vs {names[i]:<{w}} {score}", flush=True)
    print(
        f"\nRound win rate of row against column\n{'':>{w}} " + " ".join(f"{x:>{w}}" for x in names)
    )
    for i in range(n):
        cells = ("-".rjust(w) if i == j else f"{wins[i, j]:{w}.1%}" for j in range(n))
        print(f"{names[i]:>{w}} " + " ".join(cells))
    if n > 2:
        print("\nElo (from round wins)")
        for rating, name in sorted(zip(evaluate.elo(wins), names, strict=True), reverse=True):
            print(f"{name:>{w}} {rating:+6.0f}")
    return 0


def cmd_play(args) -> int:
    from shengji_bot.play import Terminal

    players, decks, ff = args.format
    if len(args.bots) not in (1, players - 1):
        raise SystemExit(f"name one bot, or one for each of the {players - 1} seats")
    agents = {n: entrant(n, args.models) for n in {*args.bots, args.hints or args.bots[0]}}
    seats = args.bots * (players - 1) if len(args.bots) == 1 else args.bots
    bots = [agents[n] for n in seats]
    adviser = agents[args.hints or args.bots[0]]
    if args.house == "mixed":
        raise SystemExit("choose fixed house rules to play by")
    try:
        game = Terminal(
            bots, players, decks, bool(ff), args.seed, adviser=adviser, house=args.house
        )
        game.match.deal(0)  # complains if the rules do not fit the table
    except ValueError as error:
        raise SystemExit(str(error)) from None
    game.run()
    return 0


def cmd_bench(args) -> int:
    agent = entrant(args.player, args.models)
    rng = np.random.default_rng(0)
    seats = np.zeros((args.rounds, SEATS), np.int32)
    games = evaluate.sample_games(rng, args.rounds)
    start = time.perf_counter()
    run_rounds([agent], games, seats, 0)
    one = args.rounds / (time.perf_counter() - start)
    workers = evaluate.threads()
    games = evaluate.sample_games(rng, args.rounds * workers)
    start = time.perf_counter()
    evaluate.play([agent], games, np.zeros((len(games), SEATS), np.int32), 0)
    every = len(games) / (time.perf_counter() - start)
    print(f"{args.player}: {one:,.0f} rounds/s on one thread, {every:,.0f} on {workers}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="shengji", description=__doc__)
    commands = parser.add_subparsers(required=True, metavar="command")

    def command(name, run, text):
        p = commands.add_parser(name, help=text, description=text)
        p.set_defaults(run=run)
        p.add_argument("--models", type=Path, help="folder of models (default: bundled)")
        return p

    def positive(text):
        if (value := int(text)) < 1:
            raise argparse.ArgumentTypeError("must be at least 1")
        return value

    p = command("train", cmd_train, "Train a bot by population-based self-play and keep it.")
    p.add_argument("name", help="saved as <models>/<name>.npz")
    p.add_argument("--title", default=UNTITLED, help=TITLE_HELP)
    stop = p.add_argument_group("when to stop (at least one; whichever comes first)")
    stop.add_argument("--generations", type=positive)
    stop.add_argument("--time", type=parse_time, help="training time, e.g. 45m or 1h30m")
    stop.add_argument("--total-rounds", type=positive, help="self-play rounds")
    bot = p.add_argument_group("the bot")
    bot.add_argument("--tier", type=int, choices=(1, 2, 3, 4, 5), default=4, help="4 counts cards")
    bot.add_argument("--hidden", type=positive, nargs="+", default=(256, 256, 128))
    bot.add_argument("--setup-hidden", type=positive, nargs="+", default=(128, 64))
    bot.add_argument("--worlds", type=int, default=0, help="deals to search per play, e.g. 24")
    bot.add_argument("--width", type=positive, default=5, help="plays to compare by search")
    bot.add_argument("--depth", type=int, default=0,
                     help="own plays to look ahead by search (default 0: to the end)")  # fmt: skip
    bot.add_argument("--belief-hidden", type=positive, nargs="+", default=(),
                     help="add a network that guesses hidden cards for search")  # fmt: skip
    p.add_argument("--population", type=positive, default=6)
    p.add_argument("--rounds", type=positive, default=150_000,
                   help="per generation, in steps of 4,000")  # fmt: skip
    p.add_argument("--against", nargs="+", default=(), metavar="MODEL", help="extra opponents")
    p.add_argument("--start-from", metavar="RUN", help="begin with another run's population")
    p.add_argument("--format", type=parse_format, nargs="+", help="e.g. 4p2d 5p2d-ff")
    p.add_argument("--house", type=parse_house, default="mixed", help=HOUSE_HELP)
    p.add_argument("--device", default="auto", help="default: any working GPU, else cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--runs", type=Path, default=Path("runs"), help="checkpoints and history")
    p.add_argument("--fresh", action="store_true", help="ignore existing checkpoints")

    p = command("compare", cmd_compare, "Decide which of two models is better.")
    p.add_argument("a", help="a model file or name, 'rules' or 'random'")
    p.add_argument("b")
    p.add_argument("--rounds", type=positive, default=20_000, help="at most (default 20,000)")
    p.add_argument("--time", type=parse_time, default=600, help="at most (default 10m)")
    p.add_argument("--full", action="store_true", help="do not stop as soon as it is clear")
    p.add_argument("--no-search", action="store_true", help="compare the networks alone: faster")
    kind = p.add_mutually_exclusive_group()
    kind.add_argument("--format", type=parse_format, nargs="+", default=[(4, 2, 0)])
    kind.add_argument("--every-format", action="store_true", help="4-8 players, 1-4 decks")
    p.add_argument("--house", type=parse_house, default="page", help=HOUSE_HELP)
    p.add_argument("--seed", type=int, default=0)

    p = command("tournament", cmd_tournament, "Rank bots against each other.")
    p.add_argument("players", nargs="*", help="models, 'rules' or 'random' (default: all)")
    p.add_argument("--rounds", type=positive, default=1000, help="rounds per pairing")
    p.add_argument("--house", type=parse_house, default="page", help=HOUSE_HELP)
    p.add_argument("--format", type=parse_format, default=(4, 2, 0))
    p.add_argument("--seed", type=int, default=0)

    p = command("play", cmd_play, "Play against bots in the terminal.")
    p.add_argument("bots", nargs="+", help="one model, or one per bot")
    p.add_argument("--hints", metavar="MODEL", help="who answers `hint` (default: the first bot)")
    p.add_argument("--format", type=parse_format, default=(4, 2, 0))
    p.add_argument("--house", type=parse_house, default="page", help=HOUSE_HELP)
    p.add_argument("--seed", type=int)

    p = command("bench", cmd_bench, "Measure self-play speed.")
    p.add_argument("player", nargs="?", default="rules")
    p.add_argument("--rounds", type=positive, default=500, help="rounds per thread")

    p = command("export", cmd_export, "Write a model's weights for other tools.")
    p.add_argument("model")
    p.add_argument("out", type=Path, help="a .safetensors, .pt or .npz file")
    p.add_argument("--title", help=TITLE_HELP.replace(UNTITLED, "keep the current one"))

    args = parser.parse_args(argv)
    try:
        return args.run(args)
    except FileNotFoundError as error:
        sys.exit(str(error))
    except KeyboardInterrupt:
        sys.exit("\nstopped")


if __name__ == "__main__":
    sys.exit(main())
