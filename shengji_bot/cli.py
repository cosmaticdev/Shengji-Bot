"""Command line: shengji play | train | watch | compare | habits | tournament | bench | export."""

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
from shengji_bot.styles import SCRIPTED, scripted
from shengji_bot.ui import FAINT, GOLD, JADE, SKY, bar, rate_style, say, use_utf8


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
        from shengji_bot.train.view import pick_view
    except ImportError:
        sys.exit("training needs PyTorch: pip install 'shengji-bot[train]'")
    if not (args.generations or args.time or args.total_rounds):
        sys.exit("say when to stop: --generations, --time or --total-rounds")
    if args.name in SCRIPTED or not re.fullmatch(r"[\w-]+", args.name):
        sys.exit(f"a name has letters, digits, - and _, and is not one of {', '.join(SCRIPTED)}")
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
        population=args.population, rounds=args.rounds, device=args.device, seed=args.seed,
        basics=args.basics,
    )  # fmt: skip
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
            view=pick_view(args.plain),
        )  # fmt: skip
    except CheckpointError as error:
        sys.exit(str(error))
    except KeyboardInterrupt:
        sys.exit(
            f"\nstopped; run the same command to continue."
            f" The best bot so far is {args.runs / args.name / 'latest.npz'}"
        )
    return 0


def cmd_watch(args) -> int:
    from shengji_bot.train.view import find_run, watch

    try:
        watch(find_run(args.runs, args.name))
    except KeyboardInterrupt:
        pass  # only the view ends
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
    return scripted(name) or load_model(name, models).agent()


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
        agents.append(
            scripted(name) or load_model(name, args.models).agent(search=not args.no_search)
        )
    formats = evaluate.EVERY if args.every_format else dict.fromkeys(args.format, 1.0)
    check_tables(args.house, formats)

    live = sys.stderr.isatty()

    def progress(v):
        if live:
            print(f"\r{v.total.rounds:,} rounds: {v.total}", end=" ", file=sys.stderr, flush=True)

    v = evaluate.settle(
        *agents, formats=formats, house=args.house, rounds=args.rounds,
        seconds=args.time, seed=args.seed, early=not args.full, progress=progress,
    )  # fmt: skip
    if live:
        print(file=sys.stderr)
    t = v.total
    if len(formats) > 1:
        say(f"{'':>8}  {args.a} against {args.b}")
        for key, s in v.formats.items():
            say(f"{format_name(key):>8}  ", (str(s), rate_style(s.win_rate)))
        say()
    margin = f" (± {evaluate.SURE * t.error:.2f})."
    if v.settled:
        better, worse = (args.a, args.b) if t.levels > 0 else (args.b, args.a)
        rate = t.win_rate if t.levels > 0 else 1 - t.win_rate
        say((f"{better} is better than {worse}.", f"bold {JADE}"))
        say(f"It wins {rate:.1%} of rounds and gains {abs(t.levels):.2f} levels per round", margin)
    else:
        say(("Too close to call: the difference could still be luck.", f"bold {GOLD}"))
        say(
            f"{args.a} wins {t.win_rate:.1%} of rounds and gains {t.levels:+.2f} levels per round",
            margin,
        )
    say(
        (f"{t.rounds:,} rounds in {v.seconds:.0f} s; every deal was played twice, sides swapped.",
         FAINT)
    )  # fmt: skip
    return 0


HABITS = {
    "trump": "early lead: no single trump that others can beat",
    "winner": "early lead: a sure winner in a fresh suit, or a combination",
    "points": "early lead: no single 5, 10 or K that others can beat",
    "take": "opponents win 10+ points: take the trick",
    "feed": "partner wins: give the most points",
    "overtake": "partner wins: do not beat them for nothing",
    "keep": "opponents win: give the fewest points",
}


def cmd_habits(args) -> int:
    names = args.players or [*available(args.models), "doubleup"]
    formats = {args.format: 1.0}
    check_tables(args.house, formats)
    rows = []
    for name in names:
        agent = scripted(name, slot=0)
        if not agent:
            agent = load_model(name, args.models).agent(slot=0, search=args.search)
        rows.append(
            evaluate.habits(
                agent, rounds=args.rounds, seed=args.seed, formats=formats, house=args.house
            )
        )
    wide, w = max(map(len, HABITS.values())), max(7, *map(len, names))
    say(("How often bots keep to the basics", "bold"))
    say(" " * wide, "  ", (" ".join(f"{n:>{w}}" for n in names), FAINT))
    for rule, about in HABITS.items():
        shares = [row[rule][1] for row in rows]
        say(f"{about:<{wide}}  ", (" ".join(f"{x:{w}.1%}" for x in shares), JADE))
    return 0


def cmd_tournament(args) -> int:
    names = args.players or [*SCRIPTED, *available(args.models)]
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
                say(
                    f"{names[j]:>{w}} vs {names[i]:<{w}} ", (str(score), rate_style(score.win_rate))
                )
    say()
    say(("Round win rate of row against column", "bold"))
    say(" " * w, " ", (" ".join(f"{x:>{w}}" for x in names), FAINT))
    for i in range(n):
        cells = [
            (f"{'-':>{w}} ", FAINT) if i == j else (f"{wins[i, j]:{w}.1%} ", rate_style(wins[i, j]))
            for j in range(n)
        ]
        say(f"{names[i]:>{w}} ", *cells)
    if n > 2:
        say()
        say(("Elo (from round wins)", "bold"))
        ratings = evaluate.elo(wins)
        low, spread = min(ratings), max(1e-9, max(ratings) - min(ratings))
        for rating, name in sorted(zip(ratings, names, strict=True), reverse=True):
            say(f"{name:>{w}} {rating:+6.0f}  ", bar((rating - low) / spread, 30))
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
    say(
        (args.player, "bold"), ": ", (f"{one:,.0f}", SKY), " rounds/s on one thread, ",
        (f"{every:,.0f}", f"bold {JADE}"), f" on {workers}",
    )  # fmt: skip
    return 0


OVERVIEW = """examples:
  shengji play level3                    play a match against three level 3 bots
  shengji compare old.npz new.npz        find out which model is better
  shengji train mybot --time 2h          train a bot of your own
  shengji watch                          follow a run that trains in another window

Models are names of bundled ones (level1 to level6), .npz files, or 'rules',
'doubleup' or 'random'.
Every command explains its options: shengji COMMAND --help"""


def positive(text: str) -> int:
    if (value := int(text)) < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def share(text: str) -> float:
    if not 0 <= (value := float(text)) <= 1:
        raise argparse.ArgumentTypeError("must be from 0 to 1")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="shengji",
        description="Bots for the card game Shengji that teach themselves to play.",
        epilog=OVERVIEW,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    commands = parser.add_subparsers(metavar="COMMAND")

    def command(name, run, text):
        p = commands.add_parser(name, help=text, description=text)
        p.set_defaults(run=run)
        return p

    def models(p):
        p.add_argument(
            "--models",
            type=Path,
            metavar="DIR",
            help="where models are (default: the bundled ones)",
        )

    def runs(p):
        p.add_argument(
            "--runs",
            type=Path,
            default=Path("runs"),
            metavar="DIR",
            help="where checkpoints and histories are (default: runs)",
        )

    def rules(p, default="page"):
        p.add_argument(
            "--house",
            type=parse_house,
            default=default,
            metavar="RULES",
            help="page, site or mixed; or changes such as site,friends=2,power"
            f" (default: {default})",
        )

    def table(p):
        p.add_argument(
            "--format",
            type=parse_format,
            default=(4, 2, 0),
            metavar="TABLE",
            help="such as 6p3d, or 5p2d-ff to find friends (default: 4p2d)",
        )

    def seed(p, default=0):
        text = "random" if default is None else default
        p.add_argument("--seed", type=int, default=default, help=f"for the cards (default: {text})")

    p = command("play", cmd_play, "Play against bots in the terminal.")
    p.add_argument("bots", nargs="+", metavar="BOT", help="one model for all, or one per bot")
    p.add_argument("--hints", metavar="BOT", help="who answers `hint` (default: the first bot)")
    table(p)
    rules(p)
    seed(p, None)
    models(p)

    p = command("train", cmd_train, "Train a bot by self-play and keep the best one.")
    p.add_argument("name", help="saved as NAME.npz among the models")
    p.add_argument(
        "--title",
        default=UNTITLED,
        help=f"display name, which the online game shows (default: {UNTITLED})",
    )
    g = p.add_argument_group("when to stop (at least one; the first one reached counts)")
    g.add_argument("--time", type=parse_time, help="training time, such as 45m or 1h30m")
    g.add_argument("--generations", type=positive, metavar="N")
    g.add_argument("--total-rounds", type=positive, metavar="N", help="self-play rounds")
    g = p.add_argument_group("the bot")
    g.add_argument(
        "--tier",
        type=int,
        choices=(1, 2, 3, 4, 5),
        default=4,
        help="what it may know: 4 counts cards, 5 also who played them (default: 4)",
    )
    g.add_argument(
        "--hidden",
        type=positive,
        nargs="+",
        default=(256, 256, 128),
        metavar="N",
        help="layers of the network for cards (default: 256 256 128)",
    )
    g.add_argument(
        "--setup-hidden",
        type=positive,
        nargs="+",
        default=(128, 64),
        metavar="N",
        help="layers of the network for bids and the kitty (default: 128 64)",
    )
    g.add_argument(
        "--worlds",
        type=int,
        default=0,
        metavar="N",
        help="deals to search per play, such as 24 (default: no search)",
    )
    g.add_argument(
        "--width",
        type=positive,
        default=5,
        metavar="N",
        help="plays that search compares (default: 5)",
    )
    g.add_argument(
        "--depth",
        type=int,
        default=0,
        metavar="N",
        help="own plays that search looks ahead (default: to the end)",
    )
    g.add_argument(
        "--belief-hidden",
        type=positive,
        nargs="+",
        default=(),
        metavar="N",
        help="add a network with these layers that guesses hidden cards for search",
    )
    g = p.add_argument_group("practice")
    g.add_argument(
        "--population",
        type=positive,
        default=6,
        metavar="N",
        help="networks per generation (default: 6)",
    )
    g.add_argument(
        "--rounds",
        type=positive,
        default=150_000,
        metavar="N",
        help="per generation, in steps of 4,000 (default: 150,000)",
    )
    g.add_argument("--against", nargs="+", default=(), metavar="BOT", help="more opponents")
    g.add_argument(
        "--start-from", metavar="RUN", help="begin with another run's population, or an .npz file"
    )
    g.add_argument(
        "--basics",
        type=share,
        default=0.15,
        metavar="X",
        help="charge for straying from the basics of team play, 0-1 (default: 0.15)",
    )
    g.add_argument(
        "--format",
        type=parse_format,
        nargs="+",
        metavar="TABLE",
        help="such as 4p2d 5p2d-ff (default: all)",
    )
    rules(g, "mixed")
    g = p.add_argument_group("the run")
    g.add_argument("--device", default="auto", help="default: any working GPU, else cpu")
    g.add_argument("--seed", type=int, default=0, help="for everything random (default: 0)")
    g.add_argument("--fresh", action="store_true", help="ignore checkpoints and start over")
    g.add_argument("--plain", action="store_true", help="a line per generation, no dashboard")
    models(g)
    runs(g)

    p = command("watch", cmd_watch, "Follow a run that trains in another window.")
    p.add_argument("name", nargs="?", help="default: the run that trained last")
    runs(p)

    p = command("compare", cmd_compare, "Find out which of two models is better.")
    p.add_argument("a", metavar="A", help="a model name or file, 'rules', 'doubleup' or 'random'")
    p.add_argument("b", metavar="B")
    p.add_argument(
        "--rounds", type=positive, default=20_000, metavar="N", help="at most (default: 20,000)"
    )
    p.add_argument("--time", type=parse_time, default=600, help="at most (default: 10m)")
    p.add_argument("--full", action="store_true", help="go on when the answer is clear")
    p.add_argument("--no-search", action="store_true", help="the networks alone, far faster")
    kind = p.add_mutually_exclusive_group()
    kind.add_argument(
        "--format",
        type=parse_format,
        nargs="+",
        default=[(4, 2, 0)],
        metavar="TABLE",
        help="such as 4p2d 5p2d-ff (default: 4p2d)",
    )
    kind.add_argument("--every-format", action="store_true", help="4-8 players, 1-4 decks")
    rules(p)
    seed(p)
    models(p)

    p = command("habits", cmd_habits, "See how often bots keep to the basics of team play.")
    p.add_argument("players", nargs="*", metavar="BOT", help="default: all of them")
    p.add_argument(
        "--rounds", type=positive, default=4000, metavar="N", help="per bot (default: 4,000)"
    )
    p.add_argument("--search", action="store_true", help="let bots search, far slower")
    table(p)
    rules(p)
    seed(p)
    models(p)

    p = command("tournament", cmd_tournament, "Rank bots against each other.")
    p.add_argument("players", nargs="*", metavar="BOT", help="default: all of them")
    p.add_argument(
        "--rounds", type=positive, default=1000, metavar="N", help="per pairing (default: 1,000)"
    )
    table(p)
    rules(p)
    seed(p)
    models(p)

    p = command("bench", cmd_bench, "Measure how fast a bot plays.")
    p.add_argument("player", nargs="?", default="rules", metavar="BOT", help="default: rules")
    p.add_argument(
        "--rounds", type=positive, default=500, metavar="N", help="per thread (default: 500)"
    )
    models(p)

    p = command("export", cmd_export, "Write a model for other tools, or rename it.")
    p.add_argument("model", metavar="MODEL")
    p.add_argument("out", type=Path, metavar="FILE", help="ending in .safetensors, .pt or .npz")
    p.add_argument("--title", help="a new display name")
    models(p)
    return parser


def main(argv=None) -> int:
    use_utf8()
    parser = build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "run"):
        parser.print_help()
        return 0
    try:
        return args.run(args)
    except FileNotFoundError as error:
        sys.exit(str(error))
    except KeyboardInterrupt:
        sys.exit("\nstopped")


if __name__ == "__main__":
    sys.exit(main())
