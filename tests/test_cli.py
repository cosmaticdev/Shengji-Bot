import random

import numpy as np
import pytest

from shengji_bot import evaluate
from shengji_bot.cards import name, names, parse
from shengji_bot.cli import main, parse_format, parse_time
from shengji_bot.engine.agent import Agent, Player
from shengji_bot.house import SITE, HouseRules
from shengji_bot.match import ACE, Match
from shengji_bot.model import BUNDLED
from shengji_bot.play import Terminal


def test_card_names_round_trip():
    assert [parse(name(c)) for c in range(54)] == list(range(54))
    assert parse("10h") == 21 and parse("bj") == 53
    for bad in ("", "1h", "10", "Kx", "h"):
        with pytest.raises(ValueError):
            parse(bad)


def test_match_runs_to_the_end():
    for kw in ({}, {"players": 5, "finding_friends": True}, {"house": SITE}):
        match, player, rounds = Match(**kw), Player(Agent("rules"), 1), 0
        while not match.winners:
            table = match.deal(seed=rounds)
            while table.phase != "done":
                player.act(table)
            match.score(table)
            rounds += 1
            assert rounds < 500
        last = ACE + 1 if "house" in kw else ACE  # the online game goes on to no-trump
        assert match.last == last
        # Winners start over at two, so that the match can go on.
        assert all(match.ranks[w] < last and match.laps[w] == 1 for w in match.winners)


def test_a_person_can_play(capsys):
    """Script seat 0 with the rule-based bot and garbage input."""
    helper = Player(Agent("rules"), 0)
    game = Terminal([Agent("rules")] * 3, seed=4)
    state = {"n": 0}

    def ask(prompt):
        state["n"] += 1
        table = state["table"]
        if state["n"] % 5 == 0:
            return "zz 99"
        if prompt.startswith("Bid"):
            return ""
        if prompt.startswith("Bury"):
            return " ".join(name(c) for c in table.hand(0)[: table.kitty_size])
        return " ".join(name(c) for c in helper.rank_plays(table)[0][0])

    game.ask = ask
    deal = game.match.deal
    game.match.deal = lambda seed: state.setdefault("table", deal(seed))
    game.round()
    out = capsys.readouterr().out
    assert "Ranks:" in out and "unknown card" in out


def test_formats():
    assert parse_format("4p2d") == (4, 2, 0) and parse_format("5p2d-ff") == (5, 2, 1)
    assert parse_format("4p1d") == (4, 1, 0) and parse_format("16p16d") == (16, 16, 0)
    for bad in ("4", "5p2d", "17p4d-ff", "4p5d", "4p0d", "3p1d", "4p2d-x"):
        with pytest.raises(Exception, match="deck|formats|-ff"):
            parse_format(bad)


def test_times():
    assert [parse_time(t) for t in ("90s", "45m", "1h30m", "0.5h")] == [90, 2700, 5400, 1800]
    for bad in ("", "10", "0m", "1d", "2 hours"):
        with pytest.raises(Exception, match="write times"):
            parse_time(bad)


def test_habits_command(capsys):
    main(["habits", "level1", "doubleup", "--rounds", "200"])
    out = capsys.readouterr().out
    assert "level1" in out and out.count("%") == 14


def test_train_and_export_commands(tmp_path, capsys):
    pytest.importorskip("torch")
    where = ["--models", str(tmp_path), "--runs", str(tmp_path / "runs")]
    small = "--population 2 --rounds 4000 --hidden 8 --setup-hidden 8 --device cpu --tier 1"
    with pytest.raises(SystemExit, match="when to stop"):
        main(["train", "mine", *where])
    with pytest.raises(SystemExit, match="name"):
        main(["train", "rules", "--time", "1s", *where])
    assert main(["train", "mine", "--time", "1s", *small.split(), *where]) == 0
    assert main(["bench", "mine", "--rounds", "5", "--models", str(tmp_path)]) == 0
    out = tmp_path / "mine.safetensors"
    assert main(["export", "mine", str(out), "--models", str(tmp_path)]) == 0 and out.exists()
    with pytest.raises(SystemExit, match="ending in"):
        main(["export", "mine", str(tmp_path / "mine.txt"), "--models", str(tmp_path)])


def test_tournament_and_bench_commands(capsys):
    assert main(["tournament", "random", "rules", "--rounds", "40"]) == 0
    assert "Round win rate" in capsys.readouterr().out
    assert main(["bench", "--rounds", "20"]) == 0
    assert "rounds/s" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["tournament", "9x"])


def test_a_person_can_play_by_every_rule(capsys):
    """Seat 0 steals the kitty, leads in unusual ways and ends rounds early."""
    helper, rng, texts = Player(Agent("rules"), 0), random.Random(0), ""
    for seed in range(60):
        players, decks = rng.choice([(4, 2), (4, 4), (5, 2), (6, 3), (7, 2)])
        house = HouseRules(
            steal=True, jacks=True, kitty=rng.choice([None, 0]), reinforce="overturn",
            rainbow=4, bombs="any", friend_cards="any", lowest=(2,), last_rank="no-trump",
        )  # fmt: skip
        ff = players % 2 == 1
        game = Terminal([Agent("rules")] * (players - 1), players, decks, ff, seed, house=house)
        game.match.ranks = [0, 3, 13, 5, 12, 7, 1][:players]
        tables, deal = [], game.match.deal
        game.match.deal = lambda seed, deal=deal, tables=tables: (
            tables.append(deal(seed)) or tables[0]
        )

        def ask(prompt, tables=tables):
            table = tables[0]
            if prompt.startswith("Lead them"):
                return "2"
            if prompt.startswith("Bid"):
                bids = table.bids() if "takes the kitty" in prompt else []
                return " ".join([name(bids[-1][0])] * bids[-1][1]) if bids else ""
            if table.phase == "play" and table.can_finish:
                return "end"
            did = helper.choose(table)[1]
            if table.phase == "call":
                return f"{name(did[0][0])} {did[0][1] + 1}"
            if table.phase == "play" and not table.trick:
                hand = table.hand(0)
                for suit in range(5):
                    cards = [c for c in hand if table.effective_suit(c) == suit]
                    cards = [c for c in cards if cards.count(c) > 1]
                    if cards and len(table.readings(cards)) > 1:
                        return " ".join(map(name, cards))
            return " ".join(map(name, did))

        game.ask = ask
        game.round()
        assert tables[0].result
        texts += capsys.readouterr().out
    assert texts.count("Ranks:") == 60 and "took the kitty" in texts and "  2: " in texts


def test_hints_come_from_the_adviser(capsys):
    """Not from whichever bot happens to sit in seat 1."""
    weak, strong = Agent("random"), Agent("rules")
    game = Terminal([weak] * 3, seed=1, adviser=strong)
    table = game.match.deal(1)
    player = Player(strong, 0)
    while table.phase != "play":
        player.act(table)
    game.hint(table)
    best = names(player.rank_plays(table)[0][0])
    assert capsys.readouterr().out.split("value")[0].strip() == best


def test_compare_command(capsys, tmp_path):
    files = [str(BUNDLED / f"level{n}.npz") for n in (1, 3)]
    assert main(["compare", *files, "--rounds", "4000"]) == 0
    out = capsys.readouterr().out
    assert f"{files[1]} is better than {files[0]}" in out and "sides swapped" in out
    # The same bot on both sides is exactly even, whatever the cards.
    assert main(["compare", files[0], files[0], "--rounds", "1000", "--every-format"]) == 0
    out = capsys.readouterr().out
    assert "Too close to call" in out and "50.0%" in out and "7p3d-ff" in out
    with pytest.raises(SystemExit, match="missing"):
        main(["compare", files[0], "missing.npz"])


def test_house_rules_that_do_not_fit_the_table():
    for args in (
        ["compare", "rules", "random", "--every-format", "--house", "friends=5"],
        ["tournament", "rules", "random", "--house", "kitty=105"],
        ["train", "bot", "--generations", "1", "--house", "no_small=2"],
        ["play", "rules", "--house", "step=22"],
    ):
        with pytest.raises(SystemExit, match="does not fit|points per level"):
            main(args)
    # With fixed teams nobody names friends, and ranks start from the lowest there is.
    for house in ("friends=5", "lowest=5/5"):
        assert main(["compare", "rules", "random", "--rounds", "40", "--house", house]) == 0


def test_settling_a_comparison():
    weak, strong = Agent("random"), Agent("rules")
    quick = evaluate.settle(weak, strong, rounds=100_000)
    assert quick.settled and quick.total.levels < 0 and quick.total.rounds < 20_000
    formats = {(4, 2, 0): 1, (5, 2, 1): 1}
    full = evaluate.settle(strong, weak, formats=formats, rounds=1200, early=False)
    assert full.total.rounds == 1200 and {s.rounds for s in full.formats.values()} == {600}
    assert full.total.levels == pytest.approx(np.mean([s.levels for s in full.formats.values()]))
    timed = evaluate.settle(strong, strong, rounds=10**9, seconds=0.3)
    assert timed.seconds < 5 and not timed.settled and timed.total.levels == 0
