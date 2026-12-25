import pytest

from shengji_bot.cards import name, names, parse
from shengji_bot.cli import main, parse_format, parse_time
from shengji_bot.engine.agent import Agent, Player
from shengji_bot.match import ACE, Match
from shengji_bot.play import Terminal


def test_card_names_round_trip():
    assert [parse(name(c)) for c in range(54)] == list(range(54))
    assert parse("10h") == 21 and parse("bj") == 53
    for bad in ("", "1h", "10", "Kx", "h"):
        with pytest.raises(ValueError):
            parse(bad)


def test_match_runs_to_the_end():
    for kw in ({}, {"players": 5, "finding_friends": True}):
        match, player, rounds = Match(**kw), Player(Agent("rules"), 1), 0
        while not match.winners:
            table = match.deal(seed=rounds)
            while table.phase != "done":
                player.act(table)
            match.score(table)
            rounds += 1
            assert rounds < 500
        assert all(match.ranks[w] == ACE for w in match.winners)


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
    for bad in ("4", "5p2d", "9p4d", "4p2d-x", "4p1d"):
        with pytest.raises(Exception, match="decks|formats|-ff"):
            parse_format(bad)


def test_times():
    assert [parse_time(t) for t in ("90s", "45m", "1h30m", "0.5h")] == [90, 2700, 5400, 1800]
    for bad in ("", "10", "0m", "1d", "2 hours"):
        with pytest.raises(Exception, match="write times"):
            parse_time(bad)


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
