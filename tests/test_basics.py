import random
from itertools import pairwise

import numpy as np
import pytest

from shengji_bot import evaluate, styles
from shengji_bot.cards import parse_many
from shengji_bot.engine.agent import SEATS, Agent, Player, run_rounds
from shengji_bot.engine.basics import RULES, faults
from shengji_bot.engine.features import DIMS
from shengji_bot.engine.game import Table
from shengji_bot.engine.net import Net
from shengji_bot.model import load_model

# Cards worth nothing to fill a hand with: trumps, then clubs. Twos and spades are trumps.
FILLER = "3s 4s 6s 7s 8s 9s Js Qs 3s 4s 6s 7s 8s 9s Js Qs 3c 4c 6c 7c 8c 9c Jc"


def view_of(seat, text, landlord, **kw):
    hand = parse_many(text)
    hand += parse_many(FILLER)[: 25 - len(hand)]
    bids = [(landlord, 0, 1)]
    return Table.from_view(seat, hand, landlord=landlord, rank=0, suit=0, bids=bids, **kw)


def rated(view, tier=5):
    """{cards: rules broken}, for the plays that a bot would consider."""
    return {tuple(sorted(cards)): set(broken) for cards, broken in faults(view, tier)}


def one(text):
    return tuple(sorted(parse_many(text)))


def following(hand, *trick):
    """Seat 2 plays last, after its opponent 3, partner 0 and opponent 1."""
    view = view_of(2, hand, 3)
    for cards in trick:
        view.record(parse_many(cards))
    assert view.turn == 2 and len(view.trick) == 3
    return rated(view)


def test_a_partner_who_wins_gets_points_and_is_not_beaten():
    plays = following("4h 5h 10h Ah Kd", "3h", "Ah", "6h")
    assert plays[one("10h")] == set()
    assert plays[one("5h")] == plays[one("4h")] == {"feed"}
    # An ace does not beat the same ace that came first, so there it only fails to add points.
    assert plays[one("Ah")] == {"feed"}
    assert following("4h Ah", "3h", "Kh", "6h")[one("Ah")] == {"overtake"}


def test_points_of_trumps_may_win_the_trick_but_need_not():
    plays = following("Kc 5d 3d 10s", "3h", "Ah", "6h")
    assert plays[one("Kc")] == set() and plays[one("5d")] == {"feed"}
    assert plays[one("10s")] == {"overtake"} and plays[one("3s")] == {"feed", "overtake"}
    # Where everything beats the partner, points still count.
    plays = following("Kh Ah", "3h", "Jh", "6h")
    assert plays[one("Kh")] == set() and plays[one("Ah")] == {"feed"}
    # With nothing else to give, a trump ten brings points and is fine.
    plays = following("3d 4d 10s", "3h", "Ah", "6h")
    assert plays[one("10s")] == plays[one("3d")] == set() and plays[one("3s")] == {"overtake"}


def test_big_tricks_are_taken_and_others_get_nothing():
    plays = following("4h 5h Ah", "Kh", "3h", "6h")
    assert plays[one("Ah")] == set()
    assert plays[one("4h")] == {"take"} and plays[one("5h")] == {"take", "keep"}
    plays = following("4h 5h Qh", "Kh", "3h", "6h")
    assert plays[one("4h")] == plays[one("Qh")] == set() and plays[one("5h")] == {"keep"}
    assert following("4h 5h Ah", "Jh", "3h", "6h")[one("4h")] == set()  # nothing to win


def test_early_leads():
    view = view_of(0, "Ah 7h Kd 5d 8c 8c", 0, kitty=parse_many("3h 4h 6h 9h Jh 3d 4d 6d"))
    plays = rated(view)
    assert plays[one("Ah")] == set() and plays[one("8c 8c")] == set()
    assert plays[one("3s")] == {"trump", "winner"}
    assert plays[one("Kd")] == {"points", "winner"}


def test_a_throw_that_fails_counts_as_the_part_that_others_beat():
    view = view_of(0, "Ah 5d Kd Ac Ac Kc", 0, kitty=parse_many("3h 4h 6h 9h Jh 3d 4d 6d"))
    plays = rated(view)
    assert plays[one("5d Kd")] == {"points", "winner"}
    assert plays[one("Ac Ac Kc")] == set()  # only the king's own copy is as good


def test_partners_who_still_play_may_win_it():
    """Side by side partners happen when finding friends."""
    waiting, player = 0, Player(Agent("rules"), 1)
    for seed in range(150):
        table = Table(6, 3, True, seed=seed, landlord=0)
        while table.phase != "done":
            if table.phase == "play" and 0 < len(table.trick) < 5:
                broken = set().union(*(b for _, b in faults(table)))
                assert not broken & {"take", "keep"}
                waiting += 1
            player.act(table)
    assert waiting > 1000


def test_no_rule_when_nobody_knows_who_is_a_partner():
    seen = 0
    player = Player(Agent("rules"), 1)
    for seed in range(40):
        table = Table(5, 2, True, seed=seed, landlord=0)
        while table.phase != "done":
            if table.phase == "play" and table.trick and table.teams[table.turn] is None:
                assert not any(broken for _, broken in faults(table))
                seen += 1
            player.act(table)
    assert seen > 100


def test_rules_do_not_look_at_hidden_cards():
    rng, player, seen = random.Random(3), Player(Agent("rules"), 1), 0
    for seed in range(60):
        table = Table(rank=seed % 13, landlord=seed % 4, seed=seed)
        while table.phase != "done" and (table.phase != "play" or len(table.history) < seed % 40):
            player.act(table)
        me = table.turn
        hidden = [s for s in range(4) if s != me]
        pile = [c for s in hidden for c in table.hand(s)]
        kitty = table.kitty()
        if me != table.burier:
            pile += kitty
        rng.shuffle(pile)
        hands = [table.hand(s) for s in range(4)]
        for s in hidden:
            hands[s] = [pile.pop() for _ in hands[s]]
        other = table.with_hidden(hands, pile if me != table.burier else kitty)
        for tier in (1, 3, 5):
            assert faults(table, tier) == faults(other, tier)
        seen += any(broken for _, broken in faults(table))
    assert seen > 20


def rounds(agent, n=200, **kw):
    games = evaluate.sample_games(np.random.default_rng(1), n)
    seats = np.zeros((n, SEATS), np.int32)
    return run_rounds([agent], games, seats, 5, n * 240, 0, **kw)


def untrained(**kw):
    """A bot without good habits, whatever the bundled ones have learnt."""
    rng = np.random.default_rng(0)

    def net(*sizes):
        return Net(
            [
                (rng.normal(0, 0.3, (i, o)).astype(np.float32), rng.normal(0, 0.1, o))
                for i, o in pairwise(sizes)
            ]
        )

    play = net(DIMS["play_state"] + DIMS["play_action"], 16, 3)
    return Agent("net", play, net(DIMS["setup"], 8, 3), tier=4, **kw)


def test_what_breaking_a_rule_costs_is_taken_off_the_outcome():
    plain, charged = (rounds(untrained(slot=0, basics=b)) for b in (0, 0.1))
    assert (plain[2][0] == charged[2][0]).all()  # it does not change how a bot plays
    off = plain[2][1] - charged[2][1]
    np.testing.assert_allclose(off[:, 0], off[:, 1], atol=1e-6)
    assert off.min() > -1e-6 and off.max() <= 1 and 0.05 < (off[:, 0] > 0.01).mean() < 0.5


def test_habits():
    good = evaluate.habits(Agent("styled", style=styles.TRAINED, slot=0), None, 2000)
    bad = evaluate.habits(untrained(slot=0), styles.trained(), 2000)
    assert list(good) == list(bad) == list(RULES)
    assert all(n > 500 and kept > 0.9 for n, kept in good.values())
    assert all(bad[rule][1] < 0.5 for rule in ("winner", "take", "feed"))


def test_the_charge_must_make_sense():
    with pytest.raises(ValueError, match="basics"):
        load_model("level1").agent(basics=2)
