"""Playing through one player's eyes, as a bot on a website has to."""

import random

import numpy as np
import pytest

from shengji_bot.engine.agent import Agent, Player
from shengji_bot.engine.features import state_features
from shengji_bot.engine.game import Table
from shengji_bot.engine.moves import candidates
from shengji_bot.house import PAGE, HouseRules, random_rules, ranks_in
from shengji_bot.model import load_model


def look(table, house, seat, bids, own_kitty=None):
    """The table as `seat` may describe it."""
    drawing = table.phase == "draw"
    return Table.from_view(
        seat, table.hand(seat), phase=table.phase, players=table.players,
        decks=table.decks, finding_friends=table.finding_friends, ranks=table.ranks,
        landlord=table.landlord, bids=bids, house=house,
        **(
            {"drawn": table.drawn, "starter": table.deal[0]} if drawing
            else {"suit": table.trump_suit, "burier": table.burier, "turned": table.turned_up}
        ),
        kitty=own_kitty,
        calls=[(card, nth) for card, nth, _ in table.calls] if table.phase == "play" else (),
    )  # fmt: skip


def random_table(rng, seed):
    players = rng.choice([4, 5, 6, 7, 8, 10, 13])
    decks = rng.choice([1, 2, 2, 3, 4])
    ff = players % 2 == 1 or rng.random() < 0.5
    house, rank = PAGE, rng.randrange(14)
    if rng.random() < 0.7:
        gen = np.random.default_rng(seed)
        row = random_rules(gen, np.array([players]), np.array([decks]), np.array([rank]))[0]
        house = HouseRules.from_row(row)
    if rank not in ranks_in(house, decks):
        rank = 13
    return Table(players, decks, ff, rank, rng.randrange(players), seed, house), house


def test_a_view_shows_everything_a_player_knows():
    """Bids, features, candidate plays and decisions are those at the real table."""
    rng, moves = random.Random(1), 0
    bots = [Agent("rules"), load_model("level4").agent()]
    for seed in range(150):
        (table, house), bids = random_table(rng, seed), []
        me, agent = rng.randrange(table.players), bots[seed % 2]
        helper, kitty, deal = Player(Agent("rules"), seed), None, table.deal
        while table.phase not in ("play", "done"):
            seat = table.turn
            if table.deal != deal:  # nobody bid, and the cards were dealt again
                deal, bids = table.deal, []
            if seat == me and not table.calls:  # friends are chosen together
                view = look(table, house, me, bids, kitty if table.phase == "steal" else None)
                assert view.phase == table.phase and view.hand(me) == table.hand(me)
                if table.phase in ("draw", "steal"):
                    assert sorted(view.bids()) == sorted(table.bids())
                assert Player(agent, 3).choose(view) == Player(agent, 3).choose(table)
            if table.phase == "bury":
                cards = helper.choose(table)[1]
                kitty = cards if seat == me else None
                table.bury(cards)
                continue
            phase, did = helper.act(table)
            if phase in ("draw", "steal") and did:
                bids.append((seat, *did))
        if table.phase == "done":
            continue
        view = look(table, house, me, bids, kitty)
        while table.phase == "play":
            seat = table.turn
            assert (view.turn, view.phase) == (seat, "play")
            assert (state_features(view, me, 5) == state_features(table, me, 5)).all(), seed
            if seat == me:
                assert view.hand(me) == table.hand(me)
                assert candidates(view) == candidates(table)
                assert Player(agent, 3).choose(view) == Player(agent, 3).choose(table)
                moves += 1
            cards = rng.choice(candidates(table))
            units = None
            if not table.trick and rng.random() < 0.5:
                units = rng.choice(table.readings(cards))
            led = table.play(cards, units)
            back = list(cards)
            for c in led:
                back.remove(c)
            assert view.record(led, back, units) == led
        assert view.phase == "done" and view.points == table.points
    assert moves > 1500


def test_a_view_rejects_what_cannot_be():
    hand = list(range(25))
    view = Table.from_view(0, hand, landlord=0, suit=1)
    assert view.turn == 0 and view.hand(0) == hand
    with pytest.raises(ValueError, match="record"):
        view.play([0])
    with pytest.raises(ValueError, match="number"):
        view.record([0], [1] * 30)
    view.record([0])
    view.record([0])  # the other two of spades
    with pytest.raises(ValueError, match="somebody else"):
        view.record([0])
    for kw in ({"phase": "lunch"}, {"bids": [(9, 0, 1)]}, {"suit": 4}, {"kitty": [30]}):
        with pytest.raises(ValueError):
            Table.from_view(0, hand, **({"landlord": 0, "suit": 1} | kw))
    with pytest.raises(ValueError, match="25 cards"):
        Table.from_view(0, hand[:-1], landlord=0, suit=1)
