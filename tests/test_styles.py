import random

import numpy as np
import pytest

from shengji_bot import evaluate, styles
from shengji_bot.cards import parse_many
from shengji_bot.engine.agent import SEATS, Agent, Player, run_rounds
from shengji_bot.engine.game import Table
from shengji_bot.house import SITE
from shengji_bot.model import available, load_model


def finish(table, players):
    while table.phase != "done":
        players[table.turn % len(players)].act(table)  # the table rejects anything illegal
    return table.result


@pytest.mark.parametrize("config", [(4, 1, 0), (4, 2, 0), (5, 2, 1), (6, 3, 0), (8, 4, 1)])
def test_styles_play_every_table(config):
    rng = np.random.default_rng(1)
    players = [Player(styles.random_style(rng), i) for i in range(3)]
    for seed in range(20):
        landlord = seed % config[0] if seed % 3 else None
        assert finish(Table(*config[:2], bool(config[2]), seed % 13, landlord, seed), players)


def test_styles_play_by_any_house_rules():
    rng = np.random.default_rng(2)
    agents = [styles.trained(), styles.random_style(rng), Agent("random")]
    games = evaluate.sample_games(rng, 400, evaluate.MIXED, "mixed")
    seats = rng.integers(0, 3, (400, SEATS)).astype(np.int32)
    out, *_ = run_rounds(agents, games, np.ascontiguousarray(seats), 1)
    assert np.isfinite(out).all()


def test_the_trained_style_is_a_worthy_opponent():
    assert evaluate.compare(styles.trained(), Agent("rules"), 4000).win_rate > 0.65
    assert evaluate.compare(Agent("styled", style=styles.PLAIN), Agent("rules"), 4000).levels > 0


def test_styles_do_not_look_at_hidden_cards():
    rng, seen = random.Random(4), 0
    player, rules = Player(styles.trained(), 1), Player(Agent("rules"), 1)
    for seed in range(60):
        table = Table(rank=seed % 13, landlord=seed % 4, seed=seed)
        while table.phase != "done" and (table.phase != "play" or len(table.history) < seed):
            rules.act(table)
        if table.phase == "done":
            continue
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
        assert player.rank_plays(table) == player.rank_plays(other)
        seen += 1
    assert seen > 40


def landlord_with(text):
    """A landlord who has to bury 8 of 33 cards; twos and spades are trumps."""
    hand = parse_many(text)
    assert len(hand) == 33
    return Table.from_view(0, hand, phase="bury", landlord=0, suit=3, rank=0, bids=[(0, 39, 1)])


def test_burying_gets_rid_of_a_suit_and_keeps_pairs_and_points():
    side = "3h 4h 6h 7h 8h 9h 3d 4d 6d Ad Ad Kd Kd Qd Jd 5d"
    table = landlord_with(side + " Ac Kc 3s 4s 5s 6s 7s 8s 9s 10s Js Qs Ks As 2s 2h 2d")
    _, cards = Player(styles.trained(), 1).choose(table)
    assert set(parse_many("3h 4h 6h 7h 8h 9h")) <= set(cards)
    assert not set(parse_many("Ad Kd Ac Kc 5d")) & set(cards)


@pytest.mark.parametrize("name", [*available(), "rules", "doubleup"])
@pytest.mark.parametrize("house", [None, SITE])
def test_bots_bid_when_asked_the_way_a_website_does(name, house):
    """From one player's view, both while the cards are dealt and only afterwards."""
    agent = styles.scripted(name) or load_model(name).agent(search=False)
    player, rounds, bids = Player(agent, 1), 60, [0, 0]
    rules = {"house": house} if house else {}
    for late in (False, True):
        for seed in range(rounds):
            table = Table(rank=seed % 12, landlord=seed % 4, seed=seed, **rules)
            while table.phase == "draw":
                view = Table.from_view(
                    table.turn, table.hand(table.turn), phase="draw", rank=table.rank,
                    landlord=table.landlord, drawn=table.drawn, starter=table.deal[0], **rules,
                )  # fmt: skip
                bid = None if late and table.drawn < 100 else player.choose(view)[1]
                if bid:
                    assert bid in table.bids()
                    bids[late] += 1
                    break
                table.pass_bid()
    assert min(bids) > rounds * 0.6


def test_the_whole_kitty_is_planned_at_once():
    """Burying a card must not make the next one of its suit look cheaper."""
    player, rules, aces = Player(styles.trained(), 1), Player(Agent("rules"), 1), 0
    for seed in range(300):
        table = Table(rank=seed % 12, landlord=seed % 4, seed=seed)
        while table.phase == "draw":
            rules.act(table)
        # The same cards in any order of burying, and so from any point on.
        _, cards = player.choose(table)
        table.bury(cards[:3])
        assert player.choose(table)[1] == cards[3:]
        aces += sum(c < 52 and c % 13 == 12 and table.effective_suit(c) < 4 for c in cards)
    assert aces == 0
