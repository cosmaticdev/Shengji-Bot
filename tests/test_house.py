"""House rules: the options of the online game."""

import random

import numpy as np
import pytest
from test_game import BJ, SJ, C, D, H, S, deal, play_out, points

from shengji_bot.engine.agent import SEATS, Agent, run_rounds
from shengji_bot.engine.features import DIMS, OLD_DIMS, play_features, state_features
from shengji_bot.engine.game import Table, levels_for
from shengji_bot.engine.moves import candidates
from shengji_bot.evaluate import EVERY, sample_games
from shengji_bot.house import COLUMNS, PAGE, SITE, HouseRules, random_rules, ranks_in
from shengji_bot.match import Match


def rules_for(seed, players, decks):
    rng = np.random.default_rng(seed)
    return random_rules(rng, np.array([players]), np.array([decks]))[0].tolist()


def test_parsing():
    assert HouseRules.parse("page") == PAGE and HouseRules.parse("site") == SITE
    rules = HouseRules.parse("site,friends=2,power,bonus=off,kitty_bid=rank,throw-penalty")
    assert rules == HouseRules(
        2, power=True, uncapped=True, kitty_bid="rank", throw_penalty=True, last_rank="no-trump"
    )
    assert HouseRules.parse("kitty=12") == HouseRules(kitty=12)
    assert HouseRules.parse("friend-cards=not-highest").friend_cards == "not-highest"
    assert HouseRules.parse("lowest=5/6,kitty=0") == HouseRules(lowest=(3, 4), kitty=0)
    assert HouseRules.parse("kitty=usual").kitty is None
    for bad in ("nonsense", "power=maybe", "bidding=highest", "friends=x", "lowest=1", "rainbow=2"):
        with pytest.raises(ValueError):
            HouseRules.parse(bad)
    for seed in range(50):
        house = HouseRules.from_row(rules_for(seed, 6, 3))
        assert HouseRules.from_row(house.row()) == house
    # Every default is 0, so that old rows and the rules of the page are plain zeros.
    assert not any(PAGE.row())


@pytest.mark.parametrize("players,decks,ff", list(EVERY))
def test_random_house_rules_hold_together(players, decks, ff):
    rng = random.Random(players * 100 + decks * 10 + ff)
    for seed in range(20):
        house = HouseRules.from_row(rules_for(seed, players, decks))
        landlord = rng.choice([None, rng.randrange(players)])
        table = Table(
            players, decks, bool(ff), rng.choice(ranks_in(house, decks)), landlord, seed, house
        )
        if house.friend_cards == "plain":
            play_out(table, rng)
        else:
            play_out_with_calls(table, rng)
        played = [c for _, cards in table.history for c in cards]
        assert sorted(played + table.kitty()) == table.deck
        assert sum(table.points) + points(table.kitty()) == points(table.deck)
        assert house.kitty in (None, table.kitty_size)
        side = {"attack": 1, "defend": -1}
        attack = sum(p for p, t in zip(table.points, table.teams, strict=True) if t == "attack")
        fines = sum(f * side[t] for f, t in zip(table.fines, table.teams, strict=True))
        result = table.result
        assert result["attack_points"] == attack + result["kitty_bonus"] - fines
        assert not any(table.fines) or house.throw_penalty
        named = house.friends or players // 2 - 1
        small = ff and result["defended"] and table.teams.count("defend") < named + 1
        levels = levels_for(result["attack_points"], decks, house=house)
        assert result["levels"] == levels + bool(house.bonus and small)


def play_out_with_calls(table, rng):
    while table.phase in ("draw", "bury", "steal"):
        if table.phase != "bury":
            table.pass_bid()
        else:
            table.bury(rng.sample(table.hand(table.turn), table.kitty_size))
    while table.phase == "call":
        try:
            table.call(rng.randrange(54), rng.randrange(table.decks))
        except ValueError:
            pass
    play_out(table, rng)


def test_kitty_multiplied_by_a_power_of_two():
    hands = ([H + 5] * 3, [H + 7] * 3, [H + 1] * 3, [H + 2] * 3)
    for house, times in ((PAGE, 6), (HouseRules(power=True), 8)):
        t = deal(*hands, kitty=[C + 8, C + 3], decks=3, house=house)
        for hand in hands:
            t.play(hand)
        assert t.result["kitty_bonus"] == 15 * times


@pytest.mark.parametrize("thrower", [0, 1])
def test_failed_throws_cost_ten_points(thrower):
    # Seat 0 leads and defends; seat 1 leads the second trick of its round and attacks.
    house = HouseRules(throw_penalty=True, uncapped=True)
    if thrower == 0:
        t = deal([H + 12, H + 5], [C + 1, C + 2], [H + 6, C + 4], [C + 5, C + 6], house=house)
        assert t.play([H + 12, H + 5]) == [H + 5]
        assert t.attack_points == 10
    else:
        t = deal([H + 0, C + 1, C + 2], [H + 12, D + 12, D + 5], [H + 1, D + 6, C + 4],
                 [H + 2, C + 5, C + 6], suit=0, rank=3, house=house)  # fmt: skip
        for cards in ([H + 0], [H + 12], [H + 1], [H + 2]):
            t.play(cards)
        assert t.play([D + 12, D + 5]) == [D + 5]
        assert t.attack_points == -10
        assert t.fines == [0, 10, 0, 0]


def test_levels_without_a_limit():
    assert [levels_for(p, 2, True) for p in (-40, -5, 0, 5, 80, 120, 200, 240, 400)] == [
        4, 3, 3, 2, 0, -1, -3, -4, -8,
    ]  # fmt: skip


def test_bonus_for_defending_short_handed():
    # The friend card is the leader's own, so one player defends alone against four.
    hands = (
        [H + 12, C + 1], [H + 1, C + 2], [H + 2, C + 3], [H + 4, C + 4], [H + 5, C + 5],
    )  # fmt: skip
    results = []
    for house in (PAGE, HouseRules(bonus=True)):
        t = deal(*hands, calls=[(H + 12, 0)], house=house)
        for i in range(2):
            for hand in hands:
                t.play([hand[i]]) if t.turn is not None else None
            if i == 0:
                assert t.trick_winner == 0
        results.append(t.result)
    assert results[0]["defended"] and results[1]["levels"] == results[0]["levels"] + 1


def test_a_team_member_playing_the_friend_card():
    # Seat 0 plays the first ace itself, seat 2 the second one.
    hands = (
        [H + 12, H + 12], [H + 1, H + 2], [H + 5, H + 6], [H + 4, H + 7], [H + 8, H + 9],
        [H + 10, H + 11],
    )  # fmt: skip
    for house, left in ((PAGE, 0), (HouseRules(single_join=True), 1)):
        t = deal(*hands, calls=[(H + 12, 0), (D + 12, 0)], house=house)
        for hand in hands:
            t.play(hand[:1])
        assert sum(seat is None for _, _, seat in t.calls) == 1 + left


def test_which_cards_may_name_a_friend():
    hands = [[C + 1 + i] for i in range(5)]

    def allowed(kind, rank=0):
        ok = []
        for card in range(54):
            try:
                deal(*hands, rank=rank, calls=[(card, 0)], house=HouseRules(friend_cards=kind))
                ok.append(card)
            except ValueError:
                pass
        return set(ok)

    plain = {c for c in range(H, 52) if c % 13}
    assert allowed("plain") == plain
    assert allowed("any") == set(range(54))
    assert allowed("not-highest") == {c for c in plain if c % 13 != 12}
    assert allowed("no-points") == {c for c in plain if c % 13 not in (3, 8, 11)}
    # At rank ace the king is the highest plain card, and is allowed as a point card.
    assert not any(c % 13 == 11 for c in allowed("not-highest", rank=12))
    assert any(c % 13 == 11 for c in allowed("no-points", rank=12))


def test_how_many_friends():
    t = Table(8, 4, True, 0, 0, 1, HouseRules(friends=1))
    play_out(t, random.Random(1))
    assert len(t.calls) == 1
    for bad in ({"friends": 3}, {"kitty": 105}, {"no_big": 3}, {"lowest": (3, 3)}):
        with pytest.raises(ValueError):
            Table(4, 2, True, house=HouseRules(**bad))


def test_the_first_bidder_can_lead():
    seen = 0
    for seed in range(200):
        tables = [Table(seed=seed, house=HouseRules(first_bidder=f)) for f in (False, True)]
        for t in tables:
            first = None
            while t.phase == "draw":
                if t.bids():
                    first = t.turn if first is None else first
                    t.bid(*t.bids()[0])
                else:
                    t.pass_bid()
        assert tables[0].landlord == tables[0].top_bid[0] and tables[1].landlord == first
        seen += tables[0].landlord != first
    assert seen > 10


def test_no_trump_rank():
    t = Table(rank=13, landlord=2, seed=1)
    while t.phase == "draw":  # there is nothing to bid for
        assert not t.bids()
        t.pass_bid()
    assert t.trump_suit is None and t.landlord == 2
    assert [c for c in range(54) if t.effective_suit(c) == 4] == [SJ, BJ]
    t = Table(rank=13, seed=1)
    while t.phase == "draw":
        assert all(card >= SJ for card, _ in t.bids())
        t.bid(*t.bids()[0]) if t.bids() else t.pass_bid()
    assert t.trump_suit is None and t.landlord == t.top_bid[0]
    with pytest.raises(ValueError):
        deal([S], [H], [D], [C], rank=13, suit=1)
    # A two is an ordinary two, and jokers make a tractor.
    hands = (
        [SJ, SJ, BJ, BJ],
        [H + 0, H + 1, H + 2, H + 3],
        [C + 0] * 2 + [C + 1] * 2,
        [D + 5, D + 6, D + 7, D + 8],
    )
    t = deal(*hands, rank=13, suit=None)
    assert sorted(hands[0]) in [sorted(c) for c in candidates(t)]


def test_kitty_names_trump():
    # First card, or the first joker or card of the rank; the hands are never asked.
    differ = 0
    for seed in range(60):
        suits = []
        for kind in ("first", "rank"):
            t = Table(rank=5, landlord=0, seed=seed, house=HouseRules(kitty_bid=kind))
            while t.phase == "draw":
                t.pass_bid()
            suits.append(t.trump_suit)
        differ += suits[0] != suits[1]
    assert differ > 20


def test_bots_play_by_every_rule():
    rng = np.random.default_rng(2)
    games = sample_games(rng, 3000, EVERY, "mixed")
    assert games.shape == (3000, 6 + COLUMNS) and games[:, 3].max() == 13
    seats = np.tile(np.arange(SEATS) % 2, (len(games), 1)).astype(np.int32)
    agents = [Agent("rules"), Agent("random")]
    out, points, *_ = run_rounds(agents, games, seats, 2)
    assert np.abs(out[:, :, 0]).max() <= 1 and np.abs(out[:, :, 1]).max() <= 5 / 3 + 1e-6
    # Skill still counts whatever the rules: by the page, online, and at random.
    site = np.array(SITE.row())
    kinds = (~games[:, 6:].any(1), (games[:, 6:] == site).all(1))
    for kind in (*kinds, ~(kinds[0] | kinds[1])):
        assert kind.sum() > 400
        plain = kind & (games[:, 2] == 0)
        assert out[plain, 0, 0].mean() > 0.3


def test_house_rules_are_told_to_the_networks():
    tables = [Table(5, 3, True, 0, 0, 3, h) for h in (PAGE, HouseRules(power=True))]
    for t in tables:
        play_until_first_trick(t)
    a, b = (state_features(t, t.turn, 1) for t in tables)
    old = OLD_DIMS[3]["play_state"]
    assert (a[:old] == b[:old]).all() and (a[old:] != b[old:]).sum() == 1
    # The fourth copy of a card shows, in the hand and in the play.
    rest = [[C + 1] * 4, [C + 2] * 4, [C + 4] * 4]
    t = deal([H + 5] * 4, *rest, decks=4)
    state, play = state_features(t, 0, 1), play_features(t, [H + 5] * 4, 1)
    assert state[old + 16 : old + 74].sum() == DIMS["one"]
    assert play[OLD_DIMS[3]["play_action"] :].sum() == DIMS["one"]


def play_until_first_trick(table):
    while table.phase != "play":
        if table.phase == "draw":
            table.pass_bid()
        elif table.phase == "bury":
            table.bury(table.hand(table.turn)[: table.kitty_size])
        else:
            card = next(c for c in range(51, -1, -1) if table.effective_suit(c) != 4)
            table.call(card, 0)


# ---------------------------------------------------------------- the rarer options


def test_kitties_of_every_size():
    sizes = {}
    for kitty in (None, 0, 4, 7, 40):
        t = Table(4, 2, landlord=0, seed=1, house=HouseRules(kitty=kitty))
        sizes[kitty] = t.kitty_size, len(t.deck)
        play_out(t, random.Random(1))
        assert len(t.kitty()) == t.kitty_size
    # Without a fair deal, as few cards as needed are taken out of the decks.
    assert sizes[None] == (8, 108) and sizes[0] == (0, 108) and sizes[4] == (4, 108)
    assert sizes[7][0] == 7 and (sizes[7][1] - 7) % 4 == 0 and sizes[40] == (40, 108)


def test_decks_without_some_cards():
    house = HouseRules(lowest=(3,), no_big=1, no_small=2, kitty=2)
    t = Table(4, 2, rank=5, landlord=0, seed=1, house=house)
    assert BJ in t.deck and t.deck.count(BJ) == 1 and SJ not in t.deck
    assert t.deck.count(H + 0) <= 1 and t.deck.count(H + 3) == 2
    # A rank that no deck has cannot be played.
    with pytest.raises(ValueError, match="rank"):
        Table(4, 2, rank=0, landlord=0, house=HouseRules(lowest=(3, 3)))


def test_stealing_the_kitty():
    stolen = 0
    for seed in range(300):
        t = Table(landlord=0, seed=seed, house=HouseRules(steal=True))
        bid = False
        while t.phase == "draw":
            if t.bids() and not bid:
                t.bid(*t.bids()[0])
                bid = True
            else:
                t.pass_bid()
        kitty = t.hand(0)[:8]
        t.bury(kitty)
        thief = None
        while t.phase == "steal":
            if t.bids() and thief is None:
                thief, before, (card, n) = t.turn, t.hand(t.turn), t.bids()[-1]
                t.bid(card, n)
            else:
                t.pass_bid()  # after a bid the others are asked again
        if thief is not None:
            assert (t.phase, t.turn, t.burier, t.landlord) == ("bury", thief, thief, 0)
            assert t.hand(thief) == sorted(before + kitty)
            assert t.trump_suit == (None if card >= SJ else card // 13)
            t.bury(t.hand(thief)[:8])
            stolen += 1
        play_out(t, random.Random(seed))
        assert t.landlord == 0 and t.result
    assert stolen > 20


def test_losing_the_last_trick_to_a_jack():
    hands = ([H + 5], [C + 9], [C + 1], [C + 2])  # rank jack, clubs trump
    for jacks in (False, True):
        t = deal(*hands, rank=9, suit=3, house=HouseRules(jacks=jacks))
        for hand in hands:
            t.play(hand)
        assert t.result["back_to_two"] == jacks


def test_taking_back_and_ending_early():
    t = Table(seed=2, landlord=1)
    while not (t.phase == "draw" and t.bids()):
        t.pass_bid()
    seat, bids = t.turn, t.bids()
    t.bid(*bids[0])
    assert t.take_back() == seat == t.turn and t.bids() == bids and t.top_bid is None
    play_until_first_trick(t)
    with pytest.raises(ValueError, match="nothing"):
        t.take_back()
    seat, hand = t.turn, t.hand(t.turn)
    t.play([hand[0]])
    assert t.take_back() == seat == t.turn and t.hand(seat) == hand and not t.history
    assert not t.can_finish
    with pytest.raises(ValueError, match="points"):
        t.finish()
    # Seat 0 takes the only points; the last cards cannot matter.
    hands = [[H + 12, C + 1], [H + 8, C + 2], [H + 8, C + 4], [H + 1, C + 5]]
    t = deal(*hands)
    for hand in hands:
        t.play(hand[:1])
    assert t.can_finish == (sum(t.points) == points(t.deck))


def test_an_earlier_bidder_can_match_the_top_bid():
    # The first bidder shows one card and is outbid by a pair; a second copy matches that.
    seen = {"match": 0, "same": 0}
    for kind in seen:
        for seed in range(300):
            t = Table(seed=seed, landlord=0, house=HouseRules(reinforce=kind))
            first = None
            while t.phase == "draw":
                top, bids = t.top_bid, t.bids()
                if first is None and any(n == 1 for _, n in bids):
                    t.bid(*next(b for b in bids if b[1] == 1))
                    first = t.top_bid
                elif first and top == first and t.turn != first[0] and bids:
                    t.bid(*bids[0])
                elif first and top != first and t.turn == first[0] and (first[1], 2) in bids:
                    seen[kind] += top[1] >= SJ or top[2] == 2
                    break
                else:
                    t.pass_bid()
    assert seen["match"] > seen["same"]


def test_scoring_steps():
    # 30 points a level and deck; the attackers need three levels; no dead zone.
    house = HouseRules(step=30, turnover=3, deadzone=0, uncapped=True)
    assert [levels_for(p, 2, house=house) for p in (0, 5, 60, 120, 175, 180, 240)] == [
        4, 3, 2, 1, 1, -1, -2,
    ]  # fmt: skip
    even = HouseRules(even_steps=True, uncapped=True)
    assert [levels_for(p, 2, house=even) for p in (0, 35, 40, 80, 120)] == [2, 2, 1, 0, -1]
    with pytest.raises(ValueError, match="multiple of 5"):
        levels_for(0, 1, house=HouseRules(step=22))


def test_advancing_through_a_match():
    def after(ranks, levels, defended, advance="last", last="no-trump", rank=None, landlord=0):
        match = Match(house=HouseRules(advance=advance, last_rank=last))
        match.ranks = list(ranks)

        class Played:
            result = {"defended": defended, "levels": levels, "back_to_two": False}
            teams = ["defend", "attack"] * 2

        Played.landlord, Played.rank = landlord, ranks[landlord] if rank is None else rank
        match.score(Played)
        return match.ranks, match.laps, match.landlord

    assert after([0] * 4, 3, True)[0] == [3, 0, 3, 0]
    assert after([2] * 4, 3, True, "points")[0] == [3, 2, 3, 2]  # five has to be defended
    assert after([3] * 4, -3, False, "points") == ([3] * 4, [0] * 4, 1)
    assert after([11] * 4, 3, True)[0] == [12, 11, 12, 11]  # and ace always
    assert after([12] * 4, -2, False)[0] == [12] * 4
    assert after([12] * 4, -2, False, "free")[0] == [12, 0, 12, 0]
    assert after([13] * 4, 1, True) == ([0, 13, 0, 13], [1, 0, 1, 0], 2)
