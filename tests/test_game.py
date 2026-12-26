import random

import pytest

from shengji_bot.engine.game import Table, levels_for
from shengji_bot.engine.moves import candidates

SJ, BJ = 52, 53
S, H, D, C = 0, 13, 26, 39  # add a rank: 0 is a two, 12 is an ace

CONFIGS = [
    (4, 2, False), (4, 3, False), (4, 2, True), (5, 2, True), (5, 3, True),
    (6, 3, False), (6, 3, True), (7, 3, True), (8, 4, False), (8, 4, True), (4, 4, False),
]  # fmt: skip


def points(cards):
    return sum({3: 5, 8: 10, 11: 10}.get(c % 13, 0) for c in cards if c < SJ)


def play_out(table, rng, on_play=None):
    while table.phase != "done":
        if table.phase in ("draw", "steal"):
            options = table.bids()
            if options and rng.random() < 0.3:
                table.bid(*rng.choice(options))
            else:
                table.pass_bid()
        elif table.phase == "bury":
            table.bury(rng.sample(table.hand(table.turn), table.kitty_size))
        elif table.phase == "call":
            named = [card for card, _, _ in table.calls]
            friends = [c for c in range(52) if table.effective_suit(c) != 4 and c not in named]
            table.call(rng.choice(friends), rng.randrange(table.decks))
        else:
            options = candidates(table)
            if on_play:
                on_play(table, options)
            table.play(rng.choice(options))


@pytest.mark.parametrize("players,decks,ff", CONFIGS)
def test_random_rounds_hold_together(players, decks, ff):
    rng = random.Random(players * 100 + decks * 10 + ff)

    def check(table, options):
        assert options
        assert all(table.is_legal(o) for o in options)
        assert len({tuple(sorted(o)) for o in options}) == len(options)

    for seed in range(25):
        landlord = rng.choice([None, rng.randrange(players)])
        table = Table(players, decks, ff, rng.randrange(13), landlord, seed)
        play_out(table, rng, check)
        played = [c for _, cards in table.history for c in cards]
        assert sorted(played + table.kitty()) == sorted(list(range(54)) * decks)
        assert sum(table.points) + points(table.kitty()) == 100 * decks
        assert set(table.teams) == {"attack", "defend"}
        if not ff:
            assert table.teams.count("defend") == players // 2
        else:
            assert 1 <= table.teams.count("defend") <= players // 2
        result = table.result
        attack = [s for s, t in enumerate(table.teams) if t == "attack"]
        assert result["attack_points"] == result["kitty_bonus"] + sum(
            table.points[s] for s in attack
        )
        assert result["defended"] == (result["attack_points"] < 40 * decks)


def test_same_seed_same_deal():
    a, b = Table(seed=7, landlord=1), Table(seed=7, landlord=1)
    play_out(a, random.Random(1))
    play_out(b, random.Random(1))
    assert a.history == b.history and a.result == b.result


def deal(*hands, kitty=(), **kw):
    kw = {"rank": 0, "suit": 0, **kw}
    return Table.from_hands([list(h) for h in hands], list(kitty), **kw)


def test_must_follow_suit_and_pairs():
    t = deal(
        [H + 5, H + 5, H + 9], [H + 1, H + 7, H + 7], [C + 1, C + 1, C + 3], [C + 2, C + 2, C + 4]
    )
    t.play([H + 5, H + 5])
    assert not t.is_legal([H + 1, H + 7])
    assert t.is_legal([H + 7, H + 7])
    assert candidates(t) == [[H + 7, H + 7]]
    with pytest.raises(ValueError):
        t.play([H + 1, H + 7])
    with pytest.raises(ValueError):
        t.play([H + 7, H + 12])


def test_failed_throw_leads_the_beaten_unit():
    # The ace is good but the seven is not: seat 2 holds the eight.
    t = deal([H + 12, H + 5], [C + 1, C + 2], [H + 6, C + 3], [C + 4, C + 5])
    assert t.play([H + 12, H + 5]) == [H + 5]
    assert t.hand(0) == [H + 12]


def test_first_of_equal_cards_wins_and_trump_beats_suit():
    t = deal([H + 3, C + 1], [H + 12, C + 2], [H + 12, C + 3], [H + 4, C + 5])
    for cards in ([H + 3], [H + 12], [H + 12], [H + 4]):
        t.play(cards)
    assert t.trick_winner == 1 and t.points == [0, 5, 0, 0]
    t = deal([H + 12, C + 1], [S + 1, C + 2], [H + 0, C + 3], [BJ, C + 5])
    # Seat 2 plays the off-suit two, which outranks the three of spades.
    for cards in ([H + 12], [S + 1], [H + 0], [C + 5]):
        t.play(cards)
    assert t.trick_winner == 2


def test_kitty_pays_attackers_double_the_longest_unit():
    kitty = [C + 8, C + 3]  # 15 points
    hands = ([H + 5] * 2, [H + 7] * 2, [H + 1] * 2, [H + 2] * 2)
    t = deal(*hands, kitty=kitty)
    for hand in hands:
        t.play(hand)
    assert t.result["kitty_bonus"] == 15 * 4
    assert t.result == {
        "defended": True, "levels": 1, "attack_points": 60, "kitty_bonus": 60,
        "back_to_two": False, "early": False,
    }  # fmt: skip
    # The defenders win the last trick: nothing is added.
    t = deal([H + 7] * 2, [H + 5] * 2, *hands[2:], kitty=kitty)
    for hand in ([H + 7] * 2, [H + 5] * 2, *hands[2:]):
        t.play(hand)
    result = t.result
    assert result["defended"] and result["levels"] == 3
    assert result["attack_points"] == result["kitty_bonus"] == 0


@pytest.mark.parametrize("pts,decks,levels", [
    (0, 2, 3), (5, 2, 2), (35, 2, 2), (40, 2, 1), (75, 2, 1), (80, 2, 0), (115, 2, 0),
    (120, 2, -1), (160, 2, -2), (200, 2, -3), (400, 2, -3), (55, 3, 2), (120, 3, 0), (180, 3, -1),
])  # fmt: skip
def test_level_table(pts, decks, levels):
    assert levels_for(pts, decks) == levels


def test_friend_joins_on_the_named_copy():
    hands = (
        [H + 5, C + 1], [H + 12, C + 2], [H + 12, C + 3], [H + 6, C + 4], [H + 7, C + 5],
    )  # fmt: skip
    t = deal(*hands, calls=[(H + 12, 1)])
    assert t.teams == ["defend", None, None, None, None]
    for hand in hands:
        t.play([hand[0]])
    assert t.teams == ["defend", "attack", "defend", "attack", "attack"]


def test_bidding_rules():
    seen_reinforce = seen_overturn = False
    rng = random.Random(5)
    for seed in range(300):
        t = Table(rank=4, landlord=0, seed=seed)
        while t.phase == "draw":
            top, me = t.top_bid, t.turn
            for card, count in t.bids():
                assert card >= SJ and count >= 2 or card % 13 == 4 and card < SJ
                assert t.hand(me).count(card) >= count
                if top and top[0] == me:
                    seen_reinforce = True
                    assert card == top[1] and count > top[2]
                elif top:
                    seen_overturn = True
                    assert count > top[2] or count == top[2] and card >= SJ and card > top[1]
            if rng.random() < 0.5:
                t.bid(*rng.choice(t.bids()))
            else:
                t.pass_bid()
        if t.top_bid:
            card = t.top_bid[1]
            assert t.trump_suit == (None if card >= SJ else card // 13)
    assert seen_reinforce and seen_overturn


def options(table):
    return [sorted(o) for o in candidates(table)]


def test_bots_may_discard_trumps_to_save_points():
    void = [D + 8, D + 11, C + 8, C + 11, H + 1, H + 2, H + 4, H + 5, H + 6, H + 7]
    rest = [D + 1, D + 2, D + 4, D + 5, D + 6, D + 7, C + 1, C + 2]
    t = deal([S + 12, S + 12, *rest], void, [S + 1, S + 2, *rest], [S + 4, S + 5, *rest], suit=1,
             decks=4)  # fmt: skip
    t.play([S + 12, S + 12])
    assert [H + 1, H + 2] in options(t)


def test_bots_can_overruff_a_throw_cheaply():
    rest = [D + 1, D + 2, D + 4, D + 5, D + 6, D + 7, C + 1, C + 2]
    ruff = [H + 1, H + 2, H + 4, H + 6, H + 7, H + 9, H + 10, H + 12, SJ, BJ]
    t = deal([S + 12, S + 11, *rest], [H + 5, H + 8, *rest], [S + 1, S + 2, *rest], ruff, suit=1,
             decks=4)  # fmt: skip
    for cards in ([S + 12, S + 11], [H + 5, H + 8], [S + 1, S + 2]):
        assert t.play(cards) == sorted(cards)
    assert [H + 6, H + 9] in options(t)


def test_opening_round_ends_even_if_nobody_ever_bids():
    t = Table(seed=3)
    while t.phase == "draw":
        t.pass_bid()
    assert t.phase == "bury" and t.landlord is not None


def test_bad_setups_are_rejected():
    for kw in ({"players": 5}, {"players": 18}, {"decks": 5}, {"rank": 14}, {"landlord": 4}):
        with pytest.raises(ValueError):
            Table(**kw)
