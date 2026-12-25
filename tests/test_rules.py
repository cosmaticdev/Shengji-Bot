import pytest

from shengji_bot.engine.features import state_features
from shengji_bot.engine.game import Table
from shengji_bot.engine.rules import Rules
from shengji_bot.house import HouseRules

H = 13


def test_trump_order_from_the_rules_page():
    # 4 of spades: jokers, 4s, other 4s (equal), then A K Q ... 5 3 2 of spades.
    rules = Rules(2, 0)
    order = [53, 52, 2, H + 2, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 1, 0]
    strengths = [rules.strength(c) for c in order]
    assert strengths == sorted(strengths, reverse=True) and len(set(strengths)) == len(order)
    assert rules.strength(H + 2) == rules.strength(26 + 2) == rules.strength(39 + 2)
    assert all(rules.effective_suit(c) == 4 for c in order)
    assert rules.effective_suit(H + 3) == 1


def test_tractors_skip_the_trump_rank():
    three, five = H + 1, H + 3
    assert Rules(2, 0).units([three, three, five, five]) == [(2, [three, five])]
    assert len(Rules(6, 0).units([three, three, five, five])) == 2


def test_longest_unit_is_preferred_in_a_throw():
    two, three = H, H + 1
    assert Rules(6, 0).units([two] * 3 + [three] * 2) == [(1, [two]), (2, [two, three])]


def test_invalid_input_raises_instead_of_crashing():
    rules = Rules(0, 1)
    for call in (
        lambda: rules.is_legal_follow(list(range(1, 19)), [5] * 17, list(range(1, 18))),
        lambda: rules.winner([]),
        lambda: rules.effective_suit(60),
        lambda: rules.strength(-1),
        lambda: state_features(Table.from_hands([[1], [2], [3], [4]], [], rank=0, suit=0), 9, 1),
    ):
        with pytest.raises(ValueError):
            call()


# Trick rules other than the usual ones. Cards: rank + 13 * suit, spades hearts diamonds clubs.


def test_a_ruff_is_matched_against_a_throw_in_the_order_of_the_original():
    """4 4 7 8 beats 3 3 5 5, which is higher in its second pair but lower in its single cards."""
    d, c = 26, 39
    rules = Rules(0, 2)  # twos, diamonds trump
    lead = [c + 7, c + 7, c + 11, c + 12]  # 9 9 K A of clubs
    plays = [lead, [d + 1, d + 1, d + 3, d + 3], [d + 2, d + 2, d + 5, d + 6], [c + 1] * 4]
    assert rules.winner(plays) == 2


def test_protected_formats():
    # A pair is led and the hand has a triple, which may stay whole.
    lead, hand = [3, 3], [5, 5, 5, 7, 8]
    usual = Rules(0, 1)
    assert not usual.is_legal_follow(hand, lead, [7, 8])
    kept = Rules(0, 1, HouseRules(protect="longer").trick_rules())
    assert kept.is_legal_follow(hand, lead, [7, 8]) and kept.is_legal_follow(hand, lead, [5, 5])
    free = Rules(0, 1, HouseRules(protect="all").trick_rules())
    assert free.is_legal_follow([5, 5, 7, 8], lead, [5, 7])
    assert not free.is_legal_follow([5, 5, 7, 8], lead, [5, 20])


def test_bombs():
    rules = Rules(0, 1, HouseRules(bombs="any").trick_rules())
    lead, bomb = [3, 3, 4, 4], [30] * 4
    assert rules.is_legal_follow([*bomb, 5, 6, 7, 8], lead, bomb)
    assert rules.winner([lead, bomb, [15, 15, 16, 16]]) == 1  # even over trumps
    assert rules.winner([[3] * 4, bomb]) == 0  # four of a kind in the suit led are one too
    assert not Rules(0, 1).is_legal_follow([*bomb, 5, 6, 7, 8], lead, bomb)
    # Or only when out of the suit.
    rules = Rules(0, 1, HouseRules(bombs="follow").trick_rules())
    assert not rules.is_legal_follow([*bomb, 5, 6, 7, 8], lead, bomb)
    assert rules.is_legal_follow([*bomb, 45], lead, bomb)


def test_tractors_of_other_sizes():
    pairs = [3, 3, 4, 4]
    assert len(Rules(0, 1).units(pairs)) == 1
    assert len(Rules(0, 1, HouseRules(tractor_length=3).trick_rules()).units(pairs)) == 2
    assert len(Rules(0, 1, HouseRules(tractor_width=3).trick_rules()).units(pairs)) == 2


def test_leads_over_four_suits():
    hand = [5, 18, 31, 44, 7]
    assert not Rules(0, 1).is_legal_lead(hand, hand[:4])
    rules = Rules(0, 1, HouseRules(rainbow=4).trick_rules())
    assert rules.is_legal_lead(hand, hand[:4])
    assert not rules.is_legal_lead(hand, [5, 18, 31, 7])
