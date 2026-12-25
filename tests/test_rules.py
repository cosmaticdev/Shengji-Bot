import pytest

from shengji_bot.engine.features import state_features
from shengji_bot.engine.game import Table
from shengji_bot.engine.rules import Rules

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
        lambda: rules.is_legal_follow(list(range(1, 10)), [5] * 6, list(range(1, 7))),
        lambda: rules.winner([]),
        lambda: rules.effective_suit(60),
        lambda: rules.strength(-1),
        lambda: state_features(Table.from_hands([[1], [2], [3], [4]], [], rank=0, suit=0), 9, 1),
    ):
        with pytest.raises(ValueError):
            call()
