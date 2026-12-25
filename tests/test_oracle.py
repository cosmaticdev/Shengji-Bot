"""Differential test of the Cython rules against the original Rust engine.

Needs `cargo build --release` in tools/oracle; skipped when that has not been run.
Set ORACLE_CASES to run more than the default number of random positions.
"""

import json
import os
import random
import subprocess
from pathlib import Path

import pytest

from shengji_bot.engine.game import Table, levels_for
from shengji_bot.engine.rules import Rules
from shengji_bot.house import CHOICES, HouseRules

ORACLE = Path(__file__).parents[1] / "tools/oracle/target/release/shengji-oracle"
CASES = int(os.environ.get("ORACLE_CASES", 4000))

pytestmark = pytest.mark.skipif(not ORACLE.exists(), reason="Rust oracle not built")


def ask(queries):
    text = "\n".join(json.dumps(q) for q in queries)
    run = subprocess.run([ORACLE], input=text, capture_output=True, text=True, check=True)
    return [json.loads(line) for line in run.stdout.splitlines()]


def random_trump(rng):
    # Low and high ranks exercise the gaps that the trump rank leaves in a suit.
    if rng.random() < 0.05:
        return 13, None  # the no-trump rank
    return rng.randrange(13), rng.choice([None, 0, 1, 2, 3])


def suit_cards(rules, es):
    return [c for c in range(54) if rules.effective_suit(c) == es]


def dense_deck(rng, rules, decks, es):
    """A deck cut down to a few cards of one suit, so that pairs and tractors are common."""
    pool = suit_cards(rules, es)
    start = rng.randrange(max(1, len(pool) - 5))
    keep = pool[start : start + rng.randint(3, 9)]
    if es == 4 and rng.random() < 0.5:
        keep = sorted(pool, key=rules.strength)[-rng.randint(4, 9) :]
    return [c for c in keep for _ in range(decks)]


def structured_lead(rng, rules, cards):
    """A single, a tuple, a tractor, or an arbitrary one-suit throw."""
    counts = {c: cards.count(c) for c in set(cards)}
    kind = rng.random()
    if kind < 0.35:
        c = rng.choice(list(counts))
        return [c] * rng.randint(1, counts[c])
    if kind < 0.75:
        width = rng.choice([2, 2, 3])
        run = []
        for c in sorted(counts, key=rules.strength):
            if counts[c] >= width and (not run or rules.strength(c) == rules.strength(run[-1]) + 1):
                run.append(c)
            elif len(run) >= 2:
                break
        if len(run) >= 2:
            return [c for c in run[: rng.randint(2, len(run))] for _ in range(width)]
    return rng.sample(cards, rng.randint(1, min(len(cards), 8)))


def cases(seed, n):
    rng = random.Random(seed)
    for _ in range(n):
        rank, suit = random_trump(rng)
        rules = Rules(rank, suit)
        es = rng.choice([e for e in range(5) if suit_cards(rules, e)])
        yield rng, rank, suit, rules, es, rng.choice([2, 2, 3, 4])


def test_units_match():
    queries, ours = [], []
    for rng, rank, suit, rules, es, decks in cases(1, CASES):
        deck = dense_deck(rng, rules, decks, es)
        lead = rng.sample(deck, rng.randint(1, min(len(deck), 12)))
        queries.append({"op": "units", "rank": rank, "suit": suit, "lead": lead})
        ours.append([[w, cards] for w, cards in rules.units(lead)])
    for q, a, b in zip(queries, ours, ask(queries), strict=True):
        assert a == b, q


def test_follow_legality_matches():
    queries, ours = [], []
    for rng, rank, suit, rules, es, decks in cases(2, CASES):
        deck = dense_deck(rng, rules, decks, es)
        rng.shuffle(deck)
        cut = rng.randint(1, len(deck) - 1)
        lead = structured_lead(rng, rules, deck[:cut])
        other = [c for c in range(54) if rules.effective_suit(c) != es]
        hand = deck[cut:] + rng.sample(other, rng.randint(len(lead), len(lead) + 4))
        in_suit = [c for c in hand if rules.effective_suit(c) == es]
        for _ in range(4):
            if len(in_suit) >= len(lead) and rng.random() < 0.9:
                play = rng.sample(in_suit, len(lead))
            else:
                play = rng.sample(hand, len(lead))
            queries.append(
                {"op": "legal", "rank": rank, "suit": suit, "hand": hand, "lead": lead,
                 "play": play}
            )  # fmt: skip
            ours.append(rules.is_legal_follow(hand, lead, play))
    theirs = ask(queries)
    assert 0.1 < sum(theirs) / len(theirs) < 0.95, "test cases are lopsided"
    for q, a, b in zip(queries, ours, theirs, strict=True):
        assert a == b, q


def test_throws_and_winners_match():
    queries, ours = [], []
    for rng, rank, suit, rules, es, decks in cases(3, CASES):
        deck = dense_deck(rng, rules, decks, es)
        trumps = [c for c in suit_cards(rules, 4) for _ in range(decks)] if es != 4 else []
        rng.shuffle(deck)
        cuts = sorted(rng.randrange(len(deck) + 1) for _ in range(3))
        hands = [deck[a:b] for a, b in zip([0, *cuts], [*cuts, len(deck)], strict=True)]
        if not hands[0]:
            continue
        lead = structured_lead(rng, rules, hands[0])
        led = rules.check_throw(lead, hands[1:])
        plays = [lead]
        filler = [c for c in range(54) if rules.effective_suit(c) not in (es, 4)]
        for hand in hands[1:]:
            in_suit = list(hand)
            if trumps and rng.random() < 0.7:  # a dense trump holding, so ruffs happen
                run = sorted(trumps, key=rules.strength)
                at = rng.randrange(len(run))
                hand += (run[at:] + run[:at])[: len(led) + 2]
            hand += rng.sample(filler, len(led))
            for _ in range(60):
                pool = in_suit if len(in_suit) >= len(led) else hand[: len(led) + 2]
                play = rng.sample(pool, len(led))
                if rules.is_legal_follow(hand, led, play):
                    break
            else:
                play = None
            plays.append(play)
        if None in plays:
            continue
        queries.append({"op": "trick", "rank": rank, "suit": suit, "hands": hands, "plays": plays})
        ours.append(
            {"led": sorted(led), "ok": [True] * 4, "winner": rules.winner([led, *plays[1:]])}
        )
    assert len(queries) > CASES / 3
    theirs = ask(queries)
    assert any(len(q["plays"][0]) != len(t["led"]) for q, t in zip(queries, theirs, strict=True))
    for q, a, b in zip(queries, ours, theirs, strict=True):
        assert a == b, q


def test_bids_match():
    rng, queries, ours = random.Random(4), [], []
    names = ("bidding", "joker_bids", "reinforce")
    for seed in range(CASES // 8):
        house = HouseRules(**{n: rng.choice(CHOICES[n]) for n in names})
        policy = [CHOICES[n].index(getattr(house, n)) for n in names]
        decks, landlord = rng.choice([2, 3, 4]), rng.choice([None, 0])
        table = Table(4, decks, False, rng.randrange(14), landlord, seed, house)
        earlier, drawn = [], 0
        while table.phase == "draw":
            seat, options = table.turn, table.bids()
            hands = sum(len(table.hand(s)) for s in range(4))
            if hands < drawn:
                earlier = []  # nobody bid in the opening round: dealt again
            drawn = hands
            queries.append(
                {"op": "bids", "rank": table.rank, "seat": seat, "landlord": landlord,
                 "decks": decks, "hand": table.hand(seat), "bids": earlier[:], "policy": policy}
            )  # fmt: skip
            ours.append(sorted(map(list, options)))
            if options and rng.random() < 0.4:
                bid = rng.choice(options)
                table.bid(*bid)
                earlier.append([seat, *bid])
            else:
                table.pass_bid()
    assert sum(len(a) > 1 for a in ours) > 50
    for q, a, b in zip(queries, ours, ask(queries), strict=True):
        # The original lets a seat match the top bid again and again with the same cards.
        mine = [bid[1:] for bid in q["bids"] if bid[0] == q["seat"]]
        again = q["policy"][2] == 2 and mine and mine[-1][1] == q["bids"][-1][2]
        if again and mine[-1] in b and mine[-1] not in a:
            b.remove(mine[-1])
        assert a == b, q


def test_scores_match():
    queries = [
        {"op": "score", "points": p, "decks": d, "small": False}
        for d in (2, 3, 4)
        for p in range(-200, 1500, 5)
    ]
    for q, theirs in zip(queries, ask(queries), strict=True):
        assert levels_for(q["points"], q["decks"], uncapped=True) == theirs, q
