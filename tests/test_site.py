"""Replays whole rounds in the original Rust game and compares every step.

Needs `cargo build --release` in tools/oracle; skipped when that has not been run.
Set SITE_ROUNDS to play more than the default number of random rounds, and SITE_SEED to
start from another one.
"""

import json
import os
import random
import subprocess
from pathlib import Path

import numpy as np
import pytest

from shengji_bot.engine.game import Table
from shengji_bot.engine.moves import candidates
from shengji_bot.house import CHOICES, HouseRules, random_rules, ranks_in
from shengji_bot.match import Match

EXE = ".exe" if os.name == "nt" else ""
SITE = Path(__file__).parents[1] / f"tools/oracle/target/release/site{EXE}"
ROUNDS = int(os.environ.get("SITE_ROUNDS", 60))
SEED = int(os.environ.get("SITE_SEED", 0))

pytestmark = pytest.mark.skipif(not SITE.exists(), reason="Rust oracle not built")

RANKS = ["2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A", "NT"]
# The original's action and names for each choice, in the order of CHOICES.
ACTIONS = {
    "bidding": ("SetBidPolicy", "JokerOrGreaterLength JokerOrHigherSuit GreaterLength"),
    "joker_bids": (
        "SetJokerBidPolicy",
        "BothTwoOrMore BothNumDecks LJNumDecksHJNumDecksLessOne Disabled",
    ),
    "reinforce": (
        "SetBidReinforcementPolicy",
        "ReinforceWhileWinning OverturnOrReinforceWhileWinning ReinforceWhileEquivalent",
    ),
    "kitty_bid": ("SetKittyBidPolicy", "FirstCard FirstCardOfLevelOrHighest"),
    "friend_cards": (
        "SetFriendSelectionPolicy",
        "Unrestricted TrumpsIncluded HighestCardNotAllowed PointCardNotAllowed",
    ),
    "protect": (
        "SetTrickDrawPolicy",
        "NoProtections LongerTuplesProtected OnlyDrawTractorOnTractor"
        " LongerTuplesProtectedAndOnlyDrawTractorOnTractor NoFormatBasedDraw",
    ),
    "throw_win": ("SetThrowEvaluationPolicy", "All Highest TrickUnitLength"),
    "bombs": ("SetBombPolicy", "NoBombs AllowBombs AllowBombsSuitFollowing"),
    "advance": ("SetAdvancementPolicy", "Unrestricted DefendPoints FullyUnrestricted"),
}
SWITCHES = {
    "power": ("SetKittyPenalty", "Power"),
    "throw_penalty": ("SetThrowPenalty", "TenPointsPerAttempt"),
    "single_join": ("SetMultipleJoinPolicy", "NoDoubleJoin"),
    "first_bidder": ("SetFirstLandlordSelectionPolicy", "ByFirstBid"),
    "jacks": ("SetJackVariation", "SingleJack"),
    "steal": ("SetKittyTheftPolicy", "AllowKittyTheft"),
}
SUITS = {"♤": 0, "♡": 1, "♢": 2, "♧": 3}


class Original:
    def __init__(self):
        self.run = subprocess.Popen([SITE], stdin=-1, stdout=-1, encoding="utf-8", bufsize=1)

    def ask(self, **question):
        self.run.stdin.write(json.dumps(question) + "\n")
        self.run.stdin.flush()
        return json.loads(self.run.stdout.readline())

    def act(self, seat, action):
        answer = self.ask(op="act", id=seat, action=action)
        assert "ok" in answer, (seat, action, answer)
        return answer["ok"]

    def allows(self, seat, action) -> bool:
        return "ok" in self.ask(op="try", id=seat, action=action)

    def state(self, phase):
        return self.ask(op="dump")[phase]

    def close(self):
        self.run.stdin.close()
        self.run.wait()


def ids(cards):
    return [{"$": c} for c in cards]


def set_up(site, table, house, ranks, landlord):
    """Choose the same settings there and stack the deck."""
    n, d, ff = table.players, table.decks, table.finding_friends
    site.ask(op="new", players=n)
    friends = {"FindingFriends": {"num_friends": house.friends or None}}
    site.act(0, {"SetGameMode": friends if ff else "Tractor"})
    site.act(0, {"SetNumDecks": d})
    decks = [
        {
            "exclude_small_joker": i < house.no_small,
            "exclude_big_joker": i < house.no_big,
            "min": RANKS[house.lowest[i]] if i < len(house.lowest) else "2",
        }
        for i in range(max(house.no_small, house.no_big, len(house.lowest)))
    ]
    site.act(0, {"SetSpecialDecks": decks})
    if house.kitty is not None:
        site.act(0, {"SetKittySize": house.kitty})
    for name, (action, names) in ACTIONS.items():
        site.act(0, {action: names.split()[CHOICES[name].index(getattr(house, name))]})
    for name, (action, on) in SWITCHES.items():
        if getattr(house, name):
            site.act(0, {action: on})
    size = {"min_count": house.tractor_width, "min_length": house.tractor_length}
    site.act(0, {"SetTractorRequirements": size})
    if house.rainbow:
        site.act(0, {"SetCompoundFormats": {"rainbows": house.rainbow}})
    scoring = {
        "step_size_per_deck": house.step,
        "step_adjustments": {str(d): house.step_extra},
        "num_steps_to_non_landlord_turnover": house.turnover,
        "deadzone_size": house.deadzone,
        "truncate_zero_crossing_window": not house.even_steps,
        "bonus_level_policy": "BonusLevelForSmallerLandlordTeam" if house.bonus else "NoBonusLevel",
    }
    site.act(0, {"SetGameScoringParameters": scoring})
    site.act(0, {"SetMaxRank": "A" if house.last_rank == "ace" else "NT"})
    for seat, rank in enumerate(ranks):
        site.act(seat, {"SetRank": RANKS[rank]})
    if landlord is not None:
        site.act(0, {"SetLandlord": landlord})
    site.act(0, "StartGame")


def stack(site, table):
    starter, deck, kitty = table.deal
    draw = site.state("Draw")
    assert sorted(deck + kitty) == sorted(draw["deck"] + draw["kitty"])
    assert len(kitty) == len(draw["kitty"])
    site.ask(op="deck", deck=ids(reversed(deck)), kitty=ids(kitty), position=starter)


def original_bids(site, table, seat):
    rank = table.ranks[seat] if table.landlord is None or table.opening else table.rank
    cards = [s * 13 + rank for s in range(4) if rank < 13] + [52, 53]
    return [
        (c, k)
        for c in cards
        for k in range(1, table.hand(seat).count(c) + 1)
        if site.allows(seat, {"Bid": [{"$": c}, k]})
    ]


def bidding(rng, site, table, house, keen):
    """One seat's bid or pass, sometimes taken back."""
    seat = table.turn
    assert sorted(table.bids()) == sorted(original_bids(site, table, seat)), seat
    other = rng.randrange(table.players)
    assert sorted(table.bids(other)) == sorted(original_bids(site, table, other)), other
    if table.bids() and rng.random() < keen:
        bid = rng.choice(table.bids())
        site.act(seat, {"Bid": [{"$": bid[0]}, bid[1]]})
        before = table.phase, table.drawn, table.top_bid
        table.bid(*bid)
        if table.phase == before[0] and rng.random() < 0.1:
            assert table.take_back() == seat
            site.act(seat, "TakeBackBid")
            assert (table.phase, table.drawn, table.top_bid) == before
            return
        return
    table.pass_bid()


def draw(rng, site, table, house, ranks, landlord):
    keen = rng.choice([0, 0.1, 0.5, 0.9])
    deal, there = None, 0
    while table.phase == "draw":
        if table.deal != deal:  # also when nobody bid and the cards were dealt again
            deal, there = table.deal, 0
            set_up(site, table, house, ranks, landlord)
            stack(site, table)
        while there < table.drawn:
            site.act((deal[0] + there) % table.players, "DrawCard")
            there += 1
        bidding(rng, site, table, house, keen)
    if table.deal != deal:
        set_up(site, table, house, ranks, landlord)
        stack(site, table)
        there = 0
    while there < len(table.deal[1]):
        site.act((table.deal[0] + there) % table.players, "DrawCard")
        there += 1


def turned_up(site, table):
    """Without a bid the kitty names trump. Returns whether the original can go on."""
    if table.landlord is None or (table.opening and table.top_bid is None):
        return False  # it waits for a bid forever, and we start after many deals
    if table.top_bid is None and table.rank < 13:
        while site.state("Draw")["autobid"] is None:
            if not site.allows(table.landlord, "RevealCard"):
                return False
            site.act(table.landlord, "RevealCard")
    return True


def exchange(rng, site, table, house):
    """Burying cards, and stealing them."""
    taken = False
    empty = table.kitty_size == 0
    # The original wants to hear that the kitty is final, unless a kitty card named trump.
    can_steal = house.steal and (table.top_bid is not None or table.rank == 13)
    if empty and can_steal:
        site.act(table.landlord, "PutDownKitty")
    first = table.top_bid
    while table.phase in ("bury", "steal"):
        seat = table.turn
        if table.phase == "steal":
            bidding(rng, site, table, house, 0.3)
            taken = table.phase != "steal" and table.burier != seat
            if table.phase == "bury":
                site.act(table.burier, "PickUpKitty")
            continue
        assert site.ask(op="next") == seat == table.burier
        kitty = site.state("Exchange")["kitty"]
        bury = rng.sample(table.hand(seat), table.kitty_size)
        points = [c for c in table.hand(seat) if c < 52 and c % 13 in (3, 8, 11)]
        if rng.random() < 0.5 and len(points) >= table.kitty_size:
            bury = points[: table.kitty_size]
        for c in kitty:
            site.act(seat, {"MoveCardToHand": {"$": c}})
        for c in bury:
            site.act(seat, {"MoveCardToKitty": {"$": c}})
        if can_steal:
            site.act(seat, "PutDownKitty")
        table.bury(bury)
    if empty and table.top_bid != first:
        site.act(table.burier, "PickUpKitty")
        site.act(table.burier, "PutDownKitty")
    return taken


def call(rng, site, table):
    chosen = []
    while table.phase == "call":
        c, nth = rng.randrange(54), rng.randrange(table.decks)
        if rng.random() < 0.5:
            c = rng.choice(table.hand(table.landlord))
        try:
            table.call(c, nth)
        except ValueError:
            continue
        chosen.append({"card": {"$": c}, "initial_skip": nth})
    if chosen:
        site.act(table.landlord, {"SetFriends": chosen})


def rainbow(rng, table):
    """A lead over several suits, if the hand has one."""
    hand = table.hand(table.turn)
    out = []
    for rank in rng.sample(range(13), 13)[: rng.choice([13, 6])]:
        cards = [c for c in hand if c < 52 and c % 13 == rank]
        if len({c // 13 for c in cards}) == 4:
            out += cards
    return out


def random_play(rng, table):
    """Not always legal."""
    hand = table.hand(table.turn)
    if not table.trick:
        if rng.random() < 0.3 and (cards := rainbow(rng, table)):
            return cards
        es = table.effective_suit(rng.choice(hand))
        pool = [c for c in hand if table.effective_suit(c) == es]
        return rng.sample(pool, rng.randint(1, min(len(pool), 7)))
    led = table.trick[0][1]
    pool = [c for c in hand if table.effective_suit(c) == table.effective_suit(led[0])]
    if len(led) >= 4 and rng.random() < 0.3:
        bombs = [c for c in set(hand) if hand.count(c) >= len(led)]
        if bombs:
            return [rng.choice(bombs)] * len(led)
    if len(pool) < len(led) or rng.random() < 0.1:
        pool = hand
    return rng.sample(pool, len(led))


def as_units(units, trump):
    def card(c):
        return {"card": {"$": c}, "trump": trump}

    return [
        {"Tractor": {"count": w, "members": [card(c) for c in cards]}}
        if len(cards) > 1
        else {"Repeated": {"count": w, "card": card(cards[0])}}
        for w, cards in units
    ]


def play_cards(rng, site, table, house, seen):
    seat, lead = table.turn, not table.trick
    assert site.ask(op="next") == seat
    for _ in range(2):
        cards = random_play(rng, table)
        legal = table.is_legal(cards)
        assert legal == site.allows(seat, {"PlayCards": ids(cards)}), (seat, cards)
    options = candidates(table)
    if not legal or rng.random() < 0.6:
        cards = rng.choice(options)
        big = [p for p in options if len(p) > 1]
        if lead and big and rng.random() < 0.7:
            cards = rng.choice(big)
    readings, units = table.readings(cards) if lead else [], None
    if len(readings) > 1 and rng.random() < 0.7:
        units = rng.choice(readings)
        seen.add("reading")
        hint = as_units(units, site.state("Play")["trump"])
        site.act(seat, {"PlayCardsWithHint": [ids(cards), hint]})
    else:
        site.act(seat, {"PlayCards": ids(cards)})
    before = [table.hand(s) for s in range(table.players)], table.trick, table.turn
    led = table.play(cards, units)
    trick = site.state("Play")["trick"]
    assert sorted(trick["played_cards"][-1]["cards"]) == led
    if len(led) < len(cards):
        seen.add("failed throw")
    if lead and len({table.effective_suit(c) for c in cards}) > 1:
        seen.add("rainbow")
    if not lead and house.bombs != "never" and len(cards) >= 4 and len(set(cards)) == 1:
        seen.add("bomb")
    if rng.random() < 0.05:
        site.act(seat, "TakeBackCards")
        assert table.take_back() == seat
        assert before == ([table.hand(s) for s in range(table.players)], table.trick, table.turn)
        seen.add("taken back")
        return
    if len(trick["played_cards"]) == table.players:
        site.act(0, "EndTrick")
        there = site.state("Play")
        if table.phase == "play":
            assert site.ask(op="next") == table.turn
        assert sorted(there["landlords_team"]) == [
            i for i, team in enumerate(table.teams) if team == "defend"
        ]
        assert [there["penalties"][str(i)] for i in range(table.players)] == table.fines
        if table.finding_friends:
            friends = there["game_mode"]["FindingFriends"]["friends"]
            theirs = {(f["card"], f["skip"], f["player_id"]) for f in friends}
            assert theirs == set(table.calls)


def finish(site, table, match, early):
    messages = site.act(0, "StartNewGame")
    summary = next(m for m in messages if m["type"] == "EndOfGameSummary")
    result = table.result
    assert result["early"] == early
    assert summary["non_landlords_points"] == result["attack_points"]
    assert summary["landlord_won"] == result["defended"]
    match.score(table)
    there = site.state("Initialize")["propagated"]
    assert there["landlord"] == match.landlord
    assert [RANKS.index(p["level"]) for p in there["players"]] == match.ranks
    assert [p["metalevel"] - 1 for p in there["players"]] == match.laps


def one_round(seed, site):
    """Returns what came up, or None if the original could not play this round."""
    rng, gen = random.Random(seed), np.random.default_rng(seed)
    n = rng.choice([4, 4, 5, 6, 7, 8, 9, 10, 12])
    d = rng.choice([1, 2, 2, 3, 3, 4, n]) if n < 9 else rng.randint(2, 6)
    ff = n % 2 == 1 or rng.random() < 0.5
    last = rng.choice(CHOICES["last_rank"])
    rank = rng.randrange(13 if last == "ace" else 14)
    row = random_rules(gen, np.array([n]), np.array([d]), np.array([rank]))[0]
    house = HouseRules.from_row(row)
    house = HouseRules(
        **{f: getattr(house, f) for f in house.__dataclass_fields__}
        | {"uncapped": True, "last_rank": last, "advance": rng.choice(CHOICES["advance"])}
    )
    landlord = rng.choice([None, *range(n)])
    allowed = [r for r in ranks_in(house, d) if r < 13 or last != "ace"]
    ranks = [rng.choice(allowed) for _ in range(n)]
    if landlord is not None:
        ranks[landlord] = rank
    try:
        table = Table(n, d, ff, landlord=landlord, seed=seed, house=house, ranks=ranks)
    except ValueError:
        return None  # differing ranks may need cards that the kitty rule takes out
    seen = {"cards taken out"} if len(table.deck) < 54 * d else set()
    if table.kitty_size == 0:
        seen.add("no kitty")
    draw(rng, site, table, house, ranks, landlord)
    if not turned_up(site, table):
        return None
    leader = table.landlord
    if table.phase in ("bury", "steal") or table.kitty_size == 0:
        site.act(leader, "PickUpKitty")
    there = site.state("Exchange")
    assert there["landlord"] == leader
    if exchange(rng, site, table, house):
        seen.add("steal")
    trump = site.state("Exchange")["trump"]
    kind, value = next(iter(trump.items()))
    assert table.trump_suit == (None if kind == "NoTrump" else SUITS[value["suit"]])
    call(rng, site, table)
    site.act(leader, "BeginPlay")
    match = Match(n, d, ff, house)
    match.ranks = list(ranks)
    early = False
    while table.phase == "play":
        if rng.random() < 0.2:
            assert table.can_finish == site.allows(0, "EndGameEarly")
            if table.can_finish and rng.random() < 0.05:
                site.act(0, "EndGameEarly")
                table.finish()
                seen.add("early")
                early = True
                break
        play_cards(rng, site, table, house, seen)
    if table.result["back_to_two"]:
        seen.add("jack")
    finish(site, table, match, early)
    return seen


def test_whole_rounds_match():
    site, seen, played = Original(), set(), 0
    try:
        for seed in range(SEED, SEED + ROUNDS):
            try:
                result = one_round(seed, site)
            except Exception as error:
                error.add_note(f"in round {seed}")
                raise
            if result is not None:
                played += 1
                seen |= result
    finally:
        site.close()
    assert played > ROUNDS / 3
    assert {"failed throw", "taken back"} <= seen
