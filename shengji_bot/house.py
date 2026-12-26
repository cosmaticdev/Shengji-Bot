"""House rules: the options of https://github.com/rbtying/shengji that change a round.

The defaults follow https://robertying.com/shengji/rules.html. SITE has the defaults of the
online game instead, which differ in scoring and in the last rank.
"""

from dataclasses import dataclass, fields, replace

import numpy as np

from shengji_bot.cards import RANKS

# Choices in the order of the engine's numbering; the first is the default.
CHOICES = {
    # Between bids of equally many cards: jokers win, also higher suits, or nothing does.
    "bidding": ("joker", "suit", "longer"),
    # How many jokers a no-trump bid takes: two, one per deck, one per deck but one less for
    # the big joker, or no such bids at all.
    "joker_bids": ("two", "all", "all-but-one", "never"),
    # Who has the top bid may add the same card, or bid anything higher; or an earlier bidder
    # may also match the top bid with the card they bid before.
    "reinforce": ("same", "overturn", "match"),
    # If nobody bids: the first kitty card names trump, or the first joker or card of the rank.
    "kitty_bid": ("first", "rank"),
    # Cards that may name a friend: no trumps; any; no trumps nor aces; no trumps nor points.
    "friend_cards": ("plain", "any", "not-highest", "no-points"),
    # What following suit does not ask for: nothing; splitting tuples longer than those led;
    # tractors unless one was led; both of these; or any kind of tuple or tractor.
    "protect": ("none", "longer", "tractors", "both", "all"),
    # To beat a throw by trumping it, win every part, the highest card, or the longest parts.
    "throw_win": ("all", "highest", "longest"),
    # Four or more identical cards beat everything of that size but a higher bomb, and can be
    # played: never, whatever was led, or only in the suit led, in trumps, or without that suit.
    "bombs": ("never", "any", "follow"),
    # Ranks that have to be defended before moving on: the last ones, also 5, 10 and K, or none.
    "advance": ("last", "points", "free"),
    "last_rank": ("ace", "no-trump"),
}
# These matter between rounds. The engine, which plays single rounds, is not told.
MATCH_ONLY = ("advance", "last_rank")


@dataclass(frozen=True)
class HouseRules:
    friends: int = 0  # how many to name when finding friends; 0: half the players, less one
    kitty: int | None = None  # its size; None: the usual size
    power: bool = False  # kitty points times 2^n rather than 2n for an n-card last trick unit
    throw_penalty: bool = False  # ten points for a failed throw
    bonus: bool = False  # an extra level for defending with fewer friends than named
    uncapped: bool = False  # neither side is limited to three levels
    single_join: bool = False  # a friend card played by a member of the team does not count
    first_bidder: bool = False  # in the opening round the first bidder leads, not the highest
    bidding: str = "joker"
    joker_bids: str = "two"
    reinforce: str = "same"
    kitty_bid: str = "first"
    friend_cards: str = "plain"
    protect: str = "none"
    throw_win: str = "all"
    tractor_width: int = 2  # copies of each card a tractor needs
    tractor_length: int = 2  # and how many cards in a row
    bombs: str = "never"
    rainbow: int = 0  # fewest cards of one rank, over four suits, that may be led; 0: never
    jacks: bool = False  # at rank jack, losing the last trick to one jack: defenders go to two
    steal: bool = False  # after the kitty is buried, a higher bid may take it and change trump
    step: int = 20  # points per level and deck
    step_extra: int = 0  # added to the points per level, whatever the number of decks
    turnover: int = 2  # levels' worth of points that win the attackers the deal
    deadzone: int = 1  # further ones before they gain a level
    even_steps: bool = False  # no special level for keeping the attackers to zero
    lowest: tuple[int, ...] = ()  # the lowest rank in each deck; the others start from two
    no_small: int = 0  # decks without a small joker
    no_big: int = 0  # decks without a big joker
    advance: str = "last"
    last_rank: str = "ace"

    def __post_init__(self):
        for name, allowed in CHOICES.items():
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name} must be one of {', '.join(allowed)}")
        least = {"friends": 0, "tractor_width": 1, "tractor_length": 1, "step": 0, "turnover": 1,
                 "deadzone": 0, "no_small": 0, "no_big": 0}  # fmt: skip
        for name, low in least.items():
            if not low <= getattr(self, name) <= 1000:
                raise ValueError(f"{name} must be at least {low}")
        if self.rainbow and not 4 <= self.rainbow <= 64:
            raise ValueError("a rainbow takes at least 4 cards")
        if self.kitty is not None and self.kitty < 0:
            raise ValueError("a kitty cannot have fewer than 0 cards")
        if max(self.tractor_width, self.tractor_length) > 64 or abs(self.step_extra) > 10_000:
            raise ValueError("tractor sizes go up to 64 and step_extra up to 10,000")
        if len(self.lowest) > 16 or any(not 0 <= r <= 12 for r in self.lowest):
            raise ValueError("lowest takes ranks 0 (two) to 12 (ace), for up to 16 decks")
        object.__setattr__(self, "lowest", tuple(sorted(r for r in self.lowest if r)))

    def row(self) -> list[int]:
        """The engine's numbering. Every default is 0."""
        row = []
        for f in fields(self):
            value = getattr(self, f.name)
            if f.name in MATCH_ONLY:
                continue
            if f.name in CHOICES:
                row.append(CHOICES[f.name].index(value))
            elif f.name == "kitty":
                row.append(0 if value is None else value + 1)
            elif f.name == "lowest":
                row += [_pack(value[:8]), _pack(value[8:])]
            else:
                row.append(int(value) - int(f.default))
        return row

    @classmethod
    def from_row(cls, row) -> "HouseRules":
        row, values = list(map(int, row)), {}
        for f in fields(cls):
            if f.name in MATCH_ONLY:
                continue
            value = row.pop(0)
            if f.name in CHOICES:
                value = CHOICES[f.name][value]
            elif f.name == "kitty":
                value = value - 1 if value else None
            elif f.name == "lowest":
                value = tuple(v >> 4 * i & 15 for v in (value, row.pop(0)) for i in range(8))
            else:
                value = f.type(value + int(f.default))
            values[f.name] = value
        return cls(**values)

    def trick_rules(self) -> tuple[int, ...]:
        """The part that Rules in engine/rules.pyx takes."""
        return (
            CHOICES["protect"].index(self.protect),
            CHOICES["throw_win"].index(self.throw_win),
            self.tractor_width - 2,
            self.tractor_length - 2,
            CHOICES["bombs"].index(self.bombs),
            self.rainbow,
        )

    @classmethod
    def parse(cls, text: str) -> "HouseRules":
        """'page', 'site', or either with changes, such as 'site,friends=2,power,kitty_bid=rank'.

        Ranks are written as on the cards: 'lowest=5/5' plays two decks without 2, 3 and 4.
        """
        base, *changes = text.split(",")
        if base not in ("page", "site"):
            base, changes = "page", [base, *changes]
        known, values = {f.name: f.type for f in fields(cls)}, {}
        for change in changes:
            name, _, value = change.strip().partition("=")
            name = name.replace("-", "_")
            if name not in known:
                raise ValueError(f"no house rule {name!r}; there are {', '.join(known)}")
            if known[name] is bool:
                if value not in ("", "on", "off"):
                    raise ValueError(f"{name} is on or off")
                values[name] = value != "off"
            elif name == "lowest":
                try:
                    values[name] = tuple(RANKS.index(r.upper()) for r in value.split("/"))
                except ValueError:
                    raise ValueError(f"lowest takes ranks like 5/5, not {value!r}") from None
            elif name == "kitty" and value == "usual":
                values[name] = None
            else:
                values[name] = value if name in CHOICES else int(value)
        return replace(SITE if base == "site" else PAGE, **values)


def _pack(ranks) -> int:
    return sum(r << 4 * i for i, r in enumerate(ranks))


PAGE = HouseRules()
SITE = HouseRules(bonus=True, uncapped=True, last_rank="no-trump")
COLUMNS = len(PAGE.row())


def ranks_in(house: HouseRules, decks: int) -> range:
    """The ranks whose cards are in the decks, and no-trump."""
    return range(0 if len(house.lowest) < decks else min(house.lowest), 14)


def random_rules(rng: np.random.Generator, players, decks, ranks=None) -> np.ndarray:
    """Rows of random house rules that fit each table, with finding friends or without.

    Common options are at their default half the time or more, and rarer ones more often, so
    that single changes are common. `ranks` have to stay in the decks.
    """
    # The engine imports this module.
    from shengji_bot.engine.game import check_house

    n = len(players)
    names = [f.name for f in fields(HouseRules) if f.name not in MATCH_ONLY]
    at = {name: i for i, name in enumerate(names)}
    rows = np.zeros((n, COLUMNS), np.int64)

    def sometimes(share, values):
        return np.where(rng.random(n) < share, values, 0)

    def one_of(*values):
        return rng.choice(values, n)

    for name in names[2:13]:
        rows[:, at[name]] = sometimes(0.5, rng.integers(0, len(CHOICES.get(name, (0, 1))), n))
    for name in ("protect", "throw_win", "bombs", "jacks", "steal"):
        rows[:, at[name]] = sometimes(0.25, rng.integers(0, len(CHOICES.get(name, (0, 1))), n))
    rows[:, 0] = sometimes(0.3, rng.integers(1, np.minimum(14, players - 2) + 1))
    # Any number of cards that deals evenly, up to about twenty, and sometimes one that does not.
    size = (54 * decks) % players + players * rng.integers(0, 20 // players + 1)
    rows[:, 1] = sometimes(0.3, 1 + size)
    rows[:, 1] = np.where(rng.random(n) < 0.05, 1 + rng.integers(0, 21, n), rows[:, 1])
    rows[:, at["tractor_width"]] = np.where(decks > 2, sometimes(0.1, one_of(1)), 0)
    rows[:, at["tractor_length"]] = sometimes(0.1, one_of(1, 2))
    rows[:, at["rainbow"]] = sometimes(0.15, one_of(4, 4, 5, 6))
    rows[:, at["step"]] = sometimes(0.1, one_of(-10, -5, 5, 10))
    rows[:, at["step_extra"]] = sometimes(0.05, one_of(-10, -5, 5, 10))
    rows[:, at["turnover"]] = sometimes(0.1, one_of(-1, 1))
    rows[:, at["deadzone"]] = sometimes(0.1, one_of(-1, 1))
    rows[:, at["even_steps"]] = sometimes(0.1, one_of(1))
    short = rng.random(n) < 0.1
    low = rng.integers(1, 5, n)
    for i in range(16):  # some decks, or all of them, without the lowest ranks
        there = short & (i < decks) & (rng.random(n) < 0.7)
        rows[there, at["lowest"] + i // 8] += low[there] << 4 * (i % 8)
    rows[:, -2] = sometimes(0.05, rng.integers(0, decks + 1))
    rows[:, -1] = sometimes(0.05, rng.integers(0, decks + 1))
    # Some of these do not go together. Take back the unusual ones there, then all.
    ranks = np.full(n, 13) if ranks is None else ranks
    unusual = [1, *range(at["step"], COLUMNS)]
    for row, p, d, r in zip(rows, players.tolist(), decks.tolist(), ranks.tolist(), strict=True):
        try:
            check_house(row, p, d, True, (r,))
        except ValueError:
            row[unusual] = 0
    return rows
