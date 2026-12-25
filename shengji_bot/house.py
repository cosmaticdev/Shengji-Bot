"""House rules: the options of https://github.com/rbtying/shengji that change a round.

The defaults follow https://robertying.com/shengji/rules.html. SITE has the defaults of the
online game instead, which differ in scoring.
"""

from dataclasses import astuple, dataclass, fields, replace

import numpy as np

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
}


@dataclass(frozen=True)
class HouseRules:
    friends: int = 0  # how many to name when finding friends; 0: half the players, less one
    kitty: int = 0  # its size, which must let the cards be dealt evenly; 0: the usual size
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

    def __post_init__(self):
        for name, allowed in CHOICES.items():
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name} must be one of {', '.join(allowed)}")

    def row(self) -> list[int]:
        """The engine's numbering."""
        pairs = zip(fields(self), astuple(self), strict=True)
        return [CHOICES[f.name].index(v) if f.name in CHOICES else int(v) for f, v in pairs]

    @classmethod
    def parse(cls, text: str) -> "HouseRules":
        """'page', 'site', or either with changes, such as 'site,friends=2,power,kitty_bid=rank'."""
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
            else:
                values[name] = value if name in CHOICES else int(value)
        return replace(SITE if base == "site" else PAGE, **values)


PAGE = HouseRules()
SITE = HouseRules(bonus=True, uncapped=True)
COLUMNS = len(fields(HouseRules))


def random_rules(rng: np.random.Generator, players, decks) -> np.ndarray:
    """Rows of random house rules that fit each table. Every rule is at its default half the time
    or more, so that single changes are common."""
    n = len(players)
    names = [f.name for f in fields(HouseRules)]
    rows = np.zeros((n, COLUMNS), np.int64)
    for i, name in enumerate(names[2:], 2):
        choices = len(CHOICES.get(name, (0, 1)))
        rows[:, i] = np.where(rng.random(n) < 0.5, 0, rng.integers(0, choices, n))
    change = rng.random(n) < 0.3
    rows[:, 0] = np.where(change, rng.integers(1, np.minimum(3, players - 2) + 1), 0)
    # Other kitties that deal evenly: 1 to 20 cards.
    least = (54 * decks - 1) % players + 1
    sizes = least + players * rng.integers(0, (20 - least) // players + 1)
    rows[:, 1] = np.where(rng.random(n) < 0.3, sizes, 0)
    return rows
