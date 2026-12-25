"""Names for cards. Card numbers are explained in engine/rules.pyx."""

RANKS = ("2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A")
SUITS = ("♠", "♥", "♦", "♣")
LETTERS = {"s": 0, "h": 1, "d": 2, "c": 3, **{s: i for i, s in enumerate(SUITS)}}
SMALL_JOKER, BIG_JOKER = 52, 53


def name(card: int) -> str:
    if card >= SMALL_JOKER:
        return "SJ" if card == SMALL_JOKER else "BJ"
    return RANKS[card % 13] + SUITS[card // 13]


def names(cards) -> str:
    return " ".join(map(name, cards))


def parse(text: str) -> int:
    """'10h', 'Ks', 'a♦', 'sj' or 'bj' to a card number."""
    t = text.strip().lower()
    if t in ("sj", "bj"):
        return SMALL_JOKER if t == "sj" else BIG_JOKER
    rank, suit = t[:-1].upper(), t[-1:]
    if rank not in RANKS or suit not in LETTERS:
        raise ValueError(f"unknown card {text!r}: write rank then suit, like 10h, Ks or bj")
    return LETTERS[suit] * 13 + RANKS.index(rank)


def parse_many(text: str) -> list[int]:
    return [parse(t) for t in text.replace(",", " ").split()]
