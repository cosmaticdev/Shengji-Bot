"""Play against the bots in a terminal."""

from shengji_bot.cards import RANKS, SUITS, name, names, parse_many
from shengji_bot.engine.agent import Player
from shengji_bot.house import PAGE
from shengji_bot.match import Match

HELP = """Cards are written rank then suit letter: 10h, Ks, 5d, Ac; jokers are sj and bj.
  play or bury   type the cards, e.g.  5h 5h
  bid            type the cards you show, e.g.  2s 2s ; press Enter to pass
  name a friend  card and copy, e.g.  As 1  (1 = whoever plays the first ace of spades)
  hint           what a bot would play
  end            stop early, once the points still out cannot change the result
  quit"""


class Quit(Exception):
    pass


def show_hand(table, seat) -> str:
    hand = table.hand(seat)
    if table.phase == "draw":
        rank = bid_rank(table, seat)
        groups = {s: [c for c in hand if c < 52 and c // 13 == s] for s in range(4)}
        groups[4] = [c for c in hand if c >= 52 or c % 13 == rank]
        for s in range(4):
            groups[s] = [c for c in groups[s] if c not in groups[4]]
        label = "rank/jokers"
    else:
        groups = {
            s: sorted(
                (c for c in hand if table.effective_suit(c) == s),
                key=lambda c: (table.strength(c), c),
            )
            for s in range(5)
        }
        label = "trump"
    parts = [f"{label if s == 4 else SUITS[s]}: {names(g)}" for s, g in groups.items() if g]
    return "   ".join(parts)


def bid_rank(table, seat):
    """In the opening round everybody bids with cards of their own rank."""
    return table.ranks[seat] if table.opening else table.rank


def rank_name(rank):
    return RANKS[rank] if rank < len(RANKS) else "no-trump"


class Terminal:
    def __init__(
        self, bots, players=4, decks=2, finding_friends=False, seed=None, ask=input, adviser=None,
        house=PAGE,
    ):  # fmt: skip
        """bots[i] is the Agent in seat i + 1; you sit in seat 0. The adviser gives hints."""
        self.match = Match(players, decks, finding_friends, house)
        self.seed = seed
        self.players = {
            i + 1: Player(b, None if seed is None else seed + i) for i, b in enumerate(bots)
        }
        self.adviser = Player(adviser or bots[0], seed)
        self.ask = ask

    def prompt(self, table, text):
        while True:
            try:
                line = self.ask(text).strip()
            except EOFError:
                raise Quit from None
            if line.lower() in ("quit", "exit", "q"):
                raise Quit
            if line.lower() in ("help", "?"):
                print(HELP)
            elif line.lower() == "hint":
                self.hint(table)
            else:
                return line

    def hint(self, table):
        if table.phase != "play":
            print("Hints are for playing cards.")
            return
        for cards, value in self.adviser.rank_plays(table)[:3]:
            print(f"  {names(cards):24} value {value:+.2f}")

    def who(self, seat):
        return "You" if seat == 0 else f"Bot {seat}"

    def human(self, table):
        """One action by the person in seat 0; asks again until it is legal."""
        phase = table.phase
        print(f"\nYour hand  {show_hand(table, 0)}")
        while True:
            try:
                if phase in ("draw", "steal"):
                    top = table.top_bid
                    now = f"{self.who(top[0])} with {names([top[1]] * top[2])}" if top else "none"
                    if phase == "steal":
                        now += "; a higher one takes the kitty"
                    line = self.prompt(table, f"Bid now: {now}. Show cards or Enter to pass: ")
                    if not line:
                        return table.pass_bid()
                    cards = parse_many(line)
                    if len(set(cards)) != 1:
                        raise ValueError("a bid is one or more copies of the same card")
                    table.bid(cards[0], len(cards))
                elif phase == "bury":
                    line = self.prompt(table, f"Bury {table.kitty_size} cards: ")
                    cards = parse_many(line)
                    if len(cards) != table.kitty_size:
                        raise ValueError(f"choose exactly {table.kitty_size} cards")
                    table.bury(cards)
                elif phase == "call":
                    parts = self.prompt(table, "Name a friend (card, copy): ").split()
                    if len(parts) != 2 or not parts[1].isdigit():
                        raise ValueError("write a card and which copy, like: As 1")
                    table.call(parse_many(parts[0])[0], int(parts[1]) - 1)
                else:
                    line = self.prompt(table, "Play: ")
                    if line.lower() == "end":
                        table.finish()
                        return None
                    cards = parse_many(line)
                    led = table.play(cards, self.reading(table, cards))
                    if len(led) != len(cards):
                        print(f"The throw fails; you lead {names(led)}.")
                    return led
                return None
            except ValueError as error:
                print(f"  {error}")

    def reading(self, table, cards):
        """Ask how to lead cards that make up units in several ways."""
        if table.trick or not table.is_legal(cards):
            return None
        ways = table.readings(cards)
        if len(ways) == 1:
            return None
        for i, units in enumerate(ways):
            print(f"  {i + 1}: " + " | ".join(names(sorted(c * n)) for n, c in units))
        line = self.prompt(table, "Lead them as (number, Enter for 1): ") or "1"
        if not line.isdigit() or not 1 <= int(line) <= len(ways):
            raise ValueError("write one of the numbers")
        return ways[int(line) - 1]

    def round(self):
        table = self.match.deal(self.seed)
        if self.seed is not None:
            self.seed += 1
        mine = rank_name(bid_rank(table, 0))
        print(f"\n=== New round, {'your' if table.opening else 'trump'} rank {mine} ===")
        trump, captured = None, 0
        while table.phase != "done":
            seat, before = table.turn, table.phase
            if before != "draw" and trump != (table.trump_suit, table.burier):
                trump = table.trump_suit, table.burier
                suit = "no trump" if table.trump_suit is None else SUITS[table.trump_suit]
                lead, has = self.who(table.landlord), self.who(table.burier)
                print(f"\nTrump is {rank_name(table.rank)} {suit}; {lead} lead(s).")
                if table.burier != table.landlord:
                    print(f"{has} took the kitty.")
            if before == "play" and not table.trick:
                print(f"\n-- attackers have {table.attack_points} --")
            if seat == 0:
                did = self.human(table)
            else:
                _, did = self.players[seat].act(table)
            if before == "play" and did:
                print(f"{self.who(seat):>6}: {names(did)}")
                if not table.trick:
                    points = sum(table.points)
                    print(f"        {self.who(table.trick_winner)} took {points - captured}")
                    captured = points
            elif before in ("draw", "steal") and seat and did:
                print(f"{self.who(seat)} bids {names([did[0]] * did[1])}")
            elif before == "call":
                card, nth, _ = table.calls[-1]
                print(f"Friend: whoever plays {name(card)}, copy {nth + 1}")
        result = table.result
        side = "defenders" if result["defended"] else "attackers"
        print(f"\nKitty: {names(table.kitty())} (worth {result['kitty_bonus']} to the attackers)")
        print(f"The {side} win with {result['attack_points']} attacking points.")
        if result["back_to_two"]:
            print("The last trick fell to a jack: the defenders go back to two.")
        self.match.score(table)
        ranks = (f"{self.who(s)} {rank_name(r)}" for s, r in enumerate(self.match.ranks))
        print("Ranks: " + ", ".join(ranks))

    def run(self):
        print(HELP)
        try:
            while not self.match.winners:
                self.round()
            print("\nMatch over. Winners: " + ", ".join(map(self.who, self.match.winners)))
        except (Quit, KeyboardInterrupt):
            print("\nBye.")
