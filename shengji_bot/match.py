"""A whole match: rounds are played until somebody defends successfully at the last rank."""

from shengji_bot.engine.game import Table
from shengji_bot.house import PAGE

ACE = 12


class Match:
    """Tracks each player's rank and who leads. Call `deal`, play the table, then `score`.

    By the rules page the last rank is ace. With any other house rules it is the no-trump
    rank after it, as in the online game.
    """

    def __init__(self, players=4, decks=2, finding_friends=False, house=PAGE):
        self.players, self.decks, self.finding_friends = players, decks, finding_friends
        self.house = house
        self.last = ACE if house == PAGE else ACE + 1
        self.ranks = [0] * players
        self.landlord = None
        self.winners: list[int] = []

    def deal(self, seed=None) -> Table:
        rank = self.ranks[self.landlord] if self.landlord is not None else 0
        return Table(
            self.players, self.decks, self.finding_friends, rank, self.landlord, seed, self.house
        )

    def score(self, table: Table) -> list[int]:
        """Apply a finished round. Returns the levels each player gained."""
        result = table.result
        if result is None:
            raise ValueError("the round is not over")
        won = "defend" if result["defended"] else "attack"
        gained = [0] * self.players
        for seat, team in enumerate(table.teams):
            if team != won:
                continue
            rank = self.ranks[seat]
            if rank < ACE:
                # Nobody may skip ace: it has to be defended.
                gained[seat] = min(abs(result["levels"]), ACE - rank)
            elif won == "defend" and rank < self.last:
                gained[seat] = 1
            elif won == "defend" and table.rank == self.last:
                self.winners.append(seat)
            self.ranks[seat] += gained[seat]
        # The deal passes to the next player on the winning side.
        for step in range(1, self.players + 1):
            seat = (table.landlord + step) % self.players
            if table.teams[seat] == won:
                self.landlord = seat
                break
        return gained
