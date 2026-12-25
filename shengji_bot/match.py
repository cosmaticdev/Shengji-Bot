"""A whole match: rounds are played until somebody defends successfully at ace."""

from shengji_bot.engine.game import Table

ACE = 12


class Match:
    """Tracks each player's rank and who leads. Call `deal`, play the table, then `score`."""

    def __init__(self, players=4, decks=2, finding_friends=False):
        self.players, self.decks, self.finding_friends = players, decks, finding_friends
        self.ranks = [0] * players
        self.landlord = None
        self.winners: list[int] = []

    def deal(self, seed=None) -> Table:
        rank = self.ranks[self.landlord] if self.landlord is not None else 0
        return Table(self.players, self.decks, self.finding_friends, rank, self.landlord, seed)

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
            if won == "defend" and self.ranks[seat] == ACE and table.rank == ACE:
                self.winners.append(seat)
            # Nobody may skip ace: it has to be defended.
            gained[seat] = min(abs(result["levels"]), ACE - self.ranks[seat])
            self.ranks[seat] += gained[seat]
        # The deal passes to the next player on the winning side.
        for step in range(1, self.players + 1):
            seat = (table.landlord + step) % self.players
            if table.teams[seat] == won:
                self.landlord = seat
                break
        return gained
