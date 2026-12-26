"""A whole match: rounds are played until somebody defends successfully at the last rank."""

from shengji_bot.engine.game import Table
from shengji_bot.house import PAGE

ACE = 12
NO_TRUMP = 13
POINTS = (3, 8, 11)  # five, ten and king


class Match:
    """Tracks each player's rank and who leads. Call `deal`, play the table, then `score`.

    House rules say which rank is the last, ace or no-trump, and which have to be defended.
    Whoever wins the match goes back to two, so that it can go on; `laps` counts how often.
    """

    def __init__(self, players=4, decks=2, finding_friends=False, house=PAGE):
        self.players, self.decks, self.finding_friends = players, decks, finding_friends
        self.house = house
        self.last = ACE if house.last_rank == "ace" else NO_TRUMP
        self.ranks = [0] * players
        self.laps = [0] * players
        self.landlord = None
        self.winners: list[int] = []

    def deal(self, seed=None) -> Table:
        """Without a landlord everyone bids with cards of their own rank."""
        return Table(
            self.players, self.decks, self.finding_friends, landlord=self.landlord, seed=seed,
            house=self.house, ranks=self.ranks,
        )  # fmt: skip

    def _guarded(self, rank: int) -> bool:
        """Whether only a defender may leave this rank, and only as the first level gained."""
        if self.house.advance == "free":
            return False
        if rank == self.last or (rank == ACE and self.last == NO_TRUMP):
            return True
        return self.house.advance == "points" and rank in POINTS

    def score(self, table: Table) -> list[int]:
        """Apply a finished round. Returns the levels each player gained."""
        result = table.result
        if result is None:
            raise ValueError("the round is not over")
        won = "defend" if result["defended"] else "attack"
        gained = [0] * self.players
        for seat, team in enumerate(table.teams):
            if team == "defend" and result["back_to_two"]:
                self.ranks[seat] = 0
            if team != won:
                continue
            for step in range(abs(result["levels"])):
                rank = self.ranks[seat]
                if self._guarded(rank) and (
                    won == "attack"
                    or step > 0
                    # No-trump has to be defended by a landlord at that rank.
                    or (rank == NO_TRUMP and table.rank != NO_TRUMP)
                ):
                    break
                gained[seat] += 1
                if rank == self.last:
                    self.laps[seat] += 1
                    self.ranks[seat] = 0
                    if seat not in self.winners:
                        self.winners.append(seat)
                else:
                    self.ranks[seat] += 1
        # The deal passes to the next player on the winning side.
        for step in range(1, self.players + 1):
            seat = (table.landlord + step) % self.players
            if table.teams[seat] == won:
                self.landlord = seat
                break
        return gained
