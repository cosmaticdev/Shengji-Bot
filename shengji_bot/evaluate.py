"""Comparing agents over many rounds, using every CPU core."""

import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from shengji_bot.engine.agent import SEATS, Agent, run_rounds
from shengji_bot.engine.basics import RULES
from shengji_bot.house import COLUMNS, PAGE, SITE, HouseRules, random_rules, ranks_in

# (players, decks, finding friends): share of rounds.
STANDARD = {(4, 2, 0): 1.0}
# 4-8 players with 1-4 decks, fixed teams or finding friends.
EVERY = {
    (n, d, ff): 1.0
    for n in range(4, 9) for d in (1, 2, 3, 4) for ff in (0, 1) if ff or n % 2 == 0
}  # fmt: skip
# The engine deals up to 16 players and as many decks as players. These stand for the rest.
LARGE = {
    (n, d, ff): 1.0
    for n, d in ((5, 5), (6, 6), (8, 8), (9, 4), (10, 5), (12, 6), (13, 6), (16, 8), (16, 16))
    for ff in (0, 1) if ff or n % 2 == 0
}  # fmt: skip
# For training: all of them, the common game most, and usual numbers of decks more than others.
# Large ones are rare, as they take many times longer to play.
MIXED = {
    (n, d, ff): 12.0 if (n, d, ff) == (4, 2, 0) else 2.0 if d == n // 2 else 1.0
    for n, d, ff in EVERY
} | dict.fromkeys(LARGE, 0.1)


def threads() -> int:
    return os.cpu_count() or 1


def sample_games(
    rng: np.random.Generator, n: int, formats=None, house: HouseRules | str = PAGE
) -> np.ndarray:
    """Random rounds in the layout of engine.agent.GAME_FIELDS, with house rules.

    house="mixed" plays half of them by the rules page, a quarter by the defaults of the
    online game and a quarter by random house rules. Rounds that are not by the page may be
    at the no-trump rank after ace.
    """
    formats = formats or STANDARD
    kinds = np.array(list(formats), np.int64)
    share = np.array(list(formats.values()), float)
    games = np.empty((n, 6 + COLUMNS), np.int64)
    games[:, :3] = kinds[rng.choice(len(kinds), n, p=share / share.sum())]
    games[:, 3] = rng.integers(0, 13, n)
    games[:, 4] = rng.integers(0, games[:, 0])
    games[rng.random(n) < 0.2, 4] = -1  # opening rounds, where the bid picks the landlord
    games[:, 5] = rng.integers(0, 2**62, n)
    if house != "mixed":
        games[:, 6:] = house.row()
        if house != PAGE:
            games[:, 3] = rng.integers(0, 14, n)
        for d in set(games[:, 1].tolist()) if house.lowest else ():
            allowed, at = ranks_in(house, d), games[:, 1] == d
            games[at, 3] = rng.integers(allowed.start, allowed.stop, int(at.sum()))
        return games
    kind = rng.choice(3, n, p=(0.5, 0.25, 0.25))
    games[:, 6:] = np.array([PAGE.row(), SITE.row(), SITE.row()])[kind]
    some = kind == 2
    games[kind > 0, 3] = rng.integers(0, 14, int((kind > 0).sum()))
    games[some, 6:] = random_rules(rng, games[some, 0], games[some, 1], games[some, 3])
    return games


def utility(outcomes: np.ndarray) -> np.ndarray:
    """Levels won or lost in a round, with half a level for holding the deal."""
    return 3 * outcomes[..., 1] + 0.5 * outcomes[..., 0]


def play(agents: list[Agent], games, seats, seed: int, pool=None, chunk: int = 0):
    """run_rounds split over threads. Returns outcomes and attackers' points per round."""
    n = len(games)
    workers = threads()
    chunk = chunk or max(1, math.ceil(n / (workers * 4)))
    seats = np.ascontiguousarray(seats, np.int32)

    def part(i):
        return run_rounds(agents, games[i : i + chunk], seats[i : i + chunk], seed + i)[:2]

    if pool is None:
        with ThreadPoolExecutor(workers) as own:
            parts = list(own.map(part, range(0, n, chunk)))
    else:
        parts = list(pool.map(part, range(0, n, chunk)))
    return tuple(np.concatenate(p) for p in zip(*parts, strict=True))


@dataclass
class Score:
    """How one agent did against another, from the first one's side."""

    rounds: int
    win_rate: float  # share of rounds won
    levels: float  # mean utility per round
    error: float  # standard error of `levels`

    def __str__(self):
        return f"{self.win_rate:6.1%} won, {self.levels:+.2f} ± {self.error:.2f} levels/round"


def side_scores(outcomes, games, first):
    """Per-round (utility, win) of the seats marked `first` relative to the others."""
    seated = np.arange(SEATS) < games[:, :1]
    mine, theirs = first & seated, ~first & seated
    mean = lambda x, m: (x * m).sum(1) / m.sum(1)  # noqa: E731
    u, w = utility(outcomes), outcomes[..., 0]
    return (mean(u, mine) - mean(u, theirs)) / 2, (mean(w, mine) - mean(w, theirs)) / 2


def duel(a: Agent, b: Agent, deals: np.ndarray, seed: int, pool=None):
    """Play every deal twice with sides swapped, which cancels most of the luck.

    Returns a's (utility, win) per deal, where 0 is even and a win counts from -1 to 1.
    """
    games = np.repeat(deals, 2, axis=0)
    first = np.zeros((len(games), SEATS), bool)
    first[0::2, 0::2] = True
    first[1::2, 1::2] = True
    out, _ = play([a, b], games, ~first, seed, pool)
    return [x.reshape(-1, 2).mean(1) for x in side_scores(out, games, first)]


def score(u: np.ndarray, w: np.ndarray) -> Score:
    return Score(2 * len(u), 0.5 + w.mean() / 2, u.mean(), u.std(ddof=1) / math.sqrt(len(u)))


def compare(
    a: Agent, b: Agent, rounds: int, *, seed: int = 0, formats=None, house=PAGE, pool=None
) -> Score:
    """How a does against b over a fixed number of rounds."""
    rng = np.random.default_rng(seed)
    deals = sample_games(rng, max(2, rounds // 2), formats, house)
    return score(*duel(a, b, deals, int(rng.integers(2**31)), pool))


def habits(agent: Agent, other: Agent | None = None, rounds: int = 4000, *, seed: int = 0,
           formats=None, house=PAGE, pool=None) -> dict[str, tuple[int, float]]:  # fmt: skip
    """How well an agent with slot 0 keeps to the rules of engine/basics.pyx.

    It plays with copies of itself, or against `other`. Gives, for each rule, how often it came
    up and the share of those times that the agent kept to it.
    """
    games = sample_games(np.random.default_rng(seed), rounds, formats, house)
    seats = np.zeros((rounds, SEATS), np.int32)
    if other is not None:
        seats[(np.arange(SEATS) + np.arange(rounds)[:, None]) % 2 == 1] = 1
    agents = [agent] if other is None else [agent, other]
    step = max(1, math.ceil(rounds / (threads() * 4)))

    def part(i):
        tally = np.zeros((1, 2 * len(RULES)), np.int64)
        run_rounds(agents, games[i : i + step], seats[i : i + step], seed + i, tally=tally)
        return tally[0]

    starts = range(0, rounds, step)
    if pool is None:
        with ThreadPoolExecutor(threads()) as own:
            total = sum(own.map(part, starts))
    else:
        total = sum(pool.map(part, starts))
    came_up, kept = total[0::2], total[1::2]
    return {
        rule: (int(n), float(k / n) if n else math.nan)
        for rule, n, k in zip(RULES, came_up, kept, strict=True)
    }


# Standard errors that settle a comparison. Looking again after every batch gives chance more
# opportunities, so this is stricter than the usual 2; it is wrong in well under 1% of cases.
SURE = 3.5


@dataclass
class Verdict:
    total: Score
    formats: dict[tuple, Score]  # the same, by table format
    seconds: float

    @property
    def settled(self) -> bool:
        return self.total.rounds >= 400 and abs(self.total.levels) > SURE * self.total.error


def settle(a: Agent, b: Agent, *, formats=None, house=PAGE, rounds=20_000, seconds=math.inf, seed=0,
           early=True, progress=None) -> Verdict:  # fmt: skip
    """Play until it is clear which agent is better, or a limit is reached.

    Every format gets the same number of deals. With early=False all rounds are played.
    """
    kinds = list(formats or STANDARD)
    rng = np.random.default_rng(seed)
    start, results = time.monotonic(), {k: [] for k in kinds}
    size, played = 4, 0  # deals per format in the next batch
    with ThreadPoolExecutor(threads()) as pool:
        while True:
            began = time.monotonic()
            left = math.ceil((rounds / 2 - played) / len(kinds))
            size = max(2, min(size, left))
            deals = np.concatenate([sample_games(rng, size, {k: 1.0}, house) for k in kinds])
            # Mixed up, so that every thread gets slow and fast formats alike.
            order = rng.permutation(len(deals))
            back = np.argsort(order)
            u, w = duel(a, b, deals[order], int(rng.integers(2**31)), pool)
            for i, k in enumerate(kinds):
                part = back[i * size : (i + 1) * size]
                results[k].append((u[part], w[part]))
            played += len(deals)
            each = {
                k: [np.concatenate(x) for x in zip(*r, strict=True)] for k, r in results.items()
            }
            now = time.monotonic()
            verdict = Verdict(
                score(*(np.concatenate(x) for x in zip(*each.values(), strict=True))),
                {k: score(*x) for k, x in each.items()},
                now - start,
            )
            if progress:
                progress(verdict)
            if played * 2 >= rounds or now - start >= seconds or (early and verdict.settled):
                return verdict
            # Aim for batches of a few seconds that fit in the time left.
            pace = (now - began) / size
            size = max(2, min(4 * size, int(min(5, seconds - (now - start)) / pace)))


def elo(wins: np.ndarray) -> np.ndarray:
    """Ratings with mean 0 from a matrix of win rates (Bradley-Terry fit)."""
    n = len(wins)
    p = np.clip(wins, 0.005, 0.995)
    strength = np.ones(n)
    for _ in range(1000):
        for i in range(n):
            others = [j for j in range(n) if j != i]
            won = sum(p[i, j] for j in others)
            strength[i] = won / sum(1 / (strength[i] + strength[j]) for j in others)
        strength /= np.exp(np.log(strength).mean())
    return 400 * np.log10(strength)
