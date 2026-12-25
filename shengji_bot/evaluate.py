"""Comparing agents over many rounds, using every CPU core."""

import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from shengji_bot.engine.agent import Agent, run_rounds

# (players, decks, finding friends): share of rounds.
STANDARD = {(4, 2, 0): 1.0}
MIXED = {(4, 2, 0): 0.76, (5, 2, 1): 0.12, (6, 3, 0): 0.12}


def threads() -> int:
    return os.cpu_count() or 1


def sample_games(rng: np.random.Generator, n: int, formats=None) -> np.ndarray:
    """Random rounds in the layout of engine.agent.GAME_FIELDS."""
    formats = formats or STANDARD
    kinds = np.array(list(formats), np.int64)
    share = np.array(list(formats.values()), float)
    games = np.empty((n, 6), np.int64)
    games[:, :3] = kinds[rng.choice(len(kinds), n, p=share / share.sum())]
    games[:, 3] = rng.integers(0, 13, n)
    games[:, 4] = rng.integers(0, games[:, 0])
    games[rng.random(n) < 0.2, 4] = -1  # opening rounds, where the bid picks the landlord
    games[:, 5] = rng.integers(0, 2**62, n)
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
    seated = np.arange(8) < games[:, :1]
    mine, theirs = first & seated, ~first & seated
    mean = lambda x, m: (x * m).sum(1) / m.sum(1)  # noqa: E731
    u, w = utility(outcomes), outcomes[..., 0]
    return (mean(u, mine) - mean(u, theirs)) / 2, (mean(w, mine) - mean(w, theirs)) / 2


def compare(a: Agent, b: Agent, rounds: int, *, seed: int = 0, formats=None, pool=None) -> Score:
    """Play every deal twice with sides swapped, which cancels most of the luck."""
    pairs = max(2, rounds // 2)
    rng = np.random.default_rng(seed)
    games = np.repeat(sample_games(rng, pairs, formats), 2, axis=0)
    first = np.zeros((2 * pairs, 8), bool)
    first[0::2, 0::2] = True
    first[1::2, 1::2] = True
    out, _ = play([a, b], games, ~first, int(rng.integers(2**31)), pool)
    u, w = side_scores(out, games, first)
    u = u.reshape(-1, 2).mean(1)
    return Score(2 * pairs, 0.5 + w.mean() / 2, u.mean(), u.std(ddof=1) / math.sqrt(pairs))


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
