"""Evolution: what each member of the population inherits, and who gets to breed."""

from dataclasses import asdict, dataclass

import numpy as np


@dataclass
class Genes:
    """Settings that evolve alongside a member's weights."""

    lr: float
    eps: float  # chance of a random action in self-play
    goal: tuple[float, float, float]  # reward for winning, for levels, for points

    @classmethod
    def random(cls, rng: np.random.Generator) -> "Genes":
        return cls(
            lr=float(np.exp(rng.uniform(np.log(3e-4), np.log(2e-3)))),
            eps=float(np.exp(rng.uniform(np.log(0.01), np.log(0.1)))),
            goal=_normalise(rng.dirichlet((2, 2, 2))),
        )

    def mutate(self, rng: np.random.Generator) -> "Genes":
        goal = np.array(self.goal) * np.exp(rng.normal(0, 0.3, 3))
        return Genes(
            lr=float(np.clip(self.lr * rng.choice([0.7, 1.0, 1.4]), 5e-5, 4e-3)),
            eps=float(np.clip(self.eps * rng.choice([0.7, 1.0, 1.4]), 0.003, 0.15)),
            goal=_normalise(goal),
        )

    def dump(self) -> dict:
        return asdict(self)


def _normalise(goal) -> tuple[float, float, float]:
    goal = np.maximum(goal, 0.02)
    return tuple(float(g) for g in goal / goal.sum())


def select(fitness, error, rng: np.random.Generator, share: float = 1 / 3):
    """Pairs (loser, parent): the bottom of the population is replaced by the top.

    A loser is spared when the gap to its would-be parent is within the noise.
    """
    fitness = np.asarray(fitness)
    order = np.argsort(-fitness)
    k = max(1, int(len(order) * share)) if len(order) > 1 else 0
    pairs = []
    for loser in order[len(order) - k :]:
        parent = int(rng.choice(order[:k]))
        if fitness[parent] - fitness[loser] > 2 * error:
            pairs.append((int(loser), parent))
    return pairs
