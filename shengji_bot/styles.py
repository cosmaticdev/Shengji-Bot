"""Ways to play that did not come from self-play, for the bot of engine/doubleup.pyx.

Bots that only ever meet each other can agree on habits that work with nobody else. These
opponents and partners play by rules of thumb instead, each weighing them differently.
"""

import numpy as np

from shengji_bot.engine.agent import Agent

SCRIPTED = ("random", "rules", "doubleup")
PLAIN = (0.0,) * 64
# models/policy.txt of https://github.com/maohuajie1114/shengji, version ee0f3c60f872: the
# result of 3.2 million games of training. MIT licence, see THIRD_PARTY_NOTICES.md.
TRAINED = (
    -2.782, 1.699, -1.461, 2.578, -0.586, -1.784, -2.800, 1.785,
    2.800, -0.562, 1.865, 0.249, 1.020, -0.713, 2.800, 1.965,
    2.800, 2.793, 0.703, 2.466, 2.800, -2.561, 2.722, 1.024,
    2.800, -1.590, 1.147, 2.313, 2.225, 1.562, 0.352, 2.641,
    1.729, 0.200, -0.403, -1.326, 2.585, 2.328, -2.800, -1.735,
    -2.705, 1.334, 2.785, -2.800, 1.161, -1.162, -0.390, 1.145,
    0.061, -0.565, 0.105, -2.520, 1.193, -2.472, -2.800, -1.874,
    -1.762, 1.126, -2.604, -0.364, -0.014, -0.340, -1.788, 2.560,
)  # fmt: skip
LIMIT = 2.8  # that training kept every number within this


def trained(**kw) -> Agent:
    """The strongest of them."""
    return Agent("styled", style=TRAINED, **kw)


def scripted(name: str, **kw) -> Agent | None:
    """A bot that is known by its name rather than by a model file."""
    if name == "doubleup":
        return trained(**kw)
    return Agent(name, **kw) if name in SCRIPTED else None


def random_style(rng: np.random.Generator) -> Agent:
    """Somebody new: a mix of the plain and the trained bot, with habits of their own."""
    style = rng.uniform(0, 1) * np.array(TRAINED) + rng.normal(0, 0.7, len(TRAINED))
    return Agent("styled", style=np.clip(style, -LIMIT, LIMIT).tolist())
