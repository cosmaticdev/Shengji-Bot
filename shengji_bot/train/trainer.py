"""The training loop for one level.

Each generation:
  1. self-play: members play each other, themselves and a league of fixed opponents;
  2. learning: every member regresses the outcome of its own decisions (deep Monte
     Carlo control: act greedily on the value estimate, explore a little, repeat);
  3. a tournament on duplicate deals measures fitness in levels per round;
  4. evolution: the weakest members are replaced by mutated copies of the strongest.
"""

import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

import numpy as np
import torch

from shengji_bot import evaluate
from shengji_bot.engine.agent import Agent, run_rounds
from shengji_bot.engine.features import DIMS
from shengji_bot.levels import Level, Model, model_path
from shengji_bot.train.learner import PopulationNet, pick_device
from shengji_bot.train.population import Genes, select

PLAY_DIM = DIMS["play_state"] + DIMS["play_action"]


@dataclass
class Config:
    population: int = 6
    batch: int = 1024  # decisions per member and step
    reuse: float = 2.0  # times each recorded decision is learnt from, on average
    chunk: int = 100  # self-play rounds per task
    pulse: int = 4_000  # rounds between weight updates sent to self-play
    league_share: float = 0.2  # rounds against fixed opponents
    mirror_share: float = 0.4  # rounds of a member against itself
    snapshots: int = 4  # own past champions kept in the league
    eval_rounds: int = 1_500  # tournament rounds per member and generation
    noise: float = 0.02  # weight mutation, relative to each layer's spread
    formats: dict = field(default_factory=lambda: dict(evaluate.MIXED))
    device: str = "auto"
    seed: int = 0
    threads: int = 0  # 0: one per CPU core


say = partial(print, flush=True)


class CheckpointError(ValueError):
    """A saved run does not fit the requested settings."""


class Trainer:
    def __init__(self, level: Level, config: Config, run_dir: Path, league=(), log=say):
        self.level, self.cfg, self.log = level, config, log
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.device = pick_device(config.device)
        self.rng = np.random.default_rng(config.seed)
        torch.manual_seed(config.seed)
        members = config.population
        self.play_net = PopulationNet(members, PLAY_DIM, level.hidden, self.device)
        self.setup_net = PopulationNet(members, DIMS["setup"], level.setup_hidden, self.device)
        self.genes = [Genes.random(self.rng) for _ in range(members)]
        self.fixed = [Agent("rules"), *league]  # opponents that never change
        self.snapshots: list[Model] = []
        self.generation = 0
        self.rounds = 0
        self.fitness = np.zeros(members)

    # -- agents --

    def models(self, averaged: bool) -> list[Model]:
        goals = [g.goal for g in self.genes]
        nets = zip(
            self.play_net.export(goals, averaged),
            self.setup_net.export(goals, averaged),
            strict=True,
        )
        return [
            Model(self.level.number, self.level.tier, play, setup, goal)
            for (play, setup), goal in zip(nets, goals, strict=True)
        ]

    # -- self-play --

    def lineups(self, n: int, players: np.ndarray, opponents: int) -> np.ndarray:
        """Agents 0..population-1 are learners; the league follows."""
        size = self.cfg.population
        me = (np.arange(n) + self.rng.integers(size)) % size
        roll = self.rng.random(n)
        them = self.rng.integers(0, size, n)
        them = np.where(roll < self.cfg.mirror_share, me, them)
        outside = roll > 1 - self.cfg.league_share
        them = np.where(outside, size + self.rng.integers(0, opponents, n), them)
        swap = self.rng.random(n) < 0.5
        odd = np.arange(8) % 2 == 1
        return np.where(odd ^ swap[:, None], them[:, None], me[:, None]).astype(np.int32)

    def self_play(self, rounds: int, agents: list[Agent], pool) -> list:
        games = evaluate.sample_games(self.rng, rounds, self.cfg.formats)
        seats = self.lineups(rounds, games[:, 0], len(agents) - self.cfg.population)
        seed = int(self.rng.integers(2**62))
        step = self.cfg.chunk
        return [
            pool.submit(
                run_rounds, agents, games[i : i + step], seats[i : i + step], seed + i,
                step * 130, step * 40,
            )
            for i in range(0, rounds, step)
        ]  # fmt: skip

    # -- learning --

    def learn(self, net: PopulationNet, parts, decay: float) -> float:
        """Regress outcomes on a balanced sample of every member's own decisions."""
        x, y, slot = (np.concatenate(p) for p in zip(*parts, strict=True))
        size, batch = self.cfg.population, self.cfg.batch
        own = [np.flatnonzero(slot == m) for m in range(size)]
        fewest = min(map(len, own))
        if fewest == 0:
            return float("nan")
        x = torch.from_numpy(x).to(self.device)
        y = torch.from_numpy(y).to(self.device)
        lr = torch.tensor([float(g.lr * decay) for g in self.genes], dtype=torch.float32)
        lr = lr.to(self.device)
        steps = max(1, round(len(slot) / size * self.cfg.reuse / batch))
        need = steps * batch
        picks = []
        for index in own:
            laps = -(-need // len(index))
            picks.append(np.concatenate([self.rng.permutation(index) for _ in range(laps)])[:need])
        picks = torch.from_numpy(np.stack(picks)).to(self.device)
        total = torch.zeros(size, device=self.device)
        for i in range(0, need, batch):
            at = picks[:, i : i + batch]
            total += net.step(x[at], y[at], lr)
        return float(total.mean() / steps)

    # -- evolution --

    def tournament(self, agents: list[Agent], pool):
        """Mean levels per round of each member against everyone else."""
        size = self.cfg.population
        pairs = self.cfg.eval_rounds * size // 2
        games = evaluate.sample_games(self.rng, pairs, self.cfg.formats)
        a = np.arange(pairs) % size
        # Meet every other agent equally often.
        b = (a + 1 + (np.arange(pairs) // size) % (len(agents) - 1)) % len(agents)
        games = np.repeat(games, 2, axis=0)
        first = np.zeros((2 * pairs, 8), bool)
        first[0::2, 0::2] = first[1::2, 1::2] = True
        seats = np.where(first, np.repeat(a, 2)[:, None], np.repeat(b, 2)[:, None])
        out, _ = evaluate.play(agents, games, seats, int(self.rng.integers(2**62)), pool)
        u, _ = evaluate.side_scores(out, games, first)
        u = u.reshape(-1, 2).mean(1)
        scores = [np.concatenate([u[a == m], -u[b == m]]) for m in range(size)]
        fitness = np.array([s.mean() for s in scores])
        error = float(np.mean([s.std() / np.sqrt(len(s)) for s in scores]))
        return fitness, error

    def evolve(self, error: float) -> list[tuple[int, int]]:
        pairs = select(self.fitness, error, self.rng)
        for loser, parent in pairs:
            for net in (self.play_net, self.setup_net):
                net.copy_member(parent, loser, self.cfg.noise)
            self.genes[loser] = self.genes[parent].mutate(self.rng)
        return pairs

    # -- main loop --

    def run(self) -> Model:
        workers = self.cfg.threads or evaluate.threads()
        if self.generation == 0:
            (self.run_dir / "history.jsonl").unlink(missing_ok=True)
        with ThreadPoolExecutor(workers) as pool:
            while self.generation < self.level.generations:
                self.one_generation(pool)
                self.save()
            return self.champion(pool)

    def one_generation(self, pool) -> None:
        start, size = time.time(), self.cfg.population
        league = [*self.fixed, *(m.agent() for m in self.snapshots)]
        pulses = max(1, round(self.level.rounds / self.cfg.pulse))
        losses, waiting = [], None
        for pulse in range(pulses + 1):
            # Play the next pulse with current weights while learning from the last one.
            if pulse < pulses:
                learners = [
                    m.agent(eps=g.eps, slot=i)
                    for i, (m, g) in enumerate(zip(self.models(False), self.genes, strict=True))
                ]
                upcoming = self.self_play(self.cfg.pulse, learners + league, pool)
            if waiting:
                results = [f.result() for f in waiting]
                done = self.generation + (pulse - 1) / pulses
                decay = 0.1 + 0.45 * (1 + np.cos(np.pi * done / self.level.generations))
                losses.append(self.learn(self.play_net, [r[2] for r in results], decay))
                self.learn(self.setup_net, [r[3] for r in results], decay)
            waiting = upcoming
        self.rounds += pulses * self.cfg.pulse

        models = self.models(True)
        self.fitness, error = self.tournament([m.agent() for m in models] + league, pool)
        best = int(np.argmax(self.fitness))
        rules = evaluate.compare(models[best].agent(), self.fixed[0], 2_000, seed=1, pool=pool)
        every = max(1, self.level.generations // (2 * self.cfg.snapshots))
        if (self.generation + 1) % every == 0:
            self.snapshots = [*self.snapshots, models[best]][-self.cfg.snapshots :]
        champion_genes = self.genes[best].dump()
        final = self.generation + 1 == self.level.generations
        replaced = [] if final else self.evolve(error)
        self.generation += 1
        entry = {
            "generation": self.generation,
            "rounds": self.rounds,
            "loss": round(losses[-1], 4),
            "fitness": [round(float(f), 3) for f in self.fitness],
            "error": round(error, 3),
            "best": best,
            "genes": champion_genes,
            "replaced": replaced,
            "vs_rules": {"levels": round(float(rules.levels), 3),
                         "win_rate": round(float(rules.win_rate), 3)},
            "seconds": round(time.time() - start, 1),
        }  # fmt: skip
        with (self.run_dir / "history.jsonl").open("a") as f:
            f.write(json.dumps(entry) + "\n")
        self.log(
            f"level {self.level.number} gen {self.generation:3d}/{self.level.generations}"
            f"  loss {entry['loss']:.3f}"
            f"  fitness {self.fitness.min():+.2f}..{self.fitness.max():+.2f}"
            f"  vs rules {rules.levels:+.2f} ({rules.win_rate:.0%})"
            f"  replaced {len(replaced)}/{size}  {entry['seconds']:.0f}s"
        )

    def champion(self, pool) -> Model:
        """The best member after a longer final tournament."""
        models = self.models(True)
        league = [*self.fixed, *(m.agent() for m in self.snapshots)]
        rounds, self.cfg.eval_rounds = self.cfg.eval_rounds, 3 * self.cfg.eval_rounds
        self.fitness, _ = self.tournament([m.agent() for m in models] + league, pool)
        self.cfg.eval_rounds = rounds
        best = int(np.argmax(self.fitness))
        model = models[best]
        model.worlds, model.width = self.level.worlds, self.level.width
        model.info = {
            "generations": self.generation,
            "rounds": self.rounds,
            "population": self.cfg.population,
            "genes": self.genes[best].dump(),
            "seed": self.cfg.seed,
        }
        return model

    # -- checkpoints --

    def save(self) -> None:
        """Everything needed to resume, written atomically after each generation."""
        state = {
            "level": self.level.number,
            "generation": self.generation,
            "rounds": self.rounds,
            "play": self.play_net.state(),
            "setup": self.setup_net.state(),
            "genes": [g.dump() for g in self.genes],
            "rng": self.rng.bit_generator.state,
            "snapshots": len(self.snapshots),
        }
        for i, m in enumerate(self.snapshots):
            m.save(self.run_dir / f"snapshot{i}.npz")
        part = self.run_dir / "state.pt.part"
        torch.save(state, part)
        part.replace(self.run_dir / "state.pt")

    def _load_population(self, path: Path) -> dict:
        state = torch.load(path, map_location="cpu", weights_only=True)
        if len(state["genes"]) != self.cfg.population:
            raise CheckpointError(
                f"{path} holds a population of {len(state['genes'])}, not {self.cfg.population}:"
                " pass a matching --population, or another --runs folder"
            )
        self.play_net.load(state["play"])
        self.setup_net.load(state["setup"])
        self.genes = [Genes(g["lr"], g["eps"], tuple(g["goal"])) for g in state["genes"]]
        return state

    def inherit(self, parent_dir: Path) -> bool:
        """Start from another level's final population."""
        path = Path(parent_dir) / "state.pt"
        if not path.exists():
            return False
        self._load_population(path)
        return True

    def resume(self) -> bool:
        path = self.run_dir / "state.pt"
        if not path.exists():
            return False
        state = self._load_population(path)
        if state["level"] != self.level.number:
            raise CheckpointError(f"{path} belongs to level {state['level']}")
        self.rng.bit_generator.state = state["rng"]
        self.generation, self.rounds = state["generation"], state["rounds"]
        self.snapshots = [
            Model.load(self.run_dir / f"snapshot{i}.npz") for i in range(state["snapshots"])
        ]
        return True


def train_level(
    level: Level, config: Config, runs: Path, models: Path | None = None, *, resume=True, log=say
) -> Path:
    """Train one level against the levels below it and save the champion."""
    league = []
    for lower in range(max(1, level.number - 2), level.number):
        path = model_path(lower, models)
        if path.exists():
            league.append(Model.load(path).agent(search=False))
        else:
            log(f"level {level.number}: training without level {lower}, as {path} does not exist")
    trainer = Trainer(level, config, Path(runs) / f"level{level.number}", league, log)
    if resume and trainer.resume():
        log(f"resuming level {level.number} after generation {trainer.generation}")
    elif level.parent:
        if trainer.inherit(Path(runs) / f"level{level.parent}"):
            log(f"level {level.number} starts from level {level.parent}'s population")
        else:
            log(f"level {level.number}: no level {level.parent} run to build on, starting afresh")
    path = model_path(level.number, models)
    trainer.run().save(path)
    log(f"saved {path}")
    return path
