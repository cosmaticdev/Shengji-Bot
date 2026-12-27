"""The training loop.

Each generation:
  1. self-play: members play each other, themselves and a league of outsiders, who are now
     and then their partners as well;
  2. learning: every member regresses the outcome of its own decisions (deep Monte
     Carlo control: act greedily on the value estimate, explore a little, repeat);
  3. a tournament on duplicate deals measures fitness in levels per round;
  4. evolution: the weakest members are replaced by mutated copies of the strongest.
"""

import json
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np
import torch

from shengji_bot import evaluate, styles
from shengji_bot.engine.agent import SEATS, Agent, run_rounds
from shengji_bot.engine.features import DIMS
from shengji_bot.house import HouseRules
from shengji_bot.model import UNTITLED, Model, load_model
from shengji_bot.train.learner import BeliefNet, PopulationNet, describe, pick_device
from shengji_bot.train.population import Genes, select
from shengji_bot.train.view import PlainView, Run

PLAY_DIM = DIMS["play_state"] + DIMS["play_action"]


@dataclass(frozen=True)
class Spec:
    """The bot to train: what it may know, the size of its networks, and its search.

    `tier`, `worlds`, `width` and `depth` are explained in shengji_bot/model.py.
    """

    name: str
    tier: int = 4
    hidden: tuple[int, ...] = (256, 256, 128)
    setup_hidden: tuple[int, ...] = (128, 64)
    worlds: int = 0
    width: int = 5
    depth: int = 0
    belief_hidden: tuple[int, ...] = ()  # a network that guesses hidden cards for search
    title: str = UNTITLED  # shown to people; `name` is for files


@dataclass(frozen=True)
class Stop:
    """When training is done: at whichever limit comes first.

    Limits cover the whole run, including earlier sittings, so raising one continues it.
    """

    generations: int | None = None
    seconds: float | None = None
    rounds: int | None = None  # self-play rounds over the whole population

    def __post_init__(self):
        if not any((self.generations, self.seconds, self.rounds)):
            raise ValueError("give a number of generations, seconds or rounds to stop at")

    def progress(self, generations: int, seconds: float, rounds: int) -> float:
        """Share of the way to the nearest limit; 1 or more means stop."""
        done = (generations, seconds, rounds)
        limits = (self.generations, self.seconds, self.rounds)
        return max(d / limit for d, limit in zip(done, limits, strict=True) if limit)


@dataclass
class Config:
    population: int = 6
    rounds: int = 150_000  # self-play rounds per generation, over the whole population
    batch: int = 1024  # decisions per member and step
    reuse: float = 2.0  # times each recorded decision is learnt from, on average
    chunk: int = 100  # self-play rounds per task
    pulse: int = 4_000  # rounds between weight updates sent to self-play
    league_share: float = 0.3  # rounds against the league
    mirror_share: float = 0.3  # rounds of a member against itself
    mixed_share: float = 0.15  # rounds among the league, with partners from it as well
    styles: int = 4  # league players with a random way of playing, new in every generation
    snapshots: int = 4  # own past champions kept in the league
    eval_rounds: int = 1_500  # tournament rounds per member and generation
    share_data: bool = False  # members also learn from each other's decisions
    basics: float = 0.15  # charge for straying from the rules of engine/basics.pyx
    belief_lr: float = 1e-3
    noise: float = 0.02  # weight mutation, relative to each layer's spread
    formats: dict = field(default_factory=lambda: dict(evaluate.MIXED))
    house: HouseRules | str = "mixed"  # see evaluate.sample_games
    device: str = "auto"
    seed: int = 0
    threads: int = 0  # 0: one per CPU core


class CheckpointError(ValueError):
    """A saved run does not fit the requested settings."""


class Trainer:
    def __init__(self, spec: Spec, config: Config, stop: Stop, run_dir: Path, league=(), view=None):
        self.spec, self.cfg, self.stop = spec, config, stop
        self.view = view or PlainView()
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.device = pick_device(config.device)
        about = describe(self.device)
        self.view.say(f"{spec.name}: learning on {about}")
        self.shown = Run(spec.name, "" if spec.title == UNTITLED else spec.title, about)
        self.rng = np.random.default_rng(config.seed)
        torch.manual_seed(config.seed)
        members = config.population
        self.play_net = PopulationNet(members, PLAY_DIM, spec.hidden, self.device)
        self.setup_net = PopulationNet(
            members, DIMS["setup"], spec.setup_hidden, self.device, kind="setup"
        )
        self.belief = None
        if spec.belief_hidden:
            self.belief = BeliefNet(
                1, DIMS["play_state"], spec.belief_hidden, self.device, kind="belief"
            )
        self.genes = [Genes.random(self.rng) for _ in range(members)]
        self.basics = config.basics
        # Opponents that never change. The first two did not learn from self-play.
        self.fixed = [Agent("rules"), styles.trained(), *league]
        self.snapshots: list[Model] = []
        self.hard = np.zeros(0)  # rounds that each of the league won lately, see odds()
        self.generation = 0
        self.rounds = 0
        self.seconds = 0.0  # spent in finished generations
        self.fitness = np.zeros(members)

    # -- agents --

    def models(self, averaged: bool) -> list[Model]:
        nets = zip(self.play_net.export(averaged), self.setup_net.export(averaged), strict=True)
        s = self.spec
        belief = self.belief.export(averaged)[0] if self.belief and averaged else []
        return [
            Model(
                s.title,
                s.tier,
                play,
                setup,
                genes.goal,
                s.worlds,
                s.width,
                s.depth,
                belief=belief,
                info={"basics": self.basics},
            )
            for (play, setup), genes in zip(nets, self.genes, strict=True)
        ]

    def league(self) -> list[Agent]:
        """Everybody outside the population that members play with."""
        return [
            *self.fixed,
            *(styles.random_style(self.rng) for _ in range(self.cfg.styles)),
            *(m.agent(search=False) for m in self.snapshots),
        ]

    def odds(self) -> np.ndarray:
        """How often to play with each of league(): the more, the better they do.

        Someone who wins 40% of rounds comes up four times as often as someone who wins 20%.
        """
        kinds = [len(self.fixed), self.cfg.styles, len(self.snapshots)]
        hard = np.full(sum(kinds), 0.4)
        if len(self.hard):
            fixed, styles_, own = np.split(self.hard, np.cumsum(kinds[:2]))
            # Styles are new every time and snapshots move up, so these count as groups.
            styles_, own = (g.mean() if len(g) else 0.5 for g in (styles_, own))
            hard = np.repeat([*fixed, styles_, own], [1] * len(fixed) + kinds[1:])
        odds = np.clip(hard, 0.05, 1) ** 2
        return odds / odds.sum()

    # -- self-play --

    def lineups(self, n: int, odds: np.ndarray) -> np.ndarray:
        """Agents 0..population-1 are learners; the league follows, who come up by `odds`."""
        size, opponents = self.cfg.population, len(odds)
        me = (np.arange(n) + self.rng.integers(size)) % size
        roll, cfg = self.rng.random(n), self.cfg
        them = self.rng.integers(0, size, n)
        them = np.where(roll < cfg.mirror_share, me, them)
        outside = roll > 1 - cfg.league_share
        them = np.where(outside, size + self.rng.choice(opponents, n, p=odds), them)
        swap = self.rng.random(n) < 0.5
        odd = np.arange(SEATS) % 2 == 1
        seats = np.where(odd ^ swap[:, None], them[:, None], me[:, None])
        # Habits that only work with a copy of oneself lose with these partners.
        mixed = (roll >= cfg.mirror_share) & (roll < cfg.mirror_share + cfg.mixed_share)
        anyone = size + self.rng.choice(opponents, seats.shape, p=odds)
        anyone = np.where(self.rng.random(seats.shape) < 0.5, me[:, None], anyone)
        anyone[np.arange(n), self.rng.integers(0, 4, n)] = me  # at least one learner
        return np.where(mixed[:, None], anyone, seats).astype(np.int32)

    def self_play(self, rounds: int, agents: list[Agent], pool) -> list:
        games = evaluate.sample_games(self.rng, rounds, self.cfg.formats, self.cfg.house)
        seats = self.lineups(rounds, self.odds())
        seed = int(self.rng.integers(2**62))
        step = self.cfg.chunk
        deals = 8 * step if self.belief else 0
        return [
            pool.submit(
                run_rounds, agents, games[i : i + step], seats[i : i + step], seed + i,
                step * 240, step * 60, deals,  # enough for the longest rounds
            )
            for i in range(0, rounds, step)
        ]  # fmt: skip

    # -- learning --

    def learn(self, net: PopulationNet, parts, decay: float) -> float:
        """Regress outcomes on a balanced sample of every member's own decisions."""
        x, y, slot = (np.concatenate(p) for p in zip(*parts, strict=True))
        size, batch = self.cfg.population, self.cfg.batch
        if self.cfg.share_data:
            own = [np.arange(len(slot))] * size
        else:
            own = [np.flatnonzero(slot == m) for m in range(size)]
        fewest = min(map(len, own))
        if fewest == 0:
            return float("nan")
        x = torch.from_numpy(x).to(self.device)
        y = torch.from_numpy(y).to(self.device)
        lr = torch.tensor([float(g.lr * decay) for g in self.genes], dtype=torch.float32)
        steps = max(1, round(sum(map(len, own)) / size * self.cfg.reuse / batch))
        need = steps * batch
        picks = []
        for index in own:
            laps = -(-need // len(index))
            picks.append(np.concatenate([self.rng.permutation(index) for _ in range(laps)])[:need])
        picks = torch.from_numpy(np.stack(picks)).to(self.device)
        total = torch.zeros(size, device=self.device)
        for i in range(0, need, batch):
            at = picks[:, i : i + batch]
            # Much faster than x[at] on some GPUs.
            rows, answers = (t.index_select(0, at.flatten()).unflatten(0, at.shape) for t in (x, y))
            total += net.step(rows, answers, lr)
        return float(total.mean() / steps)

    def learn_belief(self, deals: list[np.ndarray], decay: float) -> float:
        """Show the belief network where the unseen cards really were."""
        rows = torch.from_numpy(np.concatenate(deals)).to(self.device)
        order = torch.randperm(len(rows), device=self.device)
        batches = rows.index_select(0, order).split(self.cfg.batch)
        lr = torch.tensor([self.cfg.belief_lr * decay], dtype=torch.float32)
        x, y = DIMS["play_state"], slice(DIMS["play_state"], None)
        losses = [self.belief.step(b[None, :, :x], b[None, :, y], lr) for b in batches]
        return float(torch.stack(losses).mean())

    # -- evolution --

    def tournament(self, agents: list[Agent], pool):
        """Mean levels per round of each member against everyone else, how sure that is, and
        the share of rounds that each of the league won."""
        size = self.cfg.population
        pairs = self.cfg.eval_rounds * size // 2
        games = evaluate.sample_games(self.rng, pairs, self.cfg.formats, self.cfg.house)
        a = np.arange(pairs) % size
        # Meet every other agent equally often.
        b = (a + 1 + (np.arange(pairs) // size) % (len(agents) - 1)) % len(agents)
        games = np.repeat(games, 2, axis=0)
        first = np.zeros((2 * pairs, SEATS), bool)
        first[0::2, 0::2] = first[1::2, 1::2] = True
        seats = np.where(first, np.repeat(a, 2)[:, None], np.repeat(b, 2)[:, None])
        out, _ = evaluate.play(agents, games, seats, int(self.rng.integers(2**62)), pool)
        u, w = (x.reshape(-1, 2).mean(1) for x in evaluate.side_scores(out, games, first))
        scores = [np.concatenate([u[a == m], -u[b == m]]) for m in range(size)]
        fitness = np.array([s.mean() for s in scores])
        error = float(np.mean([s.std() / np.sqrt(len(s)) for s in scores]))
        hard = [0.5 - w[b == m].mean() / 2 if (b == m).any() else 0.4
                for m in range(size, len(agents))]  # fmt: skip
        return fitness, error, np.array(hard)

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
        path = self.run_dir / "history.jsonl"
        if self.generation == 0:
            path.unlink(missing_ok=True)
        if path.exists():
            saved = map(json.loads, path.read_text().splitlines())
            self.shown.history = [h for h in saved if h["generation"] <= self.generation]
        self.show("starting")
        self.view.start(self.shown)
        with ThreadPoolExecutor(workers) as pool:
            while self.progress() < 1:
                self.one_generation(pool)
                self.save()
            self.show("choosing the best", 0.99)
            return self.champion(pool)

    def show(self, phase: str, step: float = 0, rounds: int = 0, seconds: float = 0) -> None:
        """Update what the view shows, `rounds` and `seconds` into a generation."""
        shown = self.shown
        shown.phase, shown.step = phase, step
        shown.progress, shown.seconds = self.progress(rounds, seconds), self.seconds + seconds
        if self.stop.generations and shown.progress < 1:
            within = (self.generation + step) / self.stop.generations
            shown.progress = max(shown.progress, min(within, 0.999))
        if rounds:
            shown.speed = rounds / max(seconds, 1e-3)

    def progress(self, rounds: int = 0, seconds: float = 0) -> float:
        """How far training is, counting work done since the last generation ended."""
        return self.stop.progress(self.generation, self.seconds + seconds, self.rounds + rounds)

    def one_generation(self, pool) -> None:
        start, before = time.monotonic(), self.progress()
        league = self.league()
        pulses = max(1, round(self.cfg.rounds / self.cfg.pulse))
        losses, guesses, waiting, played = [], [], None, 0
        while True:
            # Play the next pulse with current weights while learning from the last one.
            now = self.progress(played * self.cfg.pulse, time.monotonic() - start)
            more = played < pulses and (now < 1 or not played)
            if more:
                learners = [
                    m.agent(eps=g.eps, slot=i, search=False)
                    for i, (m, g) in enumerate(zip(self.models(False), self.genes, strict=True))
                ]
                upcoming = self.self_play(self.cfg.pulse, learners + league, pool)
            if waiting:
                results = [f.result() for f in waiting]
                if self.stop.generations:
                    now = max(now, (self.generation + played / pulses) / self.stop.generations)
                decay = 0.1 + 0.45 * (1 + np.cos(np.pi * min(1, now)))
                losses.append(self.learn(self.play_net, [r[2] for r in results], decay))
                self.learn(self.setup_net, [r[3] for r in results], decay)
                if self.belief:
                    guesses.append(self.learn_belief([r[4] for r in results], decay))
            if not more:
                break
            waiting = upcoming
            played += 1
            spent = time.monotonic() - start
            self.show(
                "playing and learning", 0.95 * played / pulses, played * self.cfg.pulse, spent
            )
        self.rounds += played * self.cfg.pulse

        models = self.models(True)
        self.shown.phase, self.shown.step = "ranking the population", 0.97
        self.fitness, error, self.hard = self.tournament(
            [m.agent(search=False) for m in models] + league, pool
        )
        best = int(np.argmax(self.fitness))
        habits = evaluate.habits(models[best].agent(search=False, slot=0), rounds=2_000, pool=pool)
        rules, outsider = (
            evaluate.compare(models[best].agent(search=False), them, 2_000, seed=1, pool=pool)
            for them in self.fixed[:2]
        )
        genes = [g.dump() for g in self.genes]
        self.generation += 1
        seconds = time.monotonic() - start
        self.seconds += seconds
        models[best].info = self.info(best)
        models[best].save(self.run_dir / "latest.npz")
        after = self.progress()
        # Past champions join the league at evenly spaced points of the run.
        slots = 2 * self.cfg.snapshots
        if int(after * slots) > int(before * slots):
            self.snapshots = [*self.snapshots, models[best]][-self.cfg.snapshots :]
        replaced = self.evolve(error) if after < 1 else []
        entry = {
            "generation": self.generation,
            "rounds": self.rounds,
            "loss": round(losses[-1], 4),
            "belief": round(guesses[-1], 4) if guesses else None,  # nats per unseen card
            "fitness": [round(float(f), 3) for f in self.fitness],
            "error": round(error, 3),
            "best": best,
            "genes": genes[best],
            "members": genes,
            "replaced": replaced,
            "vs_rules": {"levels": round(float(rules.levels), 3),
                         "win_rate": round(float(rules.win_rate), 3)},
            "vs_doubleup": {"levels": round(float(outsider.levels), 3),
                            "win_rate": round(float(outsider.win_rate), 3)},
            "basics": {rule: round(kept, 3) for rule, (n, kept) in habits.items() if n},
            "seconds": round(seconds, 1),
            "progress": round(after, 4),
            "title": self.shown.title,
        }  # fmt: skip
        with (self.run_dir / "history.jsonl").open("a") as f:
            f.write(json.dumps(entry) + "\n")
        self.shown.history.append(entry)
        self.show("saving")
        self.view.generation(self.shown)

    def champion(self, pool) -> Model:
        """The best member after a longer final tournament."""
        models = self.models(True)
        league = self.league()
        rounds, self.cfg.eval_rounds = self.cfg.eval_rounds, 3 * self.cfg.eval_rounds
        self.fitness, *_ = self.tournament([m.agent(search=False) for m in models] + league, pool)
        self.cfg.eval_rounds = rounds
        best = int(np.argmax(self.fitness))
        model = models[best]
        model.info = self.info(best)
        return model

    def info(self, member: int) -> dict:
        return {
            "generations": self.generation,
            "rounds": self.rounds,
            "seconds": round(self.seconds),
            "population": self.cfg.population,
            "genes": self.genes[member].dump(),
            "basics": self.basics,
            "seed": self.cfg.seed,
        }

    # -- checkpoints --

    def save(self) -> None:
        """Everything needed to resume, written atomically after each generation."""
        state = {
            "spec": asdict(self.spec),
            "generation": self.generation,
            "rounds": self.rounds,
            "seconds": self.seconds,
            "play": self.play_net.state(),
            "setup": self.setup_net.state(),
            "belief": self.belief.state() if self.belief else None,
            "genes": [g.dump() for g in self.genes],
            "basics": self.basics,
            "rng": self.rng.bit_generator.state,
            "snapshots": len(self.snapshots),
        }
        for i, m in enumerate(self.snapshots):
            m.save(self.run_dir / f"snapshot{i}.npz")
        part = self.run_dir / "state.pt.part"
        torch.save(state, part)
        part.replace(self.run_dir / "state.pt")

    def _load_population(self, path: Path, grow: bool = False) -> dict:
        state = torch.load(path, map_location="cpu", weights_only=True)
        size, saved = self.cfg.population, state["spec"]
        if len(state["genes"]) != size and not grow:
            raise CheckpointError(
                f"{path} holds a population of {len(state['genes'])}, not {size}:"
                " pass a matching --population, or start over with --fresh"
            )
        fits = self.spec.tier >= saved["tier"] if grow else self.spec.tier == saved["tier"]
        for key in ("hidden", "setup_hidden", "belief_hidden"):
            mine, old = getattr(self.spec, key), saved[key]
            if grow and key == "belief_hidden" and not old:
                continue
            fits &= (
                len(mine) == len(old) and all(m >= o for m, o in zip(mine, old, strict=True))
                if grow
                else tuple(mine) == tuple(old)
            )
        if not fits:
            shape = f"tier {saved['tier']}, layers {saved['hidden']}, {saved['setup_hidden']}"
            advice = "a new run may only be larger" if grow else "use another name, or --fresh"
            raise CheckpointError(f"{path} has {shape}; {advice}")
        self.play_net.load(state["play"], grow)
        self.setup_net.load(state["setup"], grow)
        if self.belief and state.get("belief"):
            self.belief.load(state["belief"], grow)
        genes = [Genes(g["lr"], g["eps"], tuple(g["goal"])) for g in state["genes"]]
        self.genes = [replace(genes[i % len(genes)]) for i in range(size)]
        return state

    def inherit(self, parent_dir: Path) -> None:
        """Start from another run's final population, whose networks may be narrower."""
        path = Path(parent_dir) / "state.pt"
        if not path.exists():
            raise CheckpointError(f"no run to start from at {path}")
        self._load_population(path, grow=True)

    def adopt(self, model: Model) -> None:
        """Start from a finished model, whose networks may be narrower: one member is a copy of
        it and the others are mutated ones."""
        spec, mine = self.spec, self.cfg.population
        nets = [(self.play_net, model.play, spec.hidden, mine)]
        nets += [(self.setup_net, model.setup, spec.setup_hidden, mine)]
        if self.belief and model.belief:
            nets += [(self.belief, model.belief, spec.belief_hidden, 1)]
        fits = spec.tier >= model.tier
        for _, layers, hidden, _ in nets:
            old = [w.shape[1] for w, _ in layers[:-1]]
            fits &= len(old) == len(hidden) and all(
                m >= o for m, o in zip(hidden, old, strict=True)
            )
        if not fits:
            raise CheckpointError(f"{model.name} does not fit: a new run may only be larger")
        for net, layers, _, members in nets:
            weights = [torch.from_numpy(x) for w, b in layers for x in (w[None], b[None, None])]
            zeros = [torch.zeros_like(w) for w in weights]
            state = dict(params=weights, moment1=zeros, moment2=zeros, average=weights, steps=0)
            net.load(state, grow=True)
            for m in range(1, members):
                net.copy_member(0, m, self.cfg.noise)
        first = replace(Genes.random(self.rng), goal=model.goal)
        if genes := (model.info or {}).get("genes"):
            # Its learning rate suited the end of a run, and this is the start of one.
            first = replace(first, lr=max(3e-4, genes["lr"]), eps=genes["eps"])
        self.genes = [first, *(first.mutate(self.rng) for _ in range(mine - 1))]

    def resume(self) -> bool:
        path = self.run_dir / "state.pt"
        if not path.exists():
            return False
        state = self._load_population(path)
        self.rng.bit_generator.state = state["rng"]
        self.generation, self.rounds = state["generation"], state["rounds"]
        self.seconds = state["seconds"]
        # What the networks have learnt so far. Older runs had no such charge.
        self.basics = state.get("basics", 0.0)
        if self.basics != self.cfg.basics:
            self.view.say(
                f"{self.spec.name}: this run goes on charging {self.basics:g} for straying from"
                f" the basics, not {self.cfg.basics:g}; to change that, start a new run from its"
                " .npz file"
            )
        self.snapshots = [
            Model.load(self.run_dir / f"snapshot{i}.npz") for i in range(state["snapshots"])
        ]
        return True


def train(
    spec: Spec,
    config: Config,
    stop: Stop,
    out: Path,
    *,
    runs: Path = Path("runs"),
    league: Sequence[Model] = (),
    start_from: str | None = None,
    fresh: bool = False,
    log=None,
    view: PlainView | None = None,
) -> Model:
    """Train until `stop`, keep the champion in `out`, and return it.

    A run lives in runs/<name> and continues where it left off unless `fresh`. A new run
    can start from the final population of another one with networks no wider, or from a
    finished model (an .npz file). `view` shows the progress; by default that is a line per
    generation, printed or passed to `log`.
    """
    refined = str(start_from or "").endswith(".npz")
    if refined and Path(start_from).exists():
        league = [*league, load_model(start_from)]  # as good as the bot itself, and different
    opponents = [m.agent(search=False) for m in league]
    view = view or PlainView(log)
    trainer = Trainer(spec, config, stop, Path(runs) / spec.name, opponents, view)
    if not fresh and trainer.resume():
        view.say(f"{spec.name}: continuing after generation {trainer.generation}")
        if trainer.progress() >= 1:
            view.say(f"{spec.name}: already trained this far; raise the limit to train further")
    elif refined:
        model = load_model(start_from)
        trainer.adopt(model)
        view.say(f"{spec.name}: starting from {model.name}, {start_from}")
    elif start_from:
        trainer.inherit(Path(runs) / start_from)
        view.say(f"{spec.name}: starting from the population of {start_from}")
    with view:
        model = trainer.run()
    model.save(out)
    view.say(model.summary(out))
    return model
