import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import shengji_bot
from shengji_bot import evaluate
from shengji_bot.engine.agent import Agent
from shengji_bot.levels import LEVELS, Model, load_level, model_path
from shengji_bot.train.population import Genes, select

torch = pytest.importorskip("torch")

from shengji_bot.train.learner import PopulationNet  # noqa: E402
from shengji_bot.train.trainer import CheckpointError, Config, Trainer, train_level  # noqa: E402

TINY = replace(LEVELS[4], hidden=(16, 16), setup_hidden=(8,), generations=2, rounds=600)


def tiny_config(**kw):
    return Config(
        population=3, batch=64, chunk=50, pulse=300, eval_rounds=20, snapshots=1, device="cpu", **kw
    )


def test_level_ladder_is_what_we_promise():
    assert [n for n, level in LEVELS.items() if level.counts_cards] == [4, 5]
    assert [n for n, level in LEVELS.items() if level.worlds] == [5]
    effort = {}
    for n, level in LEVELS.items():
        effort[n] = level.generations * level.rounds + effort.get(level.parent, 0)
        if level.parent:
            parent = LEVELS[level.parent]
            assert (level.hidden, level.setup_hidden) == (parent.hidden, parent.setup_hidden)
    assert list(effort.values()) == sorted(effort.values())


def test_bundled_models_live_in_the_package():
    assert model_path(1) == Path(shengji_bot.__file__).parent / "models/level1.npz"


def test_members_learn_independently():
    torch.manual_seed(0)
    net = PopulationNet(2, 12, (16,), torch.device("cpu"))
    before = [p.clone() for p in net.params]
    x = torch.randint(0, 2, (2, 256, 12), dtype=torch.uint8) * 100
    y = x[..., :3].float() / 100 - 0.5
    lr = torch.tensor([0.01, 0.0])
    first = net.step(x, y, lr)
    for _ in range(300):
        last = net.step(x, y, lr)
    assert last[0] < first[0] / 20
    assert all((p[1] == b[1]).all() for p, b in zip(net.params, before, strict=True))


def test_export_matches_training_network():
    torch.manual_seed(1)
    net = PopulationNet(2, 40, (16, 8), torch.device("cpu"))
    x = torch.randint(0, 250, (2, 5, 40), dtype=torch.uint8)
    goals = [(0.2, 0.3, 0.5), (1.0, 0.0, 0.0)]
    want = (net.forward(x.float() / 100) * torch.tensor(goals)[:, None]).sum(-1)
    from shengji_bot.engine.net import Net

    for m, layers in enumerate(net.export(goals, averaged=False)):
        got = Net(layers)(x[m].numpy())
        np.testing.assert_allclose(got, want[m].detach().numpy(), atol=1e-5)


def test_exported_weights_do_not_follow_training():
    net = PopulationNet(1, 12, (8,), torch.device("cpu"))
    kept = net.export([(1, 0, 0)], averaged=True)[0]
    before = [w.copy() for w, _ in kept]
    for _ in range(5):
        net.step(torch.full((1, 4, 12), 100, dtype=torch.uint8), torch.ones(1, 4, 3), torch.ones(1))
    assert all((w == b).all() for (w, _), b in zip(kept, before, strict=True))


def test_selection_replaces_the_weakest():
    rng = np.random.default_rng(0)
    fitness = [0.5, -0.4, 0.1, 0.4, -0.5, 0.0]
    pairs = select(fitness, 0.01, rng)
    assert {loser for loser, _ in pairs} == {1, 4}
    assert {parent for _, parent in pairs} <= {0, 3}
    assert select(fitness, 1.0, rng) == []  # differences within the noise
    assert select([0.3], 0.01, rng) == []


def test_mutation_stays_in_range():
    rng = np.random.default_rng(0)
    genes = Genes.random(rng)
    for _ in range(200):
        genes = genes.mutate(rng)
        assert 5e-5 <= genes.lr <= 4e-3 and 0.003 <= genes.eps <= 0.15
        assert sum(genes.goal) == pytest.approx(1) and min(genes.goal) > 0


def test_train_save_load_and_resume(tmp_path):
    runs, models = tmp_path / "runs", tmp_path / "models"
    path = train_level(TINY, tiny_config(), runs, models)
    model = load_level(4, models)
    assert model.tier == 4 and model.info["generations"] == 2 and path.exists()
    history = runs / "level4/history.jsonl"
    generations = [json.loads(h)["generation"] for h in history.read_text().splitlines()]
    assert generations == [1, 2]
    again = Trainer(TINY, tiny_config(), runs / "level4")
    assert again.resume() and again.generation == 2 and again.rounds == 1200
    # Starting over replaces the history instead of adding to it.
    train_level(TINY, tiny_config(), runs, models, resume=False)
    assert len(history.read_text().splitlines()) == 2
    child = Trainer(replace(TINY, number=5), tiny_config(), runs / "level5")
    assert not child.inherit(runs / "level1") and child.inherit(runs / "level4")
    assert child.generation == 0 and child.genes[0].lr == again.genes[0].lr
    model.save(tmp_path / "copy.npz")
    assert Model.load(tmp_path / "copy.npz").goal == model.goal


def test_compare_is_fair_and_detects_strength():
    rules, chance = Agent("rules"), Agent("random")
    even = evaluate.compare(rules, rules, 400)
    assert even.win_rate == 0.5 and even.levels == 0
    assert evaluate.compare(rules, chance, 400).win_rate > 0.8
    assert evaluate.compare(rules, chance, 400, formats={(5, 2, 1): 1}).levels > 0.3


def test_elo_orders_players():
    ratings = evaluate.elo(np.array([[0.5, 0.7, 0.9], [0.3, 0.5, 0.7], [0.1, 0.3, 0.5]]))
    assert ratings[0] > ratings[1] > ratings[2] and abs(ratings.sum()) < 1e-6


def test_checkpoints_need_the_same_population(tmp_path):
    Trainer(TINY, tiny_config(), tmp_path).save()
    other = tiny_config()
    other.population = 4
    with pytest.raises(CheckpointError, match="--population"):
        Trainer(TINY, other, tmp_path).resume()
