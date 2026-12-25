import json
import struct
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import shengji_bot
from shengji_bot import evaluate
from shengji_bot.engine.agent import Agent
from shengji_bot.export import export
from shengji_bot.model import BUNDLED, Model, available, load_model
from shengji_bot.train.population import Genes, select

torch = pytest.importorskip("torch")

from shengji_bot.train.learner import PopulationNet  # noqa: E402
from shengji_bot.train.trainer import (  # noqa: E402
    CheckpointError,
    Config,
    Spec,
    Stop,
    Trainer,
    train,
)
from train_levels import LEVELS  # noqa: E402

TINY = Spec("tiny", 4, (16, 16), (8,), worlds=3)


def tiny_config(**kw):
    small = dict(population=3, rounds=600, batch=64, chunk=50, pulse=300, eval_rounds=20)
    return Config(**(small | dict(snapshots=1, device="cpu") | kw))


def test_level_ladder_is_what_we_promise():
    assert [n for n, level in LEVELS.items() if level.spec.tier == 4] == [4, 5]
    assert [n for n, level in LEVELS.items() if level.spec.worlds] == [5]
    effort = {}
    for n, level in LEVELS.items():
        effort[n] = level.generations * level.rounds + effort.get(level.parent, 0)
        if level.parent:
            parent = LEVELS[level.parent].spec
            assert (level.spec.hidden, level.spec.setup_hidden) == (
                parent.hidden,
                parent.setup_hidden,
            )
        bundled = load_model(level.spec.name)
        assert (bundled.name, bundled.tier) == (level.spec.name, level.spec.tier)
        assert bundled.worlds == level.spec.worlds
    assert list(effort.values()) == sorted(effort.values())


def test_models_load_by_name_or_path():
    assert BUNDLED == Path(shengji_bot.__file__).parent / "models"
    assert {level.spec.name for level in LEVELS.values()} <= set(available())
    assert load_model(BUNDLED / "level1.npz").name == "level1"
    with pytest.raises(FileNotFoundError, match="level1"):
        load_model("level99")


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
    want = net.forward(x.float() / 100)
    from shengji_bot.engine.net import Net

    for m, layers in enumerate(net.export(averaged=False)):
        got = Net(layers)(x[m].numpy())
        np.testing.assert_allclose(got, want[m].detach().numpy(), atol=2e-4)


def test_exported_weights_do_not_follow_training():
    net = PopulationNet(1, 12, (8,), torch.device("cpu"))
    kept = net.export(averaged=True)[0]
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


def test_learning_from_search(tmp_path):
    config = tiny_config(search_share=0.1, search_worlds=4, search_width=3, share_data=True)
    spec = replace(TINY, tier=5, worlds=8, depth=1)
    trainer = Trainer(spec, config, Stop(1), tmp_path)
    seen, learn = [], trainer.learn

    def spy(net, parts, decay, labels=()):
        seen.append(sum(len(rows[0]) for rows in labels))
        return learn(net, parts, decay, labels)

    trainer.learn = spy
    model = trainer.run()
    assert max(seen) > 100 and (model.tier, model.worlds, model.depth) == (5, 8, 1)


def test_weighted_step_matches_plain_step():
    x = torch.randint(0, 200, (1, 8, 12), dtype=torch.uint8)
    y, lr, nets = torch.rand(1, 8, 3), torch.tensor([0.01]), []
    for weight in (None, torch.full((1, 8), 1 / 8)):
        torch.manual_seed(3)
        nets.append(PopulationNet(1, 12, (6,), torch.device("cpu")))
        nets[-1].step(x, y, lr, weight)
    for a, b in zip(nets[0].params, nets[1].params, strict=True):
        assert torch.allclose(a, b, atol=1e-6)


def test_mutation_stays_in_range():
    rng = np.random.default_rng(0)
    genes = Genes.random(rng)
    for _ in range(200):
        genes = genes.mutate(rng)
        assert 5e-5 <= genes.lr <= 4e-3 and 0.003 <= genes.eps <= 0.15
        assert sum(genes.goal) == pytest.approx(1) and min(genes.goal) > 0


def test_train_save_load_and_resume(tmp_path):
    out = tmp_path / "tiny.npz"
    lines = []

    def go(generations, spec=TINY, **kw):
        stop = Stop(generations=generations)
        return train(spec, tiny_config(), stop, out, runs=tmp_path, log=lines.append, **kw)

    model = go(2)
    assert model.info["generations"] == 2 and model.info["rounds"] == 1200
    kept = load_model("tiny", tmp_path)
    assert (kept.tier, kept.worlds, kept.goal) == (4, 3, model.goal)
    history = tmp_path / "tiny/history.jsonl"
    assert [json.loads(h)["generation"] for h in history.read_text().splitlines()] == [1, 2]
    assert Model.load(tmp_path / "tiny/latest.npz").info["generations"] == 2

    # The same limit trains no further; a higher one continues.
    assert go(2).info["generations"] == 2 and "already" in " ".join(lines)
    assert go(3, league=[model]).info["generations"] == 3
    assert len(history.read_text().splitlines()) == 3
    # Starting over replaces the history instead of adding to it.
    assert go(1, fresh=True).info["generations"] == 1
    assert len(history.read_text().splitlines()) == 1

    parent = Trainer(TINY, tiny_config(), Stop(1), tmp_path / "tiny")
    child = Trainer(TINY, tiny_config(seed=5), Stop(1), tmp_path / "child")
    parent.resume()
    child.inherit(tmp_path / "tiny")
    assert child.generation == 0 and child.genes == parent.genes
    with pytest.raises(CheckpointError, match="no run"):
        go(1, replace(TINY, name="other"), start_from="missing")
    with pytest.raises(CheckpointError, match="hidden"):
        go(1, replace(TINY, name="other", hidden=(8,)), start_from="tiny")


def test_training_stops_at_the_nearest_limit(tmp_path):
    with pytest.raises(ValueError, match="stop"):
        Stop()
    stop = Stop(generations=10, seconds=100, rounds=1000)
    assert stop.progress(1, 50, 200) == 0.5 and stop.progress(1, 0, 1000) == 1

    # Rounds and time can end a generation early, after the pulse in progress.
    def run(name, stop):
        return train(
            replace(TINY, name=name), tiny_config(rounds=100_000), stop, tmp_path / "m.npz",
            runs=tmp_path, log=lambda _: None,
        ).info  # fmt: skip

    assert run("rounds", Stop(rounds=900))["rounds"] == 900
    timed = run("time", Stop(seconds=1.5, generations=50))
    assert timed["generations"] == 1 and timed["rounds"] < 100_000


@pytest.mark.parametrize("kind", ["npz", "safetensors", "pt"])
def test_exported_weights_give_the_same_values(kind, tmp_path):
    model, path = load_model("level2"), tmp_path / f"m.{kind}"
    export(model, path)
    if kind == "npz":
        assert Model.load(path).goal == model.goal
        return
    if kind == "pt":
        state = torch.load(path, weights_only=True)["play"]
    else:
        raw = path.read_bytes()
        (size,) = struct.unpack("<Q", raw[:8])
        header, state = json.loads(raw[8 : 8 + size]), {}
        assert json.loads(header.pop("__metadata__")["name"]) == "level2"
        for key, info in header.items():
            a, b = info["data_offsets"]
            data = np.frombuffer(raw[8 + size + a : 8 + size + b], "<f4").reshape(info["shape"])
            if key.startswith("play."):
                state[key.removeprefix("play.")] = torch.from_numpy(data.copy())
    layers = []
    for i in range(0, len(state), 2):
        outputs, inputs = state[f"{i}.weight"].shape
        layers += [torch.nn.Linear(inputs, outputs), torch.nn.ReLU()]
    net = torch.nn.Sequential(*layers[:-1])
    net.load_state_dict(state)
    x = np.random.default_rng(0).integers(0, 200, (6, inputs_of(model)), np.uint8)
    from shengji_bot.engine.net import Net

    got = net(torch.from_numpy(x).float() / 100).detach().numpy()
    np.testing.assert_allclose(got, Net(model.play)(x), rtol=0, atol=0.01 * np.abs(got).max())


def inputs_of(model):
    return model.play[0][0].shape[0]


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
    Trainer(TINY, tiny_config(), Stop(1), tmp_path).save()
    with pytest.raises(CheckpointError, match="--population"):
        Trainer(TINY, tiny_config(population=4), Stop(1), tmp_path).resume()
