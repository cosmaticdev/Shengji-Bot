import json
import struct
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import shengji_bot
from shengji_bot import evaluate
from shengji_bot.engine.agent import Agent
from shengji_bot.engine.basics import RULES
from shengji_bot.engine.features import DIMS, OLD_DIMS
from shengji_bot.engine.net import Net
from shengji_bot.export import export
from shengji_bot.model import BUNDLED, Model, add_inputs, added_inputs, available, load_model
from shengji_bot.train.population import Genes, select

torch = pytest.importorskip("torch")

import train_levels  # noqa: E402
from shengji_bot.train import learner  # noqa: E402
from shengji_bot.train.learner import PopulationNet, pick_device  # noqa: E402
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
    assert [n for n, level in LEVELS.items() if level.spec.tier >= 4] == [4, 5, 6]
    assert [n for n, level in LEVELS.items() if level.spec.worlds] == [5, 6]
    for level in LEVELS.values():
        Config(**level.config)
        if level.spec.name in available():  # level 6 takes hours to train
            bundled = load_model(level.spec.name)
            assert bundled.name.startswith(f"Level {level.spec.name[-1]} ")
            for key in ("tier", "worlds", "width", "depth"):
                assert getattr(bundled, key) == getattr(level.spec, key)


def test_levels_can_go_on_from_the_bundled_ones(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(train_levels, "train", lambda *a, **kw: calls.append((a, kw)))
    where = ["--plain", "--runs", str(tmp_path), "--models", str(BUNDLED)]
    train_levels.main(["5", *where])
    train_levels.main(["5", "--refine", "0.3", *where])
    (usual, usual_kw), (short, short_kw) = calls
    assert usual_kw["start_from"] == "level4" and usual[2] == LEVELS[5].stop
    assert short_kw["start_from"] == str(BUNDLED / "level5.npz")
    assert short[2].generations == round(0.3 * LEVELS[5].stop.generations)
    with pytest.raises(SystemExit):
        train_levels.main(["5", "--refine", "0", *where])


def test_models_load_by_name_or_path():
    assert BUNDLED == Path(shengji_bot.__file__).parent / "models"
    assert {f"level{n}" for n in range(1, 6)} <= set(available())
    assert load_model(BUNDLED / "level1.npz").name == load_model("level1").name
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


def test_belief_network_learns_who_holds_what(tmp_path):
    spec = replace(TINY, name="belief", tier=5, worlds=4, depth=1, belief_hidden=(32,))
    config = tiny_config(share_data=True, rounds=6000, belief_lr=0.01, batch=256)
    config.formats = {(4, 2, 0): 1.0}
    model = train(spec, config, Stop(2), tmp_path / "b.npz", runs=tmp_path, log=lambda _: None)
    history = [json.loads(h) for h in (tmp_path / "belief/history.jsonl").read_text().splitlines()]
    assert history[-1]["belief"] < 1.25  # chance is about 1.26 nats per card
    kept = Model.load(tmp_path / "b.npz")
    assert len(kept.belief) == 2 and kept.agent().belief_net is not None
    assert model.agent(search=False).belief_net is None
    export(kept, tmp_path / "b.pt")
    shapes = {k: v.shape for k, v in torch.load(tmp_path / "b.pt")["belief"].items()}
    assert shapes["0.weight"] == (32, DIMS["play_state"]) and shapes["2.weight"] == (348, 32)
    # It continues from a checkpoint and passes to a wider child.
    child = replace(spec, name="child", hidden=(24, 16), belief_hidden=(48,))
    train(child, config, Stop(1), tmp_path / "c.npz", runs=tmp_path, start_from="belief")


def test_wider_networks_start_out_equal():
    small = PopulationNet(3, 12, (6, 4), torch.device("cpu"))
    x = torch.randint(0, 100, (3, 9, 12), dtype=torch.uint8)
    small.step(x, torch.rand(3, 9, 3), torch.full((3,), 0.01))
    big = PopulationNet(5, 12, (10, 7), torch.device("cpu"))
    big.load(small.state(), grow=True)
    members = [0, 1, 2, 0, 1]
    want, got = small.forward(x.float()), big.forward(x[members].float())
    assert torch.allclose(want[members], got, rtol=1e-4)
    big.step(x[members], torch.rand(5, 9, 3), torch.full((5,), 0.01))  # and can go on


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
    with pytest.raises(CheckpointError, match="larger"):
        go(1, replace(TINY, name="other", hidden=(8, 8)), start_from="tiny")
    with pytest.raises(CheckpointError, match="another name"):
        go(1, replace(TINY, hidden=(8, 8)))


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
        assert json.loads(header.pop("__metadata__")["name"]) == model.name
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
    got = net(torch.from_numpy(x).float() / 100).detach().numpy()
    np.testing.assert_allclose(
        got, Net(model.networks()["play"])(x), rtol=0, atol=0.01 * np.abs(got).max()
    )


def test_older_weights_keep_their_predictions():
    """Format 3 had fewer inputs; features they did not know make no difference."""
    rng = np.random.default_rng(3)
    state, action, setup = (DIMS[k] for k in ("play_state", "play_action", "setup"))
    old_state, old_action, old_setup = (
        OLD_DIMS[3][k] for k in ("play_state", "play_action", "setup")
    )
    known = {
        "play": [*range(old_state), *range(state, state + old_action)],
        "setup": [*range(old_setup)],
        "belief": [*range(old_state)],
    }
    for net, total in (("play", state + action), ("setup", setup), ("belief", state)):
        x = rng.random((5, total), np.float32)
        old = rng.random((len(known[net]), 7), np.float32)
        for weights in (old, torch.from_numpy(old)[None]):
            new = np.asarray(add_inputs(net, weights)).reshape(total, 7)
            np.testing.assert_array_equal(new[known[net]], old)
            np.testing.assert_allclose(x @ new, x[:, known[net]] @ old, rtol=1e-5)
        assert add_inputs(net, new) is new

    # The same for a population that is still training.
    grown = PopulationNet(2, setup, (16,), torch.device("cpu"), kind="setup")
    saved = grown.state()
    for key in ("params", "moment1", "moment2", "average"):
        saved[key] = [saved[key][0][:, :old_setup], *saved[key][1:]]
    grown.load(saved)
    assert not grown.params[0][:, old_setup:].any()
    assert (grown.params[0][:, :old_setup] == saved["params"][0]).all()


def test_model_files_say_what_they_are(tmp_path):
    """The online game reads the name, the format and the number of weights from the file."""
    model, path = load_model("level2"), tmp_path / "my-bot.npz"
    model.name = "  My Bot "
    # As if it had never seen the rules that came with format 5.
    for net in ("play", "setup"):
        getattr(model, net)[0][0][added_inputs(net)] = 0
    model.save(path)
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        weights = {k: z[k] for k in z.files if k != "meta"}
    assert meta["name"] == "My Bot" and all(w.dtype == np.float16 for w in weights.values())
    assert meta["params"] == sum(w.size for w in weights.values()) == model.params
    # The new inputs say nothing, so they are left out and older programs can still read it.
    assert meta["format"] == 4 and meta["dims"] == OLD_DIMS[4] | {"one": DIMS["one"]}
    assert len(weights["play_w0"]) == OLD_DIMS[4]["play_state"] + OLD_DIMS[4]["play_action"]
    size = f"{path.stat().st_size:,} bytes"
    assert all(text in model.summary(path) for text in ("'My Bot'", size, f"{model.params:,}"))
    same = Model.load(path)
    assert all((a == b).all() for a, b in zip(same.play[0], model.play[0], strict=True))

    # Once it has learned about them, the file needs the new format.
    model.play[0][0][added_inputs("play")] = 0.5
    model.name = ""
    model.save(path)
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        assert len(z["play_w0"]) == DIMS["play_state"] + DIMS["play_action"]
    assert (meta["name"], meta["format"], meta["dims"]) == ("Untitled", 5, DIMS)
    assert Model.load(path).params == meta["params"] == model.params


def inputs_of(model):
    """In its file, which may be of the previous format."""
    return model.networks()["play"][0][0].shape[0]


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


def test_the_gpu_trains_like_the_cpu():
    gpu = torch.accelerator.current_accelerator() if torch.accelerator.is_available() else None
    if gpu is None:
        pytest.skip("no GPU")
    assert pick_device() == gpu
    assert learner.trains_correctly(gpu, half=False) and learner.half_works(gpu)
    assert "half precision" in learner.describe(gpu)
    if gpu.type in ("mps", "cuda"):
        assert learner.fused_works(gpu)


@pytest.mark.parametrize("fault", ["wrong", "crash"])
def test_a_faulty_gpu_is_not_used(monkeypatch, fault):
    class Broken(PopulationNet):
        def step(self, x, y, lr):
            loss = super().step(x, y, lr)
            if self.device.type != "cpu":
                if fault == "crash":
                    raise RuntimeError("no kernel image\nfor this card")
                self.moment1[0].fill_(float("nan"))
            return loss

    # A stand-in for a card, really computed on the CPU.
    fake = type("Fake", (), {"type": "cuda"})()
    real = learner.PopulationNet.__init__

    def init(self, members, inputs, hidden, device, *args, **kw):
        real(self, members, inputs, hidden, torch.device("cpu"), *args, **kw)
        self.device = device

    monkeypatch.setattr(Broken, "__init__", init)
    monkeypatch.setattr(learner, "PopulationNet", Broken)
    monkeypatch.setattr(
        torch.Tensor, "to", lambda t, d, to=torch.Tensor.to, **k: t if d is fake else to(t, d, **k)
    )
    monkeypatch.setattr(torch.accelerator, "is_available", lambda: True)
    monkeypatch.setattr(torch.accelerator, "current_accelerator", lambda: fake)
    with pytest.warns(
        UserWarning, match="wrong results" if fault == "wrong" else "no kernel image$"
    ):
        assert pick_device() == torch.device("cpu")
    learner.half_works.cache_clear()
    assert not learner.half_works(fake)
    learner.half_works.cache_clear()


def test_no_gpu_means_the_cpu(monkeypatch):
    monkeypatch.setattr(torch.accelerator, "is_available", lambda: False)
    assert pick_device() == torch.device("cpu") == pick_device("cpu")
    assert learner.describe(pick_device()) == "cpu, full precision"


def test_partners_from_outside_the_population():
    class Fake:
        cfg, rng = Config(population=3), np.random.default_rng(0)

    seats = Trainer.lineups(Fake, 8000, np.full(7, 1 / 7))[:, :4]
    learner = seats < 3
    assert learner.any(1).all() and seats.max() == 9
    strangers = (learner[:, 0] != learner[:, 2]) | (learner[:, 1] != learner[:, 3])
    assert 0.08 < strangers.mean() < 0.15  # some mixed rounds look like ordinary ones
    assert 0.38 < (~learner).any(1).mean() < 0.46


def test_the_league_has_new_faces_in_every_generation(tmp_path):
    trainer = Trainer(TINY, tiny_config(styles=3), Stop(1), tmp_path)
    assert len(trainer.league()) == 2 + 3
    trainer.run()
    entry = json.loads((tmp_path / "history.jsonl").read_text())
    assert {"levels", "win_rate"} == set(entry["vs_doubleup"])
    assert set(entry["basics"]) <= set(RULES) and len(entry["basics"]) > 4


def test_harder_opponents_come_up_more_often(tmp_path):
    trainer = Trainer(TINY, tiny_config(styles=2), Stop(1), tmp_path)
    assert np.allclose(trainer.odds(), 1 / 4)
    trainer.hard = np.array([0.2, 0.4, 0.3, 0.5])  # rules, doubleup and two styles
    trainer.snapshots = [None]  # joined just now, so not measured
    odds = trainer.odds()
    assert np.allclose(odds / odds[0], [1, 4, 4, 4, 0.5**2 / 0.2**2])
    faces = trainer.lineups(20_000, odds)[:, :4]
    met = np.bincount(faces.ravel(), minlength=8)[3:]
    assert np.allclose(met / met.sum(), odds, atol=0.01)


def test_the_tournament_says_who_is_hard(tmp_path):
    trainer = Trainer(TINY, tiny_config(eval_rounds=800), Stop(1), tmp_path)
    agents = [m.agent(search=False) for m in trainer.models(False)]
    _, _, hard = trainer.tournament([*agents, Agent("random"), Agent("rules")], None)
    assert len(hard) == 2 and hard[1] > 0.7 and hard[1] > hard[0] + 0.1


def test_a_refined_bot_meets_its_old_self(tmp_path, monkeypatch):
    seen = []
    run = Trainer.run
    monkeypatch.setattr(Trainer, "run", lambda self: seen.append(len(self.fixed)) or run(self))
    args = dict(runs=tmp_path, log=lambda _: None)
    train(replace(TINY, name="a"), tiny_config(), Stop(1), tmp_path / "a.npz", **args)
    start = str(tmp_path / "a.npz")
    train(
        replace(TINY, name="b"),
        tiny_config(),
        Stop(1),
        tmp_path / "b.npz",
        start_from=start,
        **args,
    )
    assert seen == [2, 3]


def test_the_single_pass_optimizer_is_right(monkeypatch):
    """On the CPU too, where it is not used because it gains nothing."""
    x = torch.randint(0, 2, (3, 64, 20), dtype=torch.uint8) * 100
    y, lr = x[..., :3].float() / 50 - 0.5, torch.tensor([1e-2, 1e-3, 0.0])
    nets = [
        PopulationNet(3, 20, (8,), torch.device("cpu"), torch.Generator().manual_seed(1), fused=f)
        for f in (False, True)
    ]
    for net in nets:
        for _ in range(120):
            net.step(x, y, lr)
    for group in ("params", "average", "moment1", "moment2"):
        for a, b in zip(*(getattr(n, group) for n in nets), strict=True):
            assert torch.allclose(a, b, atol=1e-4)
    # An overflow in one member leaves it as it was, and the others learn on.
    net, before = nets[1], [p.detach().clone() for p in nets[1].params]
    y[1] = float("inf")
    net.step(x, y, lr)
    assert all((p[1] == b[1]).all() for p, b in zip(net.params, before, strict=True))
    assert (net.params[0][0] != before[0][0]).any()
    assert all(p.isfinite().all() for p in [*net.params, *net.average])


def test_a_run_keeps_its_charge(tmp_path):
    said, spec = [], replace(TINY, name="run")
    args = dict(runs=tmp_path, log=said.append)
    first = train(spec, tiny_config(basics=0), Stop(1), tmp_path / "a.npz", **args)
    again = train(spec, tiny_config(basics=0.3), Stop(1), tmp_path / "a.npz", **args)
    assert first.basics == again.basics == load_model(tmp_path / "a.npz").basics == 0
    assert any("goes on charging 0 " in line for line in said)
    # Copies of this project from before there were charges can still read the file.
    assert "basics" not in again.meta() and again.meta()["info"]["basics"] == 0


def test_starting_from_a_finished_model(tmp_path):
    parent = load_model("level1")
    spec = Spec("child", 3, (40,), (32,))
    trainer = Trainer(spec, tiny_config(basics=0.2), Stop(1), tmp_path)
    trainer.adopt(parent)
    first = trainer.models(True)[0]
    assert first.goal == pytest.approx(parent.goal) and first.basics == 0.2
    # The first member plays just like it, though its network is wider; the others differ.
    x = np.random.default_rng(0).integers(0, 100, (20, 2000), dtype=np.uint8)
    old, *new = (Net(m.play)(x) for m in (parent, *trainer.models(True)))
    np.testing.assert_allclose(old, new[0], atol=2e-3)
    assert np.abs(old - new[1]).max() > 0.01
    model = train(
        spec, tiny_config(), Stop(1), tmp_path / "c.npz", runs=tmp_path,
        start_from=str(BUNDLED / "level1.npz"), log=lambda _: None,
    )  # fmt: skip
    assert model.basics == Config().basics == load_model(tmp_path / "c.npz").basics
    with pytest.raises(CheckpointError, match="larger"):
        Trainer(replace(spec, hidden=(16,)), tiny_config(), Stop(1), tmp_path).adopt(parent)
