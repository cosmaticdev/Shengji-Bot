import random

import numpy as np
import pytest

from shengji_bot.engine.agent import SEATS, Agent, Player, run_rounds
from shengji_bot.engine.features import BELIEF_DIMS, DIMS, play_features, state_features
from shengji_bot.engine.game import Table
from shengji_bot.engine.moves import candidates
from shengji_bot.engine.net import Net
from shengji_bot.model import load_model

PLAY_DIM = DIMS["play_state"] + DIMS["play_action"]


def random_net(inputs, hidden=(32, 16), seed=0, outputs=3):
    rng = np.random.default_rng(seed)
    sizes = [inputs, *hidden, outputs]
    return Net(
        [
            (rng.normal(0, 0.3, (a, b)).astype(np.float32), rng.normal(0, 0.1, b))
            for a, b in zip(sizes, sizes[1:], strict=False)
        ]
    )


def net_agent(**kw):
    return Agent("net", random_net(PLAY_DIM), random_net(DIMS["setup"], seed=1), **kw)


def games(n, players=4, decks=2, ff=0, landlord=0):
    rows = [(players, decks, ff, i % 13, landlord, i) for i in range(n)]
    return np.array(rows, np.int64)


def seats(n, a=0, b=1):
    return np.tile(np.array([a, b] * (SEATS // 2), np.int32), (n, 1))


def midgame(rng, seed, tricks=6, **kw):
    """A table some way into the play, with the seat to act free to choose."""
    table = Table(seed=seed, rank=rng.randrange(13), landlord=rng.randrange(4), **kw)
    player = Player(Agent("rules"), seed)
    while table.phase != "done" and (
        table.phase != "play"
        or len(table.history) < tricks * 4 + seed % 4
        or len(candidates(table)) == 1
    ):
        player.act(table)
    return table


def reshuffled(table, rng):
    """The same public position and own hand, with the hidden cards dealt differently.

    Only swaps that respect what players have shown are made, so an honest bot must
    not be able to tell the two apart.
    """
    me, landlord = table.turn, table.landlord
    hands = [table.hand(s) for s in range(4)]
    kitty = table.kitty()
    others = [s for s in range(4) if s != me]
    swaps = 0
    for _ in range(400):
        a, b = rng.sample(others, 2)
        i, j = rng.randrange(len(hands[a])), rng.randrange(len(hands[b]))
        x, y = hands[a][i], hands[b][j]
        if table.effective_suit(x) == table.effective_suit(y):
            hands[a][i], hands[b][j] = y, x
            swaps += x != y
    if me != landlord:  # the kitty is hidden from everyone else
        for _ in range(100):
            i, j = rng.randrange(len(kitty)), rng.randrange(len(hands[landlord]))
            x, y = kitty[i], hands[landlord][j]
            if table.effective_suit(x) == table.effective_suit(y):
                kitty[i], hands[landlord][j] = y, x
    return table.with_hidden(hands, kitty), swaps


# Wide layers go through the vector code, in tiles whose sizes depend on the CPU.
@pytest.mark.parametrize("hidden", [(20, 10), (256, 128), (1024, 512), (417, 97)])
def test_net_matches_numpy(hidden):
    rng = np.random.default_rng(3)
    sizes = [50, *hidden, 3]
    layers = [
        (rng.normal(size=(a, b)).astype(np.float32), rng.normal(size=b).astype(np.float32))
        for a, b in zip(sizes, sizes[1:], strict=False)
    ]
    x = (rng.random((40, 50)) < 0.3) * rng.integers(1, 250, (40, 50))
    want = x / DIMS["one"]
    for i, (w, b) in enumerate(layers):
        want = want @ w + b
        if i < 2:
            want = np.maximum(want, 0)
    got = Net(layers)(np.ascontiguousarray(x, np.uint8))
    # Half precision where the CPU has it, so allow for its rounding.
    np.testing.assert_allclose(got, want, rtol=0, atol=0.005 * np.abs(want).max())


@pytest.mark.parametrize("tier", [1, 2, 3, 4, 5])
def test_features_reveal_nothing_hidden(tier):
    rng = random.Random(tier)
    swapped = 0
    for seed in range(60):
        table = midgame(rng, seed, tricks=seed % 9)
        if table.phase != "play":
            continue
        other, swaps = reshuffled(table, rng)
        swapped += swaps
        me = table.turn
        assert other.hand(me) == table.hand(me)
        assert (state_features(table, me, tier) == state_features(other, me, tier)).all()
        options = candidates(table, tier)
        assert options == candidates(other, tier)
        for cards in options:
            a, b = (play_features(t, cards, tier) for t in (table, other))
            assert (a == b).all()
    assert swapped > 500


@pytest.mark.parametrize("depth", [0, 2])
def test_search_reads_nothing_hidden(depth):
    rng = random.Random(9)
    belief = belief_net(1) if depth else None
    agent = net_agent(worlds=4, width=6, depth=depth, tier=5, belief=belief)
    for seed in range(12):
        table = midgame(rng, seed, tricks=3 + seed % 6)
        if table.phase != "play":
            continue
        other, _ = reshuffled(table, rng)
        assert Player(agent, 1).rank_plays(table) == Player(agent, 1).rank_plays(other)


def test_sampled_deals_fit_what_is_known():
    rng = random.Random(6)
    true = guessed = 0
    for seed in range(80):
        table = midgame(rng, seed, tricks=seed % 12)
        if table.phase != "play":
            continue
        me, player = table.turn, Player(Agent("rules"), seed)
        for _ in range(5):
            hands, kitty = player.sample_deal(table)
            assert hands[me] == table.hand(me)
            table.with_hidden(hands, kitty)  # raises unless it is a real rearrangement
            if me != table.landlord:
                guessed += sum(table.effective_suit(c) == 4 for c in kitty) / 5
        if me != table.landlord:
            true += sum(table.effective_suit(c) == 4 for c in table.kitty())
    assert abs(guessed - true) < 40  # well under one buried trump per position


def test_only_counting_tiers_use_played_cards():
    """Below tier 4, a position must look the same whatever was played earlier."""
    rng = random.Random(2)
    differs = 0
    for seed in range(40):
        table = midgame(rng, seed, tricks=5)
        if table.phase != "play":
            continue
        me = table.turn
        forgot = table.with_history_erased()
        for tier in (1, 2, 3):
            assert (state_features(table, me, tier) == state_features(forgot, me, tier)).all()
            assert candidates(table, tier) == candidates(forgot, tier)
        differs += (state_features(table, me, 4) != state_features(forgot, me, 4)).any()
        # Tier 5 also knows who played what: erasing it changes the last block.
        new = slice(772, 1352)
        assert not state_features(table, me, 4)[new].any()
        assert (state_features(table, me, 5)[new] != state_features(forgot, me, 5)[new]).any()
    assert differs > 20


def test_tiers_only_add_information():
    rng = random.Random(4)
    for seed in range(20):
        table = midgame(rng, seed)
        if table.phase != "play":
            continue
        layers = [state_features(table, table.turn, t) for t in (1, 2, 3, 4, 5)]
        for low, high in zip(layers, layers[1:], strict=False):
            assert (high[low > 0] == low[low > 0]).all()


def test_run_rounds_is_reproducible_and_zero_sum():
    agents = [net_agent(eps=0.1), Agent("rules")]
    a = run_rounds(agents, games(50), seats(50), 5)
    b = run_rounds(agents, games(50), seats(50), 5)
    assert (a[0] == b[0]).all() and (a[1] == b[1]).all()
    # Partners share an outcome and opponents get its negative.
    np.testing.assert_allclose(a[0][:, 0], a[0][:, 2])
    np.testing.assert_allclose(a[0][:, 0], -a[0][:, 1])


def test_recorded_decisions():
    agents = [net_agent(slot=3), Agent("rules")]
    out, _, plays, setups, deals = run_rounds(agents, games(30), seats(30), 1, 20000, 20000)
    assert deals is None
    x, y, slot = plays
    assert x.shape[1] == PLAY_DIM and len(x) == len(y) == len(slot) > 300
    assert (slot == 3).all() and (np.abs(y) <= 1).all()
    assert {tuple(r) for r in y} <= {tuple(r) for r in out[:, 0]}
    assert len(setups[0]) > 30 * 8 / 2  # landlords bury eight cards
    # The buffer never overflows.
    assert len(run_rounds(agents, games(30), seats(30), 1, 100, 10)[2][0]) == 100


def belief_net(favourite=None):
    """A belief network that knows nothing, or is sure one holder has every other card."""
    slots, holders = BELIEF_DIMS
    bias = np.zeros((slots, holders), np.float32)
    if favourite is not None:
        bias[::2, favourite] = 6
    first = np.zeros((DIMS["play_state"], 4), np.float32), np.zeros(4, np.float32)
    return Net([first, (np.zeros((4, slots * holders), np.float32), bias.ravel())])


def test_recorded_deals_are_the_real_ones():
    agents = [net_agent(slot=0, tier=5), Agent("rules")]
    *_, deals = run_rounds(agents, games(60), seats(60), 1, 0, 0, 400)
    state, holders = np.split(deals, [DIMS["play_state"]], axis=1)
    assert 50 < len(deals) < 400
    # At most the 8 kitty cards, and nobody in the two seats that do not exist.
    holders = holders.reshape(-1, *BELIEF_DIMS).sum(1)
    assert set(holders[:, -1]) <= {0, 8} and (holders[:, 3:5] == 0).all()
    assert (holders[:, :3].sum(1) > 0).all() and holders[:, :3].max() <= 25
    # Nobody holds more copies than exist, even after a landlord buried a card shown in a bid.
    agents = [load_model("level4").agent(eps=0.3, slot=0)] * 2
    *_, deals = run_rounds(agents, games(1500), seats(1500), 1, 0, 0, 20_000)
    assert deals[:, DIMS["play_state"] :].max() == 2


def test_beliefs_steer_the_sampled_deals():
    rng, moved = random.Random(3), 0
    for seed in range(30):
        table = midgame(rng, seed, tricks=4)
        if table.phase != "play" or table.turn == table.landlord:
            continue
        kitty_points = []
        for favourite in (None, 5):  # the last holder is the kitty
            player = Player(net_agent(tier=5, belief=belief_net(favourite)), 1)
            hands, kitty = player.sample_deal(table)
            table.with_hidden(hands, kitty)  # still a real rearrangement
            assert hands[table.turn] == table.hand(table.turn)
            kitty_points.append(kitty)
        moved += kitty_points[0] != kitty_points[1]
    assert moved > 5


@pytest.mark.parametrize(
    "config", [(4, 1, 0), (5, 2, 1), (6, 3, 0), (7, 3, 1), (8, 4, 1), (13, 6, 1), (16, 16, 1)]
)
def test_agents_play_every_format(config):
    agents = [net_agent(), Agent("rules"), Agent("random")]
    mixed = np.tile(np.arange(SEATS, dtype=np.int32) % 3, (20, 1))
    out, points, *_ = run_rounds(agents, games(20, *config, landlord=-1), mixed, 1)
    assert (np.abs(out) <= 1).all() and (points >= 0).all()


def test_player_drives_a_table():
    player = Player(net_agent(worlds=2, width=2), 3)
    for ff, players in ((False, 4), (True, 5)):
        table = Table(players, finding_friends=ff, seed=11)
        while table.phase != "done":
            player.act(table)
        assert table.result


def test_bad_agents_are_rejected():
    with pytest.raises(ValueError):
        net_agent(tier=3, worlds=8)
    with pytest.raises(ValueError):
        Agent("net")
    with pytest.raises(ValueError, match="belief"):
        net_agent(belief=random_net(10))
    with pytest.raises(ValueError, match="outputs"):
        Agent("net", random_net(PLAY_DIM, (4,), outputs=2), random_net(DIMS["setup"]))
    with pytest.raises(ValueError):
        Agent("rules", goal=(1.0,))
    with pytest.raises(ValueError):
        run_rounds([Agent("rules")], games(1), seats(1), 0)
