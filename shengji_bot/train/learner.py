"""A whole population of value networks trained in one batched pass.

Every weight has a leading population axis, so one matrix multiplication steps all
members at once while each keeps its own learning rate. The network predicts the three
parts of a round's outcome (win, levels, points). BeliefNet guesses the hidden cards.
"""

import warnings
from functools import lru_cache

import torch

from shengji_bot.engine.features import BELIEF_DIMS, DIMS
from shengji_bot.model import add_inputs, added_inputs

HEADS = 3
SCALE = 1024.0  # keeps half-precision gradients clear of underflow


def pick_device(name: str = "auto") -> torch.device:
    """The named device, or whatever GPU PyTorch was built for if it really works.

    That covers NVIDIA and AMD (both called cuda), Intel (xpu) and Apple (mps).
    """
    if name != "auto":
        return torch.device(name)
    if not torch.accelerator.is_available():
        return torch.device("cpu")
    gpu = torch.accelerator.current_accelerator()
    try:
        if trains_correctly(gpu, half=False):
            return gpu
        problem = "it computes wrong results"
    except (RuntimeError, NotImplementedError) as error:  # too old or new for this PyTorch
        problem = str(error).strip().split("\n")[0]
    warnings.warn(f"not using the GPU ({gpu.type}): {problem}", stacklevel=2)
    return torch.device("cpu")


@lru_cache
def half_works(device: torch.device) -> bool:
    """Half precision is over twice as fast on a GPU, but some cards get it wrong."""
    if device.type == "cpu":
        return False
    try:
        return trains_correctly(device, half=True)
    except (RuntimeError, NotImplementedError):
        return False


def trains_correctly(device: torch.device, half: bool) -> bool:
    """Take the same few small training steps there and on the CPU, and compare."""
    rng = torch.Generator().manual_seed(0)
    x = (torch.rand(2, 512, 300, generator=rng) < 0.1).to(torch.uint8) * 100
    y, lr = torch.rand(2, 512, 3, generator=rng) - 0.5, torch.full((2,), 1e-3)
    results = []
    for where, precision in ((torch.device("cpu"), False), (device, half)):
        rng.manual_seed(1)
        net = PopulationNet(2, 300, (256, 128), where, rng, half=precision)
        for _ in range(3):
            loss = net.step(x.to(where), y.to(where), lr.to(where))
        results.append([loss.cpu(), *(m.cpu().flatten() for m in net.moment1)])
    # A NaN fails every comparison.
    return all(torch.cosine_similarity(a, b, dim=0) > 0.999 for a, b in zip(*results, strict=True))


def describe(device: torch.device) -> str:
    """For the log, such as 'cuda (NVIDIA GeForce RTX 4070), half precision'."""
    backend = getattr(torch, device.type, None)
    name = backend.get_device_name(device) if hasattr(backend, "get_device_name") else ""
    precision = "half" if half_works(device) else "full"
    return f"{device}{f' ({name})' if name else ''}, {precision} precision"


class PopulationNet:
    outputs = HEADS

    def __init__(self, members, inputs, hidden, device, generator=None, half=None, kind="play"):
        sizes = [inputs, *hidden, self.outputs]
        self.device = device
        self.kind = kind  # play, setup or belief
        self.half = half_works(device) if half is None else half
        self.params = []
        for i, (a, b) in enumerate(zip(sizes, sizes[1:], strict=False)):
            # Inputs are sparse, so the first layer can start larger; start the output near 0.
            scale = 0.1 if i == 0 else (2 / a) ** 0.5 if i < len(sizes) - 2 else 0.01
            w = torch.randn(members, a, b, generator=generator) * scale
            if i == 0 and a == added_inputs(kind).size:
                # They stay zero unless rules that need them come up, see Model.save.
                w[:, torch.from_numpy(added_inputs(kind))] = 0
            self.params += [w.to(device), torch.zeros(members, 1, b, device=device)]
        self.moment1 = [torch.zeros_like(p) for p in self.params]
        self.moment2 = [torch.zeros_like(p) for p in self.params]
        self.average = [p.clone() for p in self.params]
        self.steps = 0
        for p in self.params:
            p.requires_grad_()

    def forward(self, x):
        """(members, batch, inputs) -> (members, batch, outputs)."""
        params, last = self.params, len(self.params) - 2
        if self.half:
            params, x = [p.half() for p in params], x.half()
        for i in range(0, len(params), 2):
            x = torch.baddbmm(params[i + 1], x, params[i])
            if i < last:
                x = torch.relu(x)
        return x.float()

    def row_loss(self, out, y):
        return (out - y).square().mean(dim=2)

    def step(self, x, y, lr):
        """One Adam step on raw byte features. `lr` has one entry per member."""
        x = (x.half() if self.half else x.float()) / DIMS["one"]
        loss = self.row_loss(self.forward(x), y).mean(dim=1)
        grads = torch.autograd.grad(loss.sum() * SCALE, self.params)
        self.steps += 1
        t = self.steps
        b1, b2, keep = 0.9, 0.999, min(0.999, t / (t + 10))
        with torch.no_grad():
            # On a GPU this costs as much as the backward pass, so passes over memory count.
            for g in grads:
                torch.nan_to_num_(g, 0.0, 0.0, 0.0)
            norm = torch.stack([torch.linalg.vector_norm(g, dim=(1, 2)) for g in grads])
            norm = torch.linalg.vector_norm(norm, dim=0) / SCALE
            clip = (1.0 / (norm + 1e-6)).clamp(max=1.0).view(-1, 1, 1) / SCALE
            fix = (1 - b2**t) ** 0.5
            rate = lr.view(-1, 1, 1) * fix / (1 - b1**t)
            for p, g, m, v, a in zip(
                self.params, grads, self.moment1, self.moment2, self.average, strict=True
            ):
                g.mul_(clip)
                m.lerp_(g, 1 - b1)
                v.mul_(b2).addcmul_(g, g, value=1 - b2)
                p.sub_(torch.div(m, v.sqrt().add_(1e-8 * fix)).mul_(rate))
                a.lerp_(p, 1 - keep)
        return loss.detach()

    def copy_member(self, source: int, target: int, noise: float, generator=None):
        """Overwrite one member with a slightly mutated copy of another."""
        with torch.no_grad():
            for group in (self.params, self.moment1, self.moment2, self.average):
                for t in group:
                    t[target] = t[source]
            if noise:
                for p, a in zip(self.params, self.average, strict=True):
                    shape = p.shape[1:]
                    jitter = torch.randn(shape, generator=generator).to(self.device)
                    # Not where no weight has been learnt yet.
                    jitter *= noise * p[source].std(correction=0) * (p[source] != 0)
                    p[target] += jitter
                    a[target] += jitter

    def export(self, averaged: bool):
        """Per member, [(weights, biases)]."""
        weights = self.average if averaged else self.params
        # Copied, because on the CPU numpy() would share memory with the live weights.
        source = [t.detach().cpu().numpy().copy() for t in weights]
        return [
            [(source[i][m], source[i + 1][m, 0]) for i in range(0, len(source), 2)]
            for m in range(len(source[0]))
        ]

    def state(self):
        groups = ("params", "moment1", "moment2", "average")
        return {"steps": self.steps} | {
            k: [t.detach().cpu() for t in getattr(self, k)] for k in groups
        }

    def load(self, state, grow: bool = False):
        """Restore a saved state. With `grow` it may come from another population.

        Members are then copied in turn, and layers may have become wider: new units start
        random but disconnected from the units after them, so predictions stay the same.
        """
        self.steps = state["steps"]
        groups = ("params", "moment1", "moment2", "average")
        state = {k: [add_inputs(self.kind, state[k][0]), *state[k][1:]] for k in groups}
        with torch.no_grad():
            for k in groups:
                for i, (mine, saved) in enumerate(zip(getattr(self, k), state[k], strict=True)):
                    if not grow:
                        mine.copy_(saved)
                        continue
                    _, a, b = saved.shape
                    # New units in the average match the parameters; their moments are zero.
                    new = torch.zeros_like(mine) if "moment" in k else self.params[i].clone()
                    new[:, a:, :b] = 0
                    new[:, :a, :b] = saved[torch.arange(len(mine)) % len(saved)].to(self.device)
                    mine.copy_(new)


class BeliefNet(PopulationNet):
    """Guesses who holds each unseen card, to deal realistic hands in search.

    For every card, the outputs say how much likelier than chance each holder has it (as
    logarithms). Chance is in proportion to how many cards a holder has.
    """

    outputs = BELIEF_DIMS[0] * BELIEF_DIMS[1]

    def row_loss(self, out, y):
        """Cross-entropy per unseen card. y counts the copies each holder really has."""
        y = y.float().unflatten(-1, BELIEF_DIMS)
        room = y.sum(dim=-2, keepdim=True)
        score = out.unflatten(-1, BELIEF_DIMS) + room.clamp(min=1).log()
        score = score.masked_fill(room == 0, -1e9)
        nats = -(y * torch.log_softmax(score, dim=-1).clamp(min=-50)).sum(dim=(-1, -2))
        return nats / y.sum(dim=(-1, -2)).clamp(min=1)
