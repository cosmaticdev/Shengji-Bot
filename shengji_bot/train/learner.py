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
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8  # Adam's usual settings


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
        net = PopulationNet(2, 300, (256, 128), where, rng, half=precision, fused=False)
        for _ in range(3):
            loss = net.step(x.to(where), y.to(where), lr)
        results.append([loss.cpu(), *(m.cpu().flatten() for m in net.moment1)])
    # A NaN fails every comparison.
    return all(torch.cosine_similarity(a, b, dim=0) > 0.999 for a, b in zip(*results, strict=True))


@lru_cache
def fused_works(device: torch.device) -> bool:
    """Whether this GPU has PyTorch's Adam that passes over the weights once, and it is right."""
    if device.type == "cpu":
        return False  # no gain
    x = (torch.rand(3, 256, 300, generator=torch.Generator().manual_seed(0)) < 0.1).float() * 100
    y, lr = x[..., :3] / 50 - 0.5, torch.tensor([1e-3, 3e-4, 0.0])
    ends = []
    try:
        for fused in (False, True):
            rng = torch.Generator().manual_seed(1)
            net = PopulationNet(3, 300, (64, 32), device, rng, half=False, fused=fused)
            first = [p.detach().clone() for p in net.params]
            for _ in range(5):
                net.step(x.to(device), y.to(device), lr)
            ends.append([(p.detach() - f).cpu() for p, f in zip(net.params, first, strict=True)])
    except (RuntimeError, NotImplementedError, TypeError, AttributeError):
        return False
    # A NaN fails every comparison.
    return all(bool(((a - b).abs() < 2e-5).all()) for a, b in zip(*ends, strict=True))


def describe(device: torch.device) -> str:
    """For the log, such as 'cuda (NVIDIA GeForce RTX 4070), half precision'."""
    backend = getattr(torch, device.type, None)
    name = backend.get_device_name(device) if hasattr(backend, "get_device_name") else ""
    precision = "half" if half_works(device) else "full"
    adam = ", fast optimizer" if fused_works(device) else ""
    return f"{device}{f' ({name})' if name else ''}, {precision} precision{adam}"


class PopulationNet:
    outputs = HEADS

    def __init__(
        self, members, inputs, hidden, device, generator=None, half=None, kind="play", fused=None
    ):
        sizes = [inputs, *hidden, self.outputs]
        self.device = device
        self.kind = kind  # play, setup or belief
        self.half = half_works(device) if half is None else half
        self.fused = fused_works(device) if fused is None else fused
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
        """One Adam step on raw byte features. `lr` has one entry per member, on the CPU."""
        x = x.to(torch.half if self.half else torch.float, copy=True).mul_(1 / DIMS["one"])
        loss = self.row_loss(self.forward(x), y).mean(dim=1)
        grads = torch.autograd.grad(loss.sum() * SCALE, self.params)
        self.steps += 1
        # The average moves so slowly that every fourth step will do.
        every = 4 if self.steps > 100 else 1
        keep = min(0.999, self.steps / (self.steps + 10)) ** every
        with torch.no_grad():
            # On a GPU this costs as much as the backward pass, so passes over memory count.
            (self._adam_fused if self.fused else self._adam)(grads, lr)
            if self.steps % every == 0:
                for p, a in zip(self.params, self.average, strict=True):
                    a.lerp_(p, 1 - keep)
        return loss.detach()

    def _norms(self, grads):
        """The length of each member's gradient."""
        norm = torch.stack([torch.linalg.vector_norm(g, dim=(1, 2)) for g in grads])
        return torch.linalg.vector_norm(norm, dim=0) / SCALE

    def _adam_fused(self, grads, lr):
        norm = self._norms(grads)
        # What to divide gradients by, so that none is longer than 1. Members with an overflow
        # sit this step out.
        scale = ((norm + 1e-6).clamp(min=1.0) * SCALE).unbind()
        skip = (~norm.isfinite()).float().unbind()
        step = [torch.full((), float(self.steps), device=self.device)] * len(grads)
        groups = zip(
            *(zip(*(t.unbind() for t in group), strict=True)
              for group in (self.params, grads, self.moment1, self.moment2)),
            strict=True,
        )  # fmt: skip
        for m, (p, g, m1, m2) in enumerate(groups):
            torch._fused_adam_(
                p, g, m1, m2, [], step, lr=float(lr[m]), beta1=BETA1, beta2=BETA2,
                weight_decay=0.0, eps=EPS, amsgrad=False, maximize=False,
                grad_scale=scale[m], found_inf=skip[m],
            )  # fmt: skip

    def _adam(self, grads, lr):
        for g in grads:
            torch.nan_to_num_(g, 0.0, 0.0, 0.0)
        clip = (1.0 / (self._norms(grads) + 1e-6)).clamp(max=1.0).view(-1, 1, 1) / SCALE
        fix = (1 - BETA2**self.steps) ** 0.5
        rate = lr.to(self.device).view(-1, 1, 1) * fix / (1 - BETA1**self.steps)
        for p, g, m, v in zip(self.params, grads, self.moment1, self.moment2, strict=True):
            g.mul_(clip)
            m.lerp_(g, 1 - BETA1)
            v.mul_(BETA2).addcmul_(g, g, value=1 - BETA2)
            p.sub_(torch.div(m, v.sqrt().add_(EPS * fix)).mul_(rate))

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
