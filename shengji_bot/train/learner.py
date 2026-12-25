"""A whole population of value networks trained in one batched pass.

Every weight has a leading population axis, so one matrix multiplication steps all
members at once while each keeps its own learning rate. The network predicts the three
parts of a round's outcome (win, levels, points). BeliefNet guesses the hidden cards.
"""

import torch

from shengji_bot.engine.features import BELIEF_DIMS, DIMS

HEADS = 3
SCALE = 1024.0  # keeps half-precision gradients clear of underflow


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


class PopulationNet:
    outputs = HEADS

    def __init__(self, members, inputs, hidden, device, generator=None):
        sizes = [inputs, *hidden, self.outputs]
        self.device = device
        self.half = device.type != "cpu"  # more than twice as fast on a GPU
        self.params = []
        for i, (a, b) in enumerate(zip(sizes, sizes[1:], strict=False)):
            # Inputs are sparse, so the first layer can start larger; start the output near 0.
            scale = 0.1 if i == 0 else (2 / a) ** 0.5 if i < len(sizes) - 2 else 0.01
            w = torch.randn(members, a, b, generator=generator) * scale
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
        loss = self.row_loss(self.forward(x.float() / DIMS["one"]), y).mean(dim=1)
        grads = torch.autograd.grad(loss.sum() * SCALE, self.params)
        self.steps += 1
        t = self.steps
        b1, b2, keep = 0.9, 0.999, min(0.999, t / (t + 10))
        with torch.no_grad():
            grads = [torch.nan_to_num(g / SCALE, 0.0, 0.0, 0.0) for g in grads]
            norm = sum(g.square().sum(dim=(1, 2)) for g in grads).sqrt()
            clip = (1.0 / (norm + 1e-6)).clamp(max=1.0).view(-1, 1, 1)
            rate = lr.view(-1, 1, 1) / (1 - b1**t)
            for p, g, m, v, a in zip(
                self.params, grads, self.moment1, self.moment2, self.average, strict=True
            ):
                g = g * clip
                m.mul_(b1).add_(g, alpha=1 - b1)
                v.mul_(b2).addcmul_(g, g, value=1 - b2)
                p.sub_(rate * m / ((v / (1 - b2**t)).sqrt() + 1e-8))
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
                    jitter *= noise * p[source].std(correction=0)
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
        with torch.no_grad():
            for k in ("params", "moment1", "moment2", "average"):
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
