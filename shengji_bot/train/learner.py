"""A whole population of value networks trained in one batched pass.

Every weight has a leading population axis, so one matrix multiplication steps all
members at once while each keeps its own learning rate. The network predicts the three
parts of a round's outcome (win, levels, points); a member's `goal` says how much it
cares about each, and is folded into the last layer when the member plays.
"""

import torch

from shengji_bot.engine.features import DIMS

HEADS = 3


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


class PopulationNet:
    def __init__(self, members, inputs, hidden, device, generator=None):
        sizes = [inputs, *hidden, HEADS]
        self.device = device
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
        """(members, batch, inputs) -> (members, batch, HEADS)."""
        last = len(self.params) - 2
        for i in range(0, len(self.params), 2):
            x = torch.baddbmm(self.params[i + 1], x, self.params[i])
            if i < last:
                x = torch.relu(x)
        return x

    def step(self, x, y, lr):
        """One Adam step on raw byte features. `lr` has one entry per member."""
        x = x.float() / DIMS["one"]
        loss = (self.forward(x) - y).square().mean(dim=(1, 2))
        grads = torch.autograd.grad(loss.sum(), self.params)
        self.steps += 1
        t = self.steps
        b1, b2, keep = 0.9, 0.999, min(0.999, t / (t + 10))
        with torch.no_grad():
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

    def export(self, goals, averaged: bool):
        """Per member, [(weights, biases)] with the heads combined by its goal."""
        weights = self.average if averaged else self.params
        # Copied, because on the CPU numpy() would share memory with the live weights.
        source = [t.detach().cpu().numpy().copy() for t in weights]
        out = []
        for m, goal in enumerate(goals):
            layers = [(source[i][m], source[i + 1][m, 0]) for i in range(0, len(source), 2)]
            w, b = layers[-1]
            g = torch.tensor(goal, dtype=torch.float32).numpy()
            layers[-1] = ((w @ g)[:, None], (b @ g)[None])
            out.append(layers)
        return out

    def state(self):
        groups = ("params", "moment1", "moment2", "average")
        return {"steps": self.steps} | {
            k: [t.detach().cpu() for t in getattr(self, k)] for k in groups
        }

    def load(self, state):
        self.steps = state["steps"]
        with torch.no_grad():
            for k in ("params", "moment1", "moment2", "average"):
                for mine, saved in zip(getattr(self, k), state[k], strict=True):
                    mine.copy_(saved)
