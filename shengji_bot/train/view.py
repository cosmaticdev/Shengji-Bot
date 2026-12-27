"""What training shows: a live dashboard in a terminal, or plain lines for logs.

The dashboard is drawn from a `Run` alone. The trainer keeps one up to date, and `watch`
rebuilds one from the files of a run that trains somewhere else.
"""

import json
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

from rich import box
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from shengji_bot.ui import (
    FAINT,
    GOLD,
    JADE,
    RED,
    SKY,
    VIOLET,
    area_chart,
    bar,
    blend,
    rate_style,
    stacked,
)


@dataclass
class Run:
    """The state of a training run."""

    name: str
    title: str = ""
    about: str = ""  # the device, or where the run was read from
    history: list[dict] = field(default_factory=list)  # entries of history.jsonl
    progress: float | None = None  # of the whole run, if its limit is known
    seconds: float = 0.0  # of training so far
    phase: str = "starting"
    step: float = 0.0  # progress within the generation
    speed: float = 0.0  # self-play rounds per second
    note: str = ""

    @property
    def left(self) -> float | None:
        """Seconds of training to go, if the rest is as fast."""
        if not self.progress or not self.seconds:
            return None
        return max(0.0, self.seconds / self.progress - self.seconds)


def duration(seconds: float) -> str:
    minutes = int(seconds) // 60
    if minutes < 1:
        return f"{int(seconds)}s"
    if minutes < 10:
        return f"{minutes}m {int(seconds) % 60:02d}s"
    return f"{minutes // 60}h {minutes % 60:02d}m" if minutes >= 60 else f"{minutes}m"


def count(n: float) -> str:
    return f"{n / 1e6:.1f}M" if n >= 1e6 else f"{n / 1e3:.0f}k" if n >= 1e4 else f"{n:,.0f}"


def _panel(body, title: str, color: str, **kw) -> Panel:
    return Panel(body, title=f"[bold]{title}[/]", title_align="left", border_style=color,
                 box=box.ROUNDED, **kw)  # fmt: skip


def _header(run: Run) -> Panel:
    grid = Table.grid(expand=True, padding=(0, 1))
    grid.add_column(no_wrap=True)
    grid.add_column(justify="right", no_wrap=True, overflow="ellipsis", ratio=1)
    word = Text.assemble(("♠", "bold"), (" ♥ ", RED))
    letters = "SHENGJI"
    for i, letter in enumerate(letters):
        word.append(letter + " ", f"bold {blend((RED, GOLD, JADE, SKY), i / (len(letters) - 1))}")
    word.append_text(Text.assemble(("♣", "bold"), (" ♦", RED)))
    word.append(f"   {run.title or run.name}", "bold")
    if run.title and run.title != run.name:
        word.append(f"  {run.name}", FAINT)
    grid.add_row(word, Text(run.about, FAINT))
    return Panel(grid, box=box.HEAVY, border_style=GOLD)


def _progress(run: Run, width: int) -> Panel:
    size = max(10, width - 66)
    grid = Table.grid(padding=(0, 1), expand=True)
    grid.add_column(style="bold", no_wrap=True)
    grid.add_column(no_wrap=True, min_width=size)
    grid.add_column(justify="right", style="bold", no_wrap=True, min_width=4)
    grid.add_column(no_wrap=True, overflow="ellipsis", ratio=1)
    if run.progress is not None:
        about = f"{duration(run.seconds)} trained"
        if run.progress >= 1:
            about += ", finished"
        elif run.left is not None:
            end = datetime.now() + timedelta(seconds=run.left)
            about += f", {duration(run.left)} left, done {end:%a %H:%M}"
        grid.add_row("Run", bar(run.progress, size), f"{min(run.progress, 1):.0%}", Text(about))
    if run.progress is None or run.progress < 1:
        doing = run.phase + (f", {run.speed:,.0f} rounds/s" if run.speed else "")
        number = len(run.history) and run.history[-1]["generation"]
        colors = (GOLD, RED, VIOLET)
        grid.add_row(f"Gen {number + 1}", bar(run.step, size, colors), f"{min(run.step, 1):.0%}",
                     Text(doing, FAINT))  # fmt: skip
    return _panel(grid, "Progress", SKY)


def _recent(run: Run, value, last: int = 10) -> tuple[float, float]:
    """The mean of the last generations, and the change from those before."""
    values = [value(h) for h in run.history]
    now = values[-last:]
    before = values[-2 * last : -last] or now
    mean = sum(now) / len(now)
    return mean, mean - sum(before) / len(before)


def _tiles(run: Run) -> Table:
    grid = Table.grid(expand=True)
    rate, up = _recent(run, lambda h: h["vs_rules"]["win_rate"])
    levels, gain = _recent(run, lambda h: h["vs_rules"]["levels"])
    loss, drop = _recent(run, lambda h: h["loss"])
    last = run.history[-1]

    def trend(change, text, good=1):
        """Changes too small to show at this precision are none."""
        if not any(c in text for c in "123456789"):
            return Text("steady", FAINT)
        return Text(("▲ " if change > 0 else "▼ ") + text, JADE if change * good > 0 else RED)

    tiles = [
        ("Beats rule bot", f"{rate:.1%}", rate_style(rate), trend(up, f"{abs(up) * 100:.1f} pts")),
        ("Levels/round", f"{levels:+.2f}", JADE if levels > 0 else RED,
         trend(gain, f"{abs(gain):.2f}")),
        ("Loss", f"{loss:.3f}", SKY, trend(drop, f"{abs(drop):.2f}", -1)),
        ("Rounds played", count(last["rounds"]), VIOLET,
         Text(f"in {last['generation']} gens", FAINT)),
        ("Last gen", duration(last["seconds"]), GOLD,
         Text(f"{len(last['replaced'])} of {len(last['fitness'])} replaced", FAINT)),
    ]  # fmt: skip
    cells = []
    for title, value, color, below in tiles:
        grid.add_column(ratio=1)
        body = Text.assemble((value, f"bold {color}"), "\n", below, justify="center")
        cells.append(Panel(body, title=f"[bold]{title}[/]", border_style=color, box=box.ROUNDED))
    grid.add_row(*cells)
    return grid


def _chart(run: Run, width: int, height: int) -> Panel:
    rates = [h["vs_rules"]["win_rate"] for h in run.history]
    low, high = max(0.0, min(rates) - 0.02), min(1.0, max(rates) + 0.01)
    rows = area_chart(rates, max(10, width - 11), height, low, high)
    before = ""
    for i, row in enumerate(rows):
        label = f"{high - (high - low) * i / max(1, height - 1):4.0%} "
        rows[i] = Text.assemble((label if label != before else " " * 5, FAINT), row, no_wrap=True)
        before = label
    return _panel(Group(*rows), "Rounds won against the rule-based bot, by generation", JADE)


def _population(run: Run) -> Panel:
    last = run.history[-1]
    fitness, members = last["fitness"], last.get("members")
    top = max(0.01, *map(abs, fitness))
    table = Table(box=None, expand=True, padding=(0, 1), header_style=FAINT)
    for name, side in (("#", "right"), ("fitness", "right"), ("", "left")):
        table.add_column(name, justify=side, no_wrap=True)
    if members:
        goals = Text.assemble(("win", RED), " ", ("levels", GOLD), " ", ("points", SKY))
        table.add_column(goals, no_wrap=True)
        table.add_column("explores", justify="right", no_wrap=True)
    table.add_column("", no_wrap=True, overflow="ellipsis")
    parents = dict(map(tuple, last["replaced"]))
    for i, f in enumerate(fitness):
        fate = Text()
        if i == last["best"]:
            fate = Text("★ best", f"bold {GOLD}")
        elif i in parents:
            fate = Text(f"← copy of {parents[i] + 1}", RED)
        color = JADE if f > 0 else RED
        cells = [str(i + 1), Text(f"{f:+.3f}", color), bar(abs(f) / top, 8, (color, color))]
        if members:
            goal = stacked(members[i]["goal"], (RED, GOLD, SKY), 17)
            cells += [goal, f"{members[i]['eps']:.1%}"]
        table.add_row(*cells, fate)
    return _panel(table, "Population", VIOLET)


def _table(run: Run, rows: int) -> Panel:
    table = Table(box=None, expand=True, padding=(0, 1), header_style=FAINT)
    for name in ("gen", "rounds", "loss", "fitness", "won", "levels", "time"):
        table.add_column(name, justify="right", no_wrap=True)
    for h in reversed(run.history[-rows:]):
        rate, levels = h["vs_rules"]["win_rate"], h["vs_rules"]["levels"]
        table.add_row(
            str(h["generation"]), count(h["rounds"]), f"{h['loss']:.3f}",
            f"{min(h['fitness']):+.2f} to {max(h['fitness']):+.2f}",
            Text(f"{rate:.0%}", rate_style(rate)),
            Text(f"{levels:+.2f}", JADE if levels > 0 else RED),
            duration(h["seconds"]),
        )  # fmt: skip
    return _panel(table, "Latest generations", FAINT)


def dashboard(run: Run, width: int, height: int) -> Group:
    """As much as fits, the most important parts first."""
    parts, room = [_header(run), _progress(run, width)], height - 7
    foot = [Text(run.note, FAINT, justify="center", no_wrap=True)] if run.note else []
    room -= len(foot)
    if run.history:
        if room >= 4 and width >= 90:
            parts.append(_tiles(run))
            room -= 4
        members = len(run.history[-1]["fitness"]) + 3
        if room >= 6:
            tall = min(room - 2, max(members - 2, 12 if room < 26 else 16))
            if width >= 132 and members <= room:
                side = Table.grid(expand=True)
                left = width - 70
                side.add_column(width=left)
                side.add_column(ratio=1)
                side.add_row(_chart(run, left, tall), _population(run))
                parts.append(side)
                room -= tall + 2
            else:
                tall = min(tall, 10)
                parts.append(_chart(run, width, tall))
                room -= tall + 2
                if members <= room:
                    parts.append(_population(run))
                    room -= members
        if room >= 5:
            parts.append(_table(run, room - 3))
    return Group(*parts, *foot)


class PlainView:
    """One line per generation."""

    def __init__(self, log=None):
        self.log = log or (lambda text: print(text, flush=True))

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def start(self, run: Run) -> None:
        """Called once, before the first generation. The trainer keeps changing `run`."""

    def say(self, text: str) -> None:
        self.log(text)

    def generation(self, run: Run) -> None:
        """Called after a generation, which is the last one in run.history."""
        h, share = (
            run.history[-1],
            "" if run.progress is None else f" ({min(run.progress, 1):4.0%})",
        )
        extra = ""  # not in runs from before there were these
        if them := h.get("vs_doubleup"):
            extra += f"  vs doubleup {them['levels']:+.2f} ({them['win_rate']:.0%})"
        if kept := h.get("basics"):
            extra += f"  basics {sum(kept.values()) / len(kept):.0%}"
        self.log(
            f"{run.name} gen {h['generation']:3d}{share}"
            f"  loss {h['loss']:.3f}"
            f"  fitness {min(h['fitness']):+.2f}..{max(h['fitness']):+.2f}"
            f"  vs rules {h['vs_rules']['levels']:+.2f} ({h['vs_rules']['win_rate']:.0%})"
            f"{extra}"
            f"  replaced {len(h['replaced'])}/{len(h['fitness'])}  {h['seconds']:.0f}s"
        )


class LiveView(PlainView):
    """The dashboard, on a screen of its own until the run ends or is interrupted."""

    def __init__(self, console: Console | None = None):
        self.console = console or Console()
        super().__init__(lambda text: self.console.print(text, highlight=False, soft_wrap=True))
        self.run, self.live = None, None

    def __rich__(self):
        return dashboard(self.run, self.console.width, self.console.height)

    def start(self, run: Run) -> None:
        self.run = run
        run.note = run.note or "Ctrl-C stops; the same command continues"
        self.live = Live(self, console=self.console, screen=True, refresh_per_second=4)
        self.live.start()

    def __exit__(self, *_):
        if self.live:
            self.live.stop()
            self.live = None
            self.run.note = ""
            # Leave the last state behind in the ordinary screen.
            self.console.print(dashboard(self.run, self.console.width, 40))

    def generation(self, run: Run) -> None:
        pass


def pick_view(plain: bool = False) -> PlainView:
    """The dashboard if somebody is looking at a terminal."""
    return PlainView() if plain or not sys.stdout.isatty() else LiveView()


def find_run(runs: Path, name: str | None) -> Path:
    """The folder of a run, or of the one that trained last."""
    found = sorted(runs.glob(f"{name or '*'}/history.jsonl"), key=lambda p: p.stat().st_mtime)
    if not found:
        raise FileNotFoundError(
            f"no run {name or ''} in {runs}: a run appears after its first generation;"
            " give the folder with --runs"
        )
    return found[-1].parent


def read_run(folder: Path) -> Run:
    """A run as its files describe it."""
    path = folder / "history.jsonl"
    # The last line may still be on its way.
    lines = path.read_text().split("\n")[:-1]
    history = [json.loads(line) for line in lines]
    run = Run(folder.name, about=str(folder), history=history, phase="in progress")
    if history:
        last = history[-1]
        run.title, run.progress = last.get("title", ""), last.get("progress")
        run.seconds = sum(h["seconds"] for h in history)
        ago = time.time() - path.stat().st_mtime
        run.step = min(0.99, ago / max(1.0, last["seconds"]))
        earlier = history[-2]["rounds"] if len(history) > 1 else 0
        run.speed = (last["rounds"] - earlier) / max(0.1, last["seconds"])
        if ago > 3 * last["seconds"] + 60:
            run.phase, run.step, run.speed = f"nothing new for {duration(ago)}", 0.0, 0.0
    return run


def watch(folder: Path, every: float = 2.0, console: Console | None = None) -> None:
    """Follow a run that trains in another window until it ends."""
    console = console or Console()
    if not console.is_terminal:
        console.print(dashboard(read_run(folder), console.width, 40))
        return
    with LiveView(console) as view:
        run = read_run(folder)
        run.note = "Ctrl-C closes this view; training goes on"
        view.start(run)
        while run.progress is None or run.progress < 1:
            time.sleep(every)
            fresh = read_run(folder)
            fresh.note, run = run.note, fresh
            view.run = fresh
