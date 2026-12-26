"""Colours and small drawings for the terminal. Everything is plain text when redirected."""

import sys

from rich.console import Console
from rich.text import Text

RED, GOLD, JADE, SKY, VIOLET = "#ff5f6d", "#ffc048", "#2dd4bf", "#60a5fa", "#a78bfa"
FAINT = "#6b7280"
WARM = (RED, GOLD, JADE)  # from poor to good
COOL = (VIOLET, SKY, JADE)


def use_utf8() -> None:
    """Redirected output on Windows may use an encoding that has no card suits."""
    for stream in (sys.stdout, sys.stderr):
        if not stream.isatty() and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")


def say(*parts) -> None:
    """Print text, or (text, style) pairs, without wrapping or guessing colours."""
    text = Text.assemble(*(p if isinstance(p, (tuple, Text)) else str(p) for p in parts))
    Console().print(text, soft_wrap=True, highlight=False)


def blend(colors, share: float) -> str:
    """The colour at `share` (0 to 1) of a gradient."""
    at = min(max(share, 0.0), 1.0) * (len(colors) - 1)
    i = min(int(at), len(colors) - 2)
    a, b = (
        [int(c.lstrip("#")[k : k + 2], 16) for k in (0, 2, 4)] for c in (colors[i], colors[i + 1])
    )
    return "#" + "".join(f"{round(x + (y - x) * (at - i)):02x}" for x, y in zip(a, b, strict=True))


def rate_style(rate: float) -> str:
    """A colour for a share of rounds won, where half is even."""
    return blend(WARM, 0.5 + (rate - 0.5) * 2)


def bar(share: float, width: int, colors=COOL) -> Text:
    """A progress bar whose colours belong to positions, so that it reveals a gradient."""
    eighths = round(min(max(share, 0.0), 1.0) * width * 8)
    full, rest = divmod(eighths, 8)
    text = Text(no_wrap=True)
    for i in range(full):
        text.append("█", blend(colors, i / max(1, width - 1)))
    if rest:
        text.append(" ▏▎▍▌▋▊▉"[rest], blend(colors, full / max(1, width - 1)))
    text.append("·" * (width - full - bool(rest)), FAINT)
    return text


def stacked(shares, colors, width: int) -> Text:
    """Shares of a whole, side by side."""
    text, at, total = Text(no_wrap=True), 0.0, sum(shares) or 1
    for share, color in zip(shares, colors, strict=True):
        start = round(at / total * width)
        at += share
        text.append("█" * (round(at / total * width) - start), color)
    return text


def area_chart(values, width: int, height: int, low: float, high: float, colors=WARM) -> list[Text]:
    """Rows of a filled chart, top first. Many values are averaged, few are widened."""
    n = len(values)
    if not n:
        return [Text(" " * width) for _ in range(height)]
    columns = []
    for x in range(width):
        a = x * n // width
        part = values[a : max(a + 1, (x + 1) * n // width)]
        share = (sum(part) / len(part) - low) / ((high - low) or 1)
        columns.append(max(1, round(min(max(share, 0.0), 1.0) * height * 8)))
    rows = []
    for y in range(height - 1, -1, -1):
        color = blend(colors, (y + 0.5) / height)
        cells = (" ▁▂▃▄▅▆▇█"[min(8, max(0, c - 8 * y))] for c in columns)
        rows.append(Text("".join(cells), color, no_wrap=True))
    return rows
