"""The training dashboard, which needs no PyTorch."""

import io
import json

import pytest
from rich.console import Console

from shengji_bot.cli import main
from shengji_bot.train.view import LiveView, PlainView, Run, dashboard, find_run, read_run
from shengji_bot.ui import area_chart, bar, blend, stacked


def entry(generation, old=False, members=3, **kw):
    """A line of history.jsonl, also as written before it had the last three fields."""
    share = generation / 20
    made = {
        "generation": generation, "rounds": 4000 * generation, "loss": 0.3 - share / 10,
        "belief": None, "fitness": [0.1 * i - 0.1 for i in range(members)], "error": 0.02,
        "best": members - 1, "genes": {}, "replaced": [[0, members - 1]],
        "vs_rules": {"levels": share - 0.5, "win_rate": 0.4 + share / 4}, "seconds": 12.5,
    }  # fmt: skip
    if not old:
        genes = {"lr": 1e-3, "eps": 0.02, "goal": [0.2, 0.5, 0.3]}
        made |= {"members": [genes] * members, "progress": share, "title": "Dragon"}
    return made | kw


def draw(run, width, height):
    console = Console(
        width=width, height=height, file=io.StringIO(), force_terminal=True, legacy_windows=False
    )
    lines = console.render_lines(dashboard(run, width, height), pad=False)
    return ["".join(s.text for s in line) for line in lines]


@pytest.mark.parametrize("old", [False, True])
@pytest.mark.parametrize("generations", [0, 1, 7, 300])
def test_the_dashboard_fits_every_window(old, generations):
    history = [entry(g, old, members=6) for g in range(1, generations + 1)]
    run = Run("bot", "Dragon", "cpu", history, 0.4, 60.0, "learning", 0.5, 900.0, "Ctrl-C stops")
    for width in (60, 80, 100, 131, 140, 220):
        for height in (12, 24, 30, 50):
            lines = draw(run, width, height)
            assert len(lines) <= height and max(map(len, lines)) <= width
            text = "\n".join(lines)
            assert "Dragon" in text and "40%" in text and "Ctrl-C" in text
    assert "1m 30s left" in "\n".join(draw(run, 140, 50))


def test_drawings():
    assert (
        blend(("#000000", "#ffffff"), 0.5) == "#808080" and blend(("#000000",) * 3, 1) == "#000000"
    )
    assert [len(bar(x, 10)) for x in (-1, 0, 0.33, 0.999, 1, 2)] == [10] * 6
    assert bar(0.5, 10).plain == "█████·····"
    assert stacked((1, 1, 2), ("red", "green", "blue"), 8).plain == "█" * 8
    rows = [r.plain for r in area_chart([0.0, 0.5, 1.0], 3, 2, 0, 1)]
    assert rows == ["  █", "▁██"]


def test_logs_have_a_line_per_generation():
    lines = []
    with PlainView(lines.append) as view:
        view.generation(Run("bot", history=[entry(4)], progress=0.2))
        view.generation(Run("bot", history=[entry(5)]))
    assert lines[0].startswith("bot gen   4 ( 20%)  loss 0.280") and "replaced 1/3" in lines[0]
    assert len(lines) == 2 and "%)  loss" not in lines[1]


def test_the_live_view_leaves_the_result_behind():
    out = io.StringIO()
    console = Console(width=100, height=30, file=out, force_terminal=True, legacy_windows=False)
    run = Run("bot", history=[entry(20)], progress=1.0, seconds=100.0)
    with LiveView(console) as view:
        view.start(run)
    text = out.getvalue()
    assert "\x1b[?1049h" in text  # it had a screen of its own
    assert "finished" in text.split("\x1b[?1049l")[1]


def test_watching_a_run(tmp_path, capsys):
    for name, last in (("first", 3), ("second", 20)):
        folder = tmp_path / name
        folder.mkdir()
        lines = [json.dumps(entry(g)) for g in range(1, last + 1)]
        # One more is being written.
        (folder / "history.jsonl").write_text("\n".join(lines) + '\n{"generation"')
    assert find_run(tmp_path, "first").name == "first"
    run = read_run(tmp_path / "second")
    assert (len(run.history), run.progress, run.title) == (20, 1.0, "Dragon")
    assert run.seconds == pytest.approx(250) and run.speed == pytest.approx(320)
    assert main(["watch", "second", "--runs", str(tmp_path)]) == 0
    assert "Dragon" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="no run"):
        main(["watch", "third", "--runs", str(tmp_path)])


def test_without_a_command_there_is_an_overview(capsys):
    assert main([]) == 0
    assert "examples:" in capsys.readouterr().out
