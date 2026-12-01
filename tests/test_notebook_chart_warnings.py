"""Executing the notebook's cells raises no warning (#331).

`_LATENCY_CELL` called `ax.set_xticklabels(strategies, rotation=12)` without
fixing the tick positions first. Charts 1 and 2 call `ax.set_xticks(x)` before
it; chart 3 did not, so matplotlib warned

    UserWarning: set_ticklabels() should only be used with a fixed number of
    ticks, i.e. after set_ticks() or using a FixedLocator.

and `jupyter nbconvert --execute` committed that warning into the notebook as
a stderr block above the chart. These tests execute the builder's code cells
in order against the committed `results/`, the way the notebook does.
"""

from __future__ import annotations

import contextlib
import io
import warnings
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("nbformat")

from notebooks import _build_notebook  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parents[1]

# `plt.show()` on the headless Agg backend warns that it cannot open a window.
# That is this test's backend, not the cell: the notebook's inline backend
# draws the figure and says nothing.
_HEADLESS_SHOW = "FigureCanvasAgg is non-interactive"


def _run_notebook(monkeypatch: pytest.MonkeyPatch) -> tuple[dict[str, Any], list[str]]:
    """Execute every code cell in order; return the namespace and warnings."""
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    plt.close("all")
    monkeypatch.chdir(_REPO_ROOT)
    cells = [c.source for c in _build_notebook.build_notebook().cells if c.cell_type == "code"]
    assert len(cells) == 4
    assert cells[-1] == _build_notebook._LATENCY_CELL.rstrip("\n")
    ns: dict[str, Any] = {}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with contextlib.redirect_stdout(io.StringIO()):
            for source in cells:
                exec(source, ns)  # noqa: S102
    messages = [
        f"{w.category.__name__}: {w.message}"
        for w in caught
        if not str(w.message).startswith(_HEADLESS_SHOW)
    ]
    return ns, messages


def test_executing_the_notebook_cells_raises_no_warning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ns, messages = _run_notebook(monkeypatch)
    ns["plt"].close("all")
    assert messages == []


def test_the_latency_chart_keeps_its_ticks_and_labels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One tick per bar at 0..n-1, labelled with the strategy, rotated 12."""
    ns, _ = _run_notebook(monkeypatch)
    plt = ns["plt"]
    recall_ax, snippet_ax, latency_ax = (fig.axes[0] for fig in map(plt.figure, plt.get_fignums()))
    strategies = ns["strategies"]
    try:
        assert strategies == [
            "fixed-size",
            "recursive",
            "semantic",
            "late-chunking",
            "structure-aware",
        ]
        assert [float(t) for t in latency_ax.get_xticks()] == [0.0, 1.0, 2.0, 3.0, 4.0]
        assert [t.get_text() for t in latency_ax.get_xticklabels()] == strategies
        assert {t.get_rotation() for t in latency_ax.get_xticklabels()} == {12.0}
        # Each bar is centred on its own tick.
        centres = [bar.get_x() + bar.get_width() / 2 for bar in latency_ax.patches]
        assert centres == pytest.approx([0.0, 1.0, 2.0, 3.0, 4.0])
        # And the axis reads like its two siblings.
        for sibling in (recall_ax, snippet_ax):
            assert [float(t) for t in sibling.get_xticks()] == [
                float(t) for t in latency_ax.get_xticks()
            ]
            assert [t.get_text() for t in sibling.get_xticklabels()] == strategies
    finally:
        plt.close("all")
