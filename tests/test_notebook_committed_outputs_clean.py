"""The committed notebook ships no warning or error output (#331).

`notebooks/comparison.ipynb` is committed with executed outputs so a reviewer
sees the charts without installing jupyter. Whatever a cell wrote to stderr
when it was executed is committed with it. The latency chart cell shipped a
matplotlib `UserWarning` (and a kernel temp path) above chart 3 that way.

This reads the notebook as plain JSON on purpose. The other notebook tests
need the `[notebook]` extra and skip in CI's default install (D-010, #144),
so a lock on the committed file has to work without it to run there at all.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_NOTEBOOK = _REPO_ROOT / "notebooks" / "comparison.ipynb"


def _unclean_outputs(notebook: dict[str, Any]) -> list[str]:
    """One line per cell output that is a stderr stream or a raised error."""
    found: list[str] = []
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] != "code":
            continue
        for output in cell["outputs"]:
            kind = output["output_type"]
            if kind == "stream" and output["name"] == "stderr":
                text = "".join(output["text"])
                found.append(f"cell {index} stderr: {text.strip()[:200]}")
            elif kind == "error":
                found.append(f"cell {index} error: {output['ename']}: {output['evalue']}")
    return found


def _committed() -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads(_NOTEBOOK.read_text(encoding="utf-8"))
    return loaded


def test_no_committed_cell_output_is_a_stderr_stream_or_an_error() -> None:
    found = _unclean_outputs(_committed())
    assert not found, (
        "notebooks/comparison.ipynb ships output a reader sees as a warning or "
        "traceback block above a chart:\n  "
        + "\n  ".join(found)
        + "\nFix the cell in notebooks/_build_notebook.py, then rebuild and "
        "re-execute the notebook."
    )


def test_the_scan_walks_the_executed_cells() -> None:
    """The lock above is not green because it found nothing to look at."""
    code_cells = [c for c in _committed()["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 4
    assert all(cell["outputs"] for cell in code_cells)
    kinds = {output["output_type"] for cell in code_cells for output in cell["outputs"]}
    assert kinds == {"stream", "display_data"}


def test_the_scan_reports_the_output_shape_this_issue_shipped() -> None:
    """Control: the scan flags the shapes it exists for, and only those."""
    warning = {
        "name": "stderr",
        "output_type": "stream",
        "text": [
            "/tmp/ipykernel_1/1.py:10: UserWarning: set_ticklabels() should only be used\n",
            "  ax.set_xticklabels(strategies, rotation=12)\n",
        ],
    }
    printed = {"name": "stdout", "output_type": "stream", "text": ["Loaded 5 strategy runs\n"]}
    raised = {"output_type": "error", "ename": "KeyError", "evalue": "'10'", "traceback": []}
    notebook = {
        "cells": [
            {"cell_type": "markdown", "source": ["# title"]},
            {"cell_type": "code", "outputs": [printed]},
            {"cell_type": "code", "outputs": [warning, printed]},
            {"cell_type": "code", "outputs": [raised]},
        ]
    }
    found = _unclean_outputs(notebook)
    assert len(found) == 2
    assert found[0].startswith("cell 2 stderr: /tmp/ipykernel_1/1.py:10: UserWarning")
    assert found[1] == "cell 3 error: KeyError: '10'"
