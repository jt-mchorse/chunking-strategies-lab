"""`scripts/run_matrix.py` finishes on a stdout that is not UTF-8 (#342).

The per-strategy progress line carries a literal arrow, an absent cell prints a
dash, and the `--help` text is built from a docstring with dashes in it. None
of those encode in ASCII or Latin-1, so under `PYTHONIOENCODING=ascii` (or an
ISO-8859-1 locale) the first progress line raised `UnicodeEncodeError` after
the first JSON was on disk: a traceback at exit 1, four JSONs and the summary
never written. #325 had made only the path in that line safe, and only for a
UTF-8 stream.

Every child pins `PYTHONIOENCODING` itself, so the result does not depend on
the host locale, and its output is captured as bytes. The in-process arms put
a real `io.TextIOWrapper` over a byte buffer on `sys.stdout`.
"""

from __future__ import annotations

import io
import os
import subprocess
import sys
from pathlib import Path

import pytest

from chunking_lab.io_utils import backslashreplace_stdout

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import scripts.run_matrix as rm  # noqa: E402

_SCRIPT = _REPO_ROOT / "scripts" / "run_matrix.py"
_STRATEGIES = ("fixed-size", "recursive", "semantic", "late-chunking", "structure-aware")

ARROW = "→"
EM_DASH = "—"
assert rm._ABSENT_CELL == EM_DASH
# What `backslashreplace` writes for them.
ARROW_ESCAPED = b"\\u2192"
EM_DASH_ESCAPED = b"\\u2014"

_NARROW = ("ascii", "latin-1", "ascii:strict")


def _run(encoding: str, *args: str) -> subprocess.CompletedProcess[bytes]:
    env = dict(os.environ)
    env.update(
        PYTHONIOENCODING=encoding,
        PYTHONUTF8="0",
        PYTHONPATH=os.pathsep.join([str(_REPO_ROOT), env.get("PYTHONPATH", "")]),
    )
    return subprocess.run(
        [sys.executable, str(_SCRIPT), *args],
        capture_output=True,
        check=False,
        env=env,
        cwd=_REPO_ROOT,
        timeout=300,
    )


def _wrapper(encoding: str, errors: str = "strict") -> tuple[io.BytesIO, io.TextIOWrapper]:
    raw = io.BytesIO()
    return raw, io.TextIOWrapper(raw, encoding=encoding, errors=errors, newline="\n")


@pytest.mark.parametrize("encoding", _NARROW)
def test_children_really_get_a_stdout_that_cannot_encode_the_arrow(encoding: str) -> None:
    """Control: the environment the other arms rely on is the one the child sees."""
    env = dict(os.environ)
    env.update(PYTHONIOENCODING=encoding, PYTHONUTF8="0")
    proc = subprocess.run(
        [sys.executable, "-c", f"import sys; sys.stdout.write({ARROW!r})"],
        capture_output=True,
        check=False,
        env=env,
    )
    assert proc.returncode == 1, proc
    assert b"UnicodeEncodeError" in proc.stderr, proc


@pytest.mark.parametrize("encoding", _NARROW)
def test_full_run_writes_every_file_on_a_narrow_stdout(encoding: str, tmp_path: Path) -> None:
    results = tmp_path / "results"
    proc = _run(encoding, "--results-dir", str(results))

    assert proc.returncode == 0, proc
    assert b"Traceback" not in proc.stderr, proc
    assert proc.stderr == b"", proc
    names = sorted(p.name for p in results.iterdir())
    for strategy in _STRATEGIES:
        assert sum(n.endswith(f"__{strategy}.json") for n in names) == 1, names
    assert sum(n.endswith("__summary.md") for n in names) == 1, names
    assert len(names) == 6, names

    lines = proc.stdout.splitlines()
    progress = [line for line in lines if ARROW_ESCAPED in line]
    assert len(progress) == 5, proc
    for strategy, line in zip(_STRATEGIES, progress, strict=True):
        assert line.startswith(strategy.encode("ascii")), line
    assert b"summary wrote " in lines[-1], proc
    # Nothing the stream could not encode reached it.
    proc.stdout.decode(encoding.partition(":")[0])
    assert ARROW.encode("utf-8") not in proc.stdout


def test_the_summary_file_is_still_utf8_on_an_ascii_stdout(tmp_path: Path) -> None:
    """The stream's handler is not the file's: the summary keeps its dash."""
    results = tmp_path / "results"
    proc = _run("ascii", "--results-dir", str(results))
    assert proc.returncode == 0, proc

    (summary,) = results.glob("*__summary.md")
    data = summary.read_bytes()
    title = f"# Chunking strategies {EM_DASH} retrieval metrics matrix\n"
    assert data.startswith(title.encode("utf-8")), data[:80]
    assert b"\\u" not in data


def test_utf8_stdout_is_unchanged(tmp_path: Path) -> None:
    """Control, green before the fix: a UTF-8 stream writes the arrow itself."""
    proc = _run("utf-8", "--results-dir", str(tmp_path / "results"))

    assert proc.returncode == 0, proc
    assert proc.stdout.count(f"  {ARROW}  ".encode()) == 5, proc
    assert b"\\u" not in proc.stdout, proc


@pytest.mark.parametrize("encoding", _NARROW)
def test_help_prints_on_a_narrow_stdout(encoding: str) -> None:
    """`--help` is the module docstring and the flag help, dashes included."""
    proc = _run(encoding, "--help")

    assert proc.returncode == 0, proc
    assert b"Traceback" not in proc.stderr, proc
    assert proc.stdout.startswith(b"usage:"), proc
    assert EM_DASH_ESCAPED in proc.stdout, proc
    assert b"--canonical-out" in proc.stdout, proc


def test_strategy_filter_run_on_an_ascii_stdout(tmp_path: Path) -> None:
    results = tmp_path / "results"
    proc = _run("ascii", "--results-dir", str(results), "--strategy", "recursive")

    assert proc.returncode == 0, proc
    assert [p.name.partition("__")[2] for p in results.iterdir()] == ["recursive.json"]
    assert ARROW_ESCAPED in proc.stdout, proc
    assert b"(no summary written" in proc.stdout, proc


def test_absent_wall_clock_cell_prints_on_an_ascii_stdout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A wall clock of 0.0 prints the absent-cell dash on the progress line."""
    monkeypatch.setattr(rm, "_wall_clock_cell", lambda ms: rm._ABSENT_CELL)
    raw, stream = _wrapper("ascii")
    monkeypatch.setattr(sys, "stdout", stream)

    rc = rm.main(["--results-dir", str(tmp_path / "results"), "--strategy", "fixed-size"])
    stream.flush()

    assert rc == 0
    assert b"wall_clock=" + EM_DASH_ESCAPED + b"ms  " + ARROW_ESCAPED in raw.getvalue()


@pytest.mark.parametrize("errors", ["strict", "replace"])
def test_main_puts_the_streams_own_handler_back(
    errors: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An in-process caller's `sys.stdout` is left as it was found."""
    raw, stream = _wrapper("ascii", errors)
    monkeypatch.setattr(sys, "stdout", stream)

    rc = rm.main(["--results-dir", str(tmp_path / "results"), "--strategy", "fixed-size"])

    assert rc == 0
    assert stream.errors == errors
    assert ARROW_ESCAPED in raw.getvalue()


def test_main_puts_the_handler_back_when_argparse_exits(monkeypatch: pytest.MonkeyPatch) -> None:
    raw, stream = _wrapper("ascii")
    monkeypatch.setattr(sys, "stdout", stream)

    with pytest.raises(SystemExit) as exc:
        rm.main(["--help"])

    assert exc.value.code == 0
    assert stream.errors == "strict"
    assert EM_DASH_ESCAPED in raw.getvalue()


def test_handler_applies_only_inside_the_block(monkeypatch: pytest.MonkeyPatch) -> None:
    raw, stream = _wrapper("ascii")
    monkeypatch.setattr(sys, "stdout", stream)

    with backslashreplace_stdout():
        assert stream.errors == "backslashreplace"
        print(f"a {ARROW} b")
    assert stream.errors == "strict"
    assert raw.getvalue() == b"a \\u2192 b\n"
    with pytest.raises(UnicodeEncodeError):
        print(ARROW)


def test_text_the_stream_can_encode_is_written_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw, stream = _wrapper("utf-8")
    monkeypatch.setattr(sys, "stdout", stream)

    with backslashreplace_stdout():
        print(f"a {ARROW} b {EM_DASH} café")
    stream.flush()

    assert raw.getvalue() == f"a {ARROW} b {EM_DASH} café\n".encode()


def test_a_stdout_that_cannot_be_reconfigured_is_left_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`None` (descriptor 1 closed at start-up), an in-memory stand-in with no
    `reconfigure`, and a closed stream: the block still runs."""
    ran = []

    monkeypatch.setattr(sys, "stdout", None)
    with backslashreplace_stdout():
        ran.append("none")

    stand_in = io.StringIO()
    monkeypatch.setattr(sys, "stdout", stand_in)
    with backslashreplace_stdout():
        print(ARROW)
        ran.append("stringio")
    assert stand_in.getvalue() == ARROW + "\n"

    _, closed = _wrapper("ascii")
    closed.close()
    monkeypatch.setattr(sys, "stdout", closed)
    with backslashreplace_stdout():
        ran.append("closed")

    assert ran == ["none", "stringio", "closed"]
