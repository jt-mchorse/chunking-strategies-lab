"""With no stderr, diagnostics are dropped and nothing else changes (#346).

Python sets `sys.stderr` to `None` when descriptor 2 is closed at start-up
(`2>&-`). `sys.stderr.write(...)` then raises `AttributeError`, and argparse
prints its usage text to stdout. `python -m chunking_lab.validate BAD.jsonl
--out FILE 2>&-` crashed on its first finding and never wrote FILE; a missing
queries file and `scripts/run_matrix.py --ks 0` exited 1 where they exit 2.

Each child-process row runs one command twice, once with descriptor 2 on the
null device and once with descriptor 2 really closed, and compares the two
stdouts byte for byte, the two `--out` files and the two exit codes.
`subprocess` has no way to say "closed" for a standard stream, so the child
closes descriptor 2 itself between `fork` and `exec`.

The two entry points are `python -m chunking_lab.validate` and
`scripts/run_matrix.py`. `notebooks/_build_notebook.py` writes nothing to
stderr and is not changed.
"""

from __future__ import annotations

import io
import json
import os
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from chunking_lab import io_utils, validate

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import scripts.run_matrix as rm  # noqa: E402

_TIMEOUT_S = 300.0
_CLEAN = _REPO_ROOT / "data" / "queries.jsonl"
_VALIDATE = [sys.executable, "-m", "chunking_lab.validate"]
_RUN_MATRIX = [sys.executable, str(_REPO_ROOT / "scripts" / "run_matrix.py")]
_STRATEGIES = ("fixed-size", "recursive", "semantic", "late-chunking", "structure-aware")

child_process = pytest.mark.skipif(sys.platform == "win32", reason="POSIX descriptors")


def _close_descriptors(*fds: int) -> None:
    for fd in fds:
        os.close(fd)


def _run(
    argv: list[str],
    *,
    closed: tuple[int, ...] = (),
    stderr: int = subprocess.DEVNULL,
    cwd: Path = _REPO_ROOT,
) -> subprocess.CompletedProcess[bytes]:
    """Run *argv*; the descriptors in *closed* are closed in the child before it starts.

    The child imports this checkout whatever is installed: `PYTHONPATH` is absolute.
    """
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(_REPO_ROOT), env.get("PYTHONPATH", "")])
    return subprocess.run(
        argv,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=stderr,
        timeout=_TIMEOUT_S,
        cwd=str(cwd),
        env=env,
        check=False,
        preexec_fn=(lambda: _close_descriptors(*closed)) if closed else None,
    )


def _write_bad(directory: Path) -> Path:
    """A queries file with two rows, neither valid, and four findings."""
    path = directory / "bad.jsonl"
    path.write_text('{"id": "q1"}\nnot json\n', encoding="utf-8")
    return path


# A row builds its command from a scratch directory, which is where its input
# and any `--out` file live. The two runs of a row get the same input and
# separate `--out` paths.
Build = Callable[[Path, Path], list[str]]  # (input directory, output directory) -> argv

# name -> (argv builder, exit code, whether the command writes anything to stdout)
CASES: dict[str, tuple[Build, int, bool]] = {
    "validate-findings-out-file": (
        lambda src, out: [*_VALIDATE, str(_write_bad(src)), "--out", str(out / "report.txt")],
        1,
        False,
    ),
    "validate-findings": (lambda src, out: [*_VALIDATE, str(_write_bad(src))], 1, True),
    "validate-findings-out-dev-stdout": (
        lambda src, out: [*_VALIDATE, str(_write_bad(src)), "--out", "/dev/stdout"],
        1,
        True,
    ),
    "validate-findings-json": (
        lambda src, out: [*_VALIDATE, str(_write_bad(src)), "--json"],
        1,
        True,
    ),
    "validate-missing-file": (lambda src, out: [*_VALIDATE, str(src / "missing.jsonl")], 2, False),
    "validate-usage-error": (lambda src, out: [*_VALIDATE], 2, False),
    "validate-unknown-flag": (lambda src, out: [*_VALIDATE, str(_CLEAN), "--bogus"], 2, False),
    "validate-help": (lambda src, out: [*_VALIDATE, "--help"], 0, True),
    "validate-clean": (lambda src, out: [*_VALIDATE, str(_CLEAN)], 0, True),
    "validate-clean-out-file": (
        lambda src, out: [*_VALIDATE, str(_CLEAN), "--out", str(out / "report.txt")],
        0,
        False,
    ),
    "validate-unwritable-out": (
        # A path component that is a regular file: the write fails with ENOTDIR.
        lambda src, out: [
            *_VALIDATE,
            str(_write_bad(src)),
            "--out",
            str(_write_bad(src) / "under" / "report.txt"),
        ],
        2,
        False,
    ),
    "validate-clean-out-dev-stderr": (
        lambda src, out: [*_VALIDATE, str(_CLEAN), "--out", "/dev/stderr"],
        0,
        False,
    ),
    "run-matrix-bad-ks": (
        lambda src, out: [*_RUN_MATRIX, "--results-dir", str(out / "results"), "--ks", "0"],
        2,
        False,
    ),
    "run-matrix-unknown-flag": (lambda src, out: [*_RUN_MATRIX, "--bogus"], 2, False),
    "run-matrix-help": (lambda src, out: [*_RUN_MATRIX, "--help"], 0, True),
}

# Rows that were already the same before the fix: they write nothing to stderr.
# They pin that the fix leaves an ordinary run alone.
CONTROLS = {
    "validate-findings-json",
    "validate-help",
    "validate-clean",
    "validate-clean-out-file",
    "run-matrix-help",
}


def _files(directory: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(directory)): p.read_bytes()
        for p in sorted(directory.rglob("*"))
        if p.is_file()
    }


@child_process
def test_the_child_really_starts_without_a_stderr() -> None:
    """The helper is what every row rests on: check it does what it says."""
    program = "import os, sys\nprint(sys.stderr is None)\nos.fstat(2)\n"
    with_stderr = _run([sys.executable, "-c", program])
    without = _run([sys.executable, "-c", program], closed=(2,))
    assert (with_stderr.stdout, with_stderr.returncode) == (b"False\n", 0)
    assert without.stdout == b"True\n"
    assert without.returncode == 1  # `os.fstat(2)` raised: the descriptor is closed


def test_the_controls_are_rows_of_the_table() -> None:
    assert set(CASES) > CONTROLS


@child_process
@pytest.mark.parametrize("name", sorted(CASES))
def test_stdout_files_and_exit_code_are_the_same_with_no_stderr(name: str, tmp_path: Path) -> None:
    build, code, writes_stdout = CASES[name]
    src, out_with, out_without = tmp_path / "src", tmp_path / "with", tmp_path / "without"
    for directory in (src, out_with, out_without):
        directory.mkdir()
    with_stderr = _run(build(src, out_with))
    without = _run(build(src, out_without), closed=(2,))
    assert with_stderr.returncode == code
    assert bool(with_stderr.stdout) is writes_stdout
    assert without.returncode == code
    assert without.stdout == with_stderr.stdout
    assert _files(out_without) == _files(out_with)


@child_process
def test_the_report_file_is_written_when_there_are_findings(tmp_path: Path) -> None:
    """The measured case: the first finding crashed `main` before `--out` was written."""
    report = tmp_path / "report.txt"
    done = _run([*_VALIDATE, str(_write_bad(tmp_path)), "--out", str(report)], closed=(2,))
    assert done.returncode == 1
    assert done.stdout == b""
    text = report.read_text(encoding="utf-8")
    assert text.startswith("fail: ")
    assert text.endswith(" rows=2 valid=0 findings=4\n")


@child_process
def test_the_diagnostics_still_reach_a_stderr_that_exists(tmp_path: Path) -> None:
    """Control: the lines are dropped only when there is nowhere to send them."""
    findings = _run([*_VALIDATE, str(_write_bad(tmp_path))], stderr=subprocess.PIPE)
    assert findings.stderr.count(b"\n") == 4
    assert findings.stderr.startswith(b"line 1 [")
    missing = _run([*_VALIDATE, str(tmp_path / "missing.jsonl")], stderr=subprocess.PIPE)
    assert missing.stderr.startswith(b"file not found: ")
    usage = _run([*_VALIDATE], stderr=subprocess.PIPE)
    assert usage.stderr.startswith(b"usage: ")
    bad_ks = _run(
        [*_RUN_MATRIX, "--results-dir", str(tmp_path / "r"), "--ks", "0"], stderr=subprocess.PIPE
    )
    assert bad_ks.stderr.startswith(b"::error::")
    assert bad_ks.stderr.count(b"\n") == 1


def _masked(stdout: bytes) -> bytes:
    """A run's progress lines with the one measured value, the timing, blanked."""
    return re.sub(rb"wall_clock=\d+ms", b"wall_clock=?ms", stdout)


@child_process
def test_a_full_matrix_run_is_the_same_with_no_stderr(tmp_path: Path) -> None:
    """Control for the success path, which writes nothing to stderr.

    Two runs differ in their timings and `run_at`, so this row compares the
    progress lines with the timing blanked, the names of the files written and
    the keys of each JSON, not bytes. `--results-dir` is relative so that both
    runs print the same paths.
    """
    outcomes = []
    for name, closed in (("with", ()), ("without", (2,))):
        cwd = tmp_path / name
        cwd.mkdir()
        done = _run(
            [*_RUN_MATRIX, "--results-dir", "out", "--canonical-out"], closed=closed, cwd=cwd
        )
        assert done.returncode == 0
        written = cwd / "out"
        shapes = {
            p.name: sorted(json.loads(p.read_text(encoding="utf-8")))
            for p in sorted(written.glob("*.json"))
        }
        assert sorted(shapes) == sorted(f"canonical__{s}.json" for s in _STRATEGIES)
        outcomes.append((_masked(done.stdout), sorted(p.name for p in written.iterdir()), shapes))
    assert outcomes[0][0].count(b"wall_clock=?ms") == len(_STRATEGIES)
    assert outcomes[1] == outcomes[0]


# --- descriptor 2 is not handed to a file the command opens ---

DESCRIPTOR_PROGRAM = """
import json, os, sys, tempfile
from chunking_lab import io_utils

seen = {}


def is_null_device(fd):
    try:
        return os.path.samestat(os.fstat(fd), os.stat(os.devnull))
    except OSError:
        return None  # closed


@io_utils.standing_in_for_a_missing_stderr()
def body():
    with tempfile.TemporaryFile() as opened:
        seen["opened_on"] = opened.fileno()
    seen["during"] = is_null_device(2)
    seen["inheritable_during"] = os.get_inheritable(2)
    seen["stderr_during"] = type(sys.stderr).__name__
    sys.stderr.write("dropped")
    sys.stderr.flush()
    return 7


seen["code"] = body()
seen["after"] = is_null_device(2)
seen["stderr_after"] = type(sys.stderr).__name__
seen["stdin_after"] = is_null_device(0)
print(json.dumps(seen))
"""


@child_process
def test_a_closed_descriptor_2_is_on_the_null_device_while_the_block_runs() -> None:
    done = _run([sys.executable, "-c", DESCRIPTOR_PROGRAM], closed=(2,))
    seen = json.loads(done.stdout)
    assert seen["opened_on"] != 2
    assert seen["during"] is True
    assert seen["inheritable_during"] is True  # a child process gets a stderr too
    assert seen["stderr_during"] == "_DiscardingStream"
    assert seen["code"] == 7
    # ...and both are put back, for a program that calls `main` in process.
    assert seen["after"] is None
    assert seen["stderr_after"] == "NoneType"


@child_process
def test_closed_descriptors_0_and_2_leave_0_closed_afterwards() -> None:
    """`os.open` returns 0 here, so the null device is moved to 2 and 0 is closed again."""
    done = _run([sys.executable, "-c", DESCRIPTOR_PROGRAM], closed=(0, 2))
    seen = json.loads(done.stdout)
    assert seen["during"] is True
    assert seen["opened_on"] == 0  # still the lowest free number, and not 2
    assert (seen["after"], seen["stdin_after"]) == (None, None)


@child_process
def test_an_open_descriptor_2_is_left_alone() -> None:
    """Control: a stderr that exists is not replaced by anything."""
    done = _run([sys.executable, "-c", DESCRIPTOR_PROGRAM])
    seen = json.loads(done.stdout)
    assert seen["stderr_during"] == seen["stderr_after"] == "TextIOWrapper"
    assert (seen["during"], seen["after"]) == (True, True)  # `_run` put it on the null device


REPOINTED_PROGRAM = """
import os, sys
from chunking_lab import io_utils


@io_utils.standing_in_for_a_missing_stderr()
def body():
    fd = os.open(sys.argv[1], os.O_WRONLY | os.O_CREAT, 0o600)
    os.dup2(fd, 2)
    os.close(fd)
    return 0


body()
print(os.path.samestat(os.fstat(2), os.stat(sys.argv[1])))
"""


@child_process
def test_a_descriptor_2_the_block_pointed_elsewhere_is_not_closed(tmp_path: Path) -> None:
    target = tmp_path / "elsewhere.log"
    done = _run([sys.executable, "-c", REPOINTED_PROGRAM, str(target)], closed=(2,))
    assert done.stdout == b"True\n"


# Runs an entry point's `main` in a child and reports every path `os.open`
# returned descriptor 2 for. `atomic_write_text` creates its temp file with
# `os.open`, so an output file that lands on descriptor 2 is listed.
RECORDING_PROGRAM = """
import json, os, sys

on_descriptor_2 = []
real_open = os.open


def recording_open(path, *args, **kwargs):
    fd = real_open(path, *args, **kwargs)
    if fd == 2:
        on_descriptor_2.append(os.fspath(path))
    return fd


os.open = recording_open
if sys.argv[1] == "validate":
    from chunking_lab.validate import main
else:
    from scripts.run_matrix import main
code = main(sys.argv[2:])
print(json.dumps({"code": code, "on_descriptor_2": on_descriptor_2, "devnull": os.devnull}))
"""


@child_process
def test_the_validate_report_temp_file_is_not_opened_on_descriptor_2(tmp_path: Path) -> None:
    """Measured before the fix: `.report.txt.<random>.tmp` was descriptor 2."""
    report = tmp_path / "report.txt"
    argv = [sys.executable, "-c", RECORDING_PROGRAM, "validate", str(_CLEAN), "--out", str(report)]
    done = _run(argv, closed=(2,))
    seen = json.loads(done.stdout.splitlines()[-1])
    assert seen["code"] == 0
    assert seen["on_descriptor_2"] == [seen["devnull"]]
    assert report.read_text(encoding="utf-8").startswith("ok: ")


@child_process
def test_no_run_matrix_output_file_is_opened_on_descriptor_2(tmp_path: Path) -> None:
    """Measured before the fix: the reservation and all six temp files were descriptor 2."""
    results = tmp_path / "results"
    argv = [sys.executable, "-c", RECORDING_PROGRAM, "run_matrix", "--results-dir", str(results)]
    done = _run(argv, closed=(2,))
    seen = json.loads(done.stdout.splitlines()[-1])
    assert seen["code"] == 0
    assert seen["on_descriptor_2"] == [seen["devnull"]]
    assert len(list(results.glob("*.json"))) == len(_STRATEGIES)


# --- in process: a caller of `main` whose `sys.stderr` is `None` ---


def test_validate_main_in_process_returns_2_for_a_missing_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "stderr", None)
    code = validate.main([str(tmp_path / "missing.jsonl")])
    assert sys.stderr is None  # the caller's own setting is put back
    monkeypatch.undo()
    assert code == 2
    assert capsys.readouterr().out == ""


def test_validate_main_in_process_keeps_argparse_usage_off_stdout(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "stderr", None)
    with pytest.raises(SystemExit) as raised:
        validate.main([])
    assert sys.stderr is None  # put back on the way out of an exception too
    monkeypatch.undo()
    assert raised.value.code == 2
    assert capsys.readouterr().out == ""


def test_validate_main_in_process_prints_only_the_totals_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "stderr", None)
    code = validate.main([str(_write_bad(tmp_path))])
    monkeypatch.undo()
    out = capsys.readouterr().out
    assert code == 1
    assert out.count("\n") == 1
    assert out.endswith(" rows=2 valid=0 findings=4\n")
    assert "[" not in out  # the per-line findings carry a `[code]` and belong to stderr


def test_run_matrix_main_in_process_returns_2_for_a_bad_ks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "stderr", None)
    code = rm.main(["--results-dir", str(tmp_path / "results"), "--ks", "0"])
    assert sys.stderr is None
    monkeypatch.undo()
    assert code == 2
    assert capsys.readouterr().out == ""


def test_run_matrix_main_in_process_keeps_argparse_usage_off_stdout(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "stderr", None)
    with pytest.raises(SystemExit) as raised:
        rm.main(["--bogus"])
    assert sys.stderr is None
    monkeypatch.undo()
    assert raised.value.code == 2
    assert capsys.readouterr().out == ""


def test_an_existing_stderr_is_left_in_place(monkeypatch: pytest.MonkeyPatch) -> None:
    """Control: `main` writes to the stream the caller has, and leaves it there."""
    mine = io.StringIO()
    monkeypatch.setattr(sys, "stderr", mine)
    seen: list[object] = []

    @io_utils.standing_in_for_a_missing_stderr()
    def body() -> int:
        seen.append(sys.stderr)
        print("to stderr", file=sys.stderr)
        return 0

    assert body() == 0
    assert seen == [mine]
    assert sys.stderr is mine
    assert mine.getvalue() == "to stderr\n"


def test_a_block_inside_a_block_restores_once_at_the_outer_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "stderr", None)
    with io_utils.standing_in_for_a_missing_stderr():
        with io_utils.standing_in_for_a_missing_stderr():
            pass
        assert sys.stderr is not None  # the inner block did not take it away
    assert sys.stderr is None
