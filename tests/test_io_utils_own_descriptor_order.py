"""A write to one of the process's own descriptors follows what it already printed (#338).

`atomic_write_text("/dev/stdout", ...)` writes to a duplicate of descriptor 1
(#334). `print` writes to `sys.stdout`, which keeps the text in Python's buffer
whenever stdout is a pipe or a file. The helper did not flush that buffer, so
its text reached the pipe or file first and the lines printed earlier arrived
at interpreter exit: two printed lines followed by a JSON payload came out as
the payload, then the two lines.

Every ordering arm runs a child process under `sh`, which does the
redirection, so pytest's capture of descriptors 1 and 2 is not involved. The
arms that swap `sys.stdout` for something that cannot be flushed run in
process, against a file the test holds open, and pin that the write still
happens and nothing is raised.
"""

from __future__ import annotations

import io
import os
import subprocess
import sys
from pathlib import Path

import pytest

from chunking_lab.io_utils import atomic_write_text

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX descriptor aliases")

_REPO = Path(__file__).resolve().parent.parent
_TIMEOUT_S = 120.0
_needs_proc_fd = pytest.mark.skipif(
    not os.path.isdir("/proc/self/fd"), reason="no /proc/self/fd on this platform (macOS)"
)

# Prints two lines, writes the payload to the target in `sys.argv[1]`, prints one more.
_PRINT_THEN_WRITE = """
import sys
from chunking_lab.io_utils import atomic_write_text
print("printed 1")
print("printed 2")
atomic_write_text(sys.argv[1], "payload\\n")
print("printed 3")
"""
_IN_ORDER = b"printed 1\nprinted 2\npayload\nprinted 3\n"


def _sh(script: str, child: str, *args: str | Path) -> subprocess.CompletedProcess[bytes]:
    """Run *script* under `sh` with `$1` the interpreter, `$2` the child source, `$3`... *args*."""
    return subprocess.run(
        ["sh", "-c", script, "sh", sys.executable, child, *map(str, args)],
        cwd=_REPO,
        capture_output=True,
        timeout=_TIMEOUT_S,
        check=False,
    )


def _assert_ok(done: subprocess.CompletedProcess[bytes]) -> None:
    assert done.returncode == 0, done.stderr.decode(errors="replace")
    assert done.stderr == b""


# --- stdout: a pipe, a file, an appended file ---------------------------------


def test_stdout_piped_holds_the_printed_lines_before_the_payload() -> None:
    done = _sh('"$1" -c "$2" /dev/stdout | cat', _PRINT_THEN_WRITE)
    _assert_ok(done)
    assert done.stdout == _IN_ORDER


def test_stdout_redirected_to_a_file_holds_the_printed_lines_before_the_payload(
    tmp_path: Path,
) -> None:
    out = tmp_path / "o.txt"
    _assert_ok(_sh('"$1" -c "$2" /dev/stdout > "$3"', _PRINT_THEN_WRITE, out))
    assert out.read_bytes() == _IN_ORDER
    assert [p.name for p in tmp_path.iterdir()] == ["o.txt"]


def test_stdout_appended_to_a_log_keeps_the_earlier_line_then_program_order(
    tmp_path: Path,
) -> None:
    log = tmp_path / "run.log"
    log.write_bytes(b"earlier line\n")
    _assert_ok(_sh('"$1" -c "$2" /dev/stdout >> "$3"', _PRINT_THEN_WRITE, log))
    assert log.read_bytes() == b"earlier line\n" + _IN_ORDER


@pytest.mark.parametrize(
    "target", ["/dev/fd/1", pytest.param("/proc/self/fd/1", marks=_needs_proc_fd)]
)
def test_other_spellings_of_descriptor_1_are_in_order_too(target: str) -> None:
    done = _sh('"$1" -c "$2" "$3" | cat', _PRINT_THEN_WRITE, target)
    _assert_ok(done)
    assert done.stdout == _IN_ORDER


def test_a_symlink_to_dev_stdout_is_in_order(tmp_path: Path) -> None:
    link = tmp_path / "summary.md"
    link.symlink_to("/dev/stdout")
    done = _sh('"$1" -c "$2" "$3" | cat', _PRINT_THEN_WRITE, link)
    _assert_ok(done)
    assert done.stdout == _IN_ORDER
    assert link.is_symlink()


# --- a different descriptor number sharing stdout's open file ------------------


def test_descriptor_3_duplicated_from_stdout_is_in_order() -> None:
    # `3>&1`: descriptor 3 is the same pipe as stdout. The number in the path
    # does not say that, which is why the flush is not limited to `/dev/stdout`.
    done = _sh('"$1" -c "$2" /dev/fd/3 3>&1 | cat', _PRINT_THEN_WRITE)
    _assert_ok(done)
    assert done.stdout == _IN_ORDER


def test_stderr_target_with_stdout_sharing_its_file_is_in_order(tmp_path: Path) -> None:
    # `> file 2>&1`: the payload goes to descriptor 2, the prints to descriptor
    # 1, and both are one open file.
    out = tmp_path / "both.txt"
    done = _sh('"$1" -c "$2" /dev/stderr > "$3" 2>&1', _PRINT_THEN_WRITE, out)
    assert done.returncode == 0
    assert out.read_bytes() == _IN_ORDER


# --- the stream the caller swapped out -----------------------------------------


def test_text_printed_before_sys_stdout_was_swapped_still_comes_first() -> None:
    child = """
import contextlib, io, sys
from chunking_lab.io_utils import atomic_write_text
print("printed before the swap")
with contextlib.redirect_stdout(io.StringIO()):
    print("captured, never reaches the pipe")
    atomic_write_text("/dev/stdout", "payload\\n")
print("printed after")
"""
    done = _sh('"$1" -c "$2" | cat', child)
    _assert_ok(done)
    assert done.stdout == b"printed before the swap\npayload\nprinted after\n"


# --- the CLI case from the issue -----------------------------------------------


def test_run_matrix_summary_symlinked_to_stdout_follows_the_per_strategy_lines(
    tmp_path: Path,
) -> None:
    results = tmp_path / "results"
    results.mkdir()
    (results / "summary.md").symlink_to("/dev/stdout")
    done = subprocess.run(
        [
            "sh",
            "-c",
            '"$1" scripts/run_matrix.py --results-dir "$2" --canonical-out | cat',
            "sh",
            sys.executable,
            str(results),
        ],
        cwd=_REPO,
        capture_output=True,
        timeout=_TIMEOUT_S,
        check=False,
    )
    _assert_ok(done)
    lines = done.stdout.decode().splitlines()
    heading = next(i for i, line in enumerate(lines) if line.startswith("# "))
    per_strategy = [i for i, line in enumerate(lines) if "canonical__" in line and "→" in line]
    wrote = next(i for i, line in enumerate(lines) if line.startswith("summary wrote "))
    assert len(per_strategy) == 5
    assert max(per_strategy) < heading < wrote, done.stdout.decode()
    assert (results / "summary.md").is_symlink()


# --- a stream that cannot be flushed must not turn into a traceback ------------


class _NoFlush:
    """A stand-in stream with `write` and nothing else."""

    def write(self, text: str) -> int:
        return len(text)


class _FlushFails(io.StringIO):
    def flush(self) -> None:
        raise BrokenPipeError(32, "Broken pipe")


def _closed_stream() -> io.StringIO:
    stream = io.StringIO()
    stream.close()
    return stream


def _detached_stream() -> io.TextIOWrapper:
    stream = io.TextIOWrapper(io.BytesIO())
    stream.detach()
    return stream


@pytest.mark.parametrize(
    "make_stream",
    [lambda: None, _closed_stream, _detached_stream, _FlushFails, _NoFlush],
    ids=["none", "closed", "detached", "flush-raises-oserror", "no-flush-method"],
)
@pytest.mark.parametrize("name", ["stdout", "stderr", "__stdout__", "__stderr__"])
def test_an_unflushable_stream_is_skipped_and_the_write_happens(
    name: str, make_stream: object, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "held.txt"
    out.write_bytes(b"earlier line\n")
    with open(out, "ab") as held:
        monkeypatch.setattr(sys, name, make_stream())  # type: ignore[operator]
        atomic_write_text(f"/dev/fd/{held.fileno()}", "payload\n")
        monkeypatch.undo()
    assert out.read_bytes() == b"earlier line\npayload\n"


def test_child_with_stdout_and_stderr_closed_at_startup_still_writes(tmp_path: Path) -> None:
    # `>&- 2>&-`: Python starts with `sys.stdout` and `sys.stderr` set to None.
    out = tmp_path / "r.txt"
    child = """
import sys
from chunking_lab.io_utils import atomic_write_text
assert sys.stdout is None and sys.stderr is None
atomic_write_text("/dev/fd/3", "payload\\n")
"""
    done = _sh('"$1" -c "$2" 3> "$3" >&- 2>&-', child, out)
    assert done.returncode == 0
    assert out.read_bytes() == b"payload\n"


def test_child_that_closed_sys_stdout_itself_still_writes(tmp_path: Path) -> None:
    out = tmp_path / "r.txt"
    child = """
import sys
from chunking_lab.io_utils import atomic_write_text
print("printed, then the stream is closed")
sys.stdout.close()
atomic_write_text("/dev/fd/3", "payload\\n")
"""
    done = _sh('"$1" -c "$2" 3> "$3" | cat', child, out)
    _assert_ok(done)
    assert done.stdout == b"printed, then the stream is closed\n"
    assert out.read_bytes() == b"payload\n"


def test_a_closed_target_descriptor_is_still_ebadf_after_the_flush() -> None:
    # The flush must not change what a closed target reports (#334): the
    # printed line still arrives, and the write raises `OSError` (EBADF).
    child = """
import errno, sys
from chunking_lab.io_utils import atomic_write_text
print("printed")
try:
    atomic_write_text("/dev/fd/9", "payload\\n")
except OSError as exc:
    print("refused", exc.errno == errno.EBADF)
"""
    done = _sh('"$1" -c "$2" 9>&- | cat', child)
    _assert_ok(done)
    assert done.stdout == b"printed\nrefused True\n"


# --- controls: green against the unfixed helper --------------------------------


def test_control_an_ordinary_file_target_does_not_flush_stdout(tmp_path: Path) -> None:
    # The flush belongs to the descriptor branch only. A write to a named file
    # leaves the printed line in the buffer: the reader sees the marker the
    # child wrote straight to descriptor 1 first, and the printed line at exit.
    out = tmp_path / "report.txt"
    child = """
import os, sys
from chunking_lab.io_utils import atomic_write_text
print("printed")
atomic_write_text(sys.argv[1], "payload\\n")
os.write(1, b"marker\\n")
"""
    done = _sh('"$1" -c "$2" "$3" | cat', child, out)
    _assert_ok(done)
    assert done.stdout == b"marker\nprinted\n"
    assert out.read_bytes() == b"payload\n"


def test_control_stderr_alone_was_already_in_order(tmp_path: Path) -> None:
    # `sys.stderr` is line-buffered even when redirected, so each line printed
    # to it was already on the descriptor before the helper wrote.
    out = tmp_path / "e.txt"
    child = """
import sys
from chunking_lab.io_utils import atomic_write_text
print("warned 1", file=sys.stderr)
atomic_write_text("/dev/stderr", "payload\\n")
print("warned 2", file=sys.stderr)
"""
    done = _sh('"$1" -c "$2" 2> "$3"', child, out)
    assert done.returncode == 0
    assert out.read_bytes() == b"warned 1\npayload\nwarned 2\n"
