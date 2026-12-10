"""`validate` without `--out`: a stdout that cannot be written is exit 2 with one line (#340).

The report went to stdout through a bare `sys.stdout.write`. With descriptor 1
closed (`>&-`) `sys.stdout` is `None`, so a clean file exited 1, the code
documented for "findings", with an `AttributeError` traceback. With stdout a
pipe whose reader had gone, the write only filled Python's buffer, `main`
returned, and the interpreter's flush at exit failed: exit 120 and a
`BrokenPipeError` printed by the interpreter. `--out /dev/stdout` exits 2 with
one line in both cases, and the parser description promises
"Exit 0 clean / 1 findings / 2 I/O error".

Every closed-descriptor, broken-pipe and full-device arm runs `validate` in a
child process, so the descriptors of the pytest process are never touched. The
broken pipe is made before the child starts (the read end is closed first), so
there is no race with a reader. `/dev/full` fails every write with `ENOSPC`; it
exists on Linux, which is what CI runs, and not on macOS, where those arms skip.
"""

from __future__ import annotations

import errno
import io
import os
import subprocess
import sys
from pathlib import Path

import pytest

from chunking_lab import validate

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX descriptors and sh")

_REPO = Path(__file__).resolve().parent.parent
_TIMEOUT_S = 120.0
_CLEAN = _REPO / "data" / "queries.jsonl"
_VALIDATE = [sys.executable, "-m", "chunking_lab.validate"]
_PREFIX = "failed to write the report to stdout: "
_CLOSED_LINE = f"{_PREFIX}stdout is closed\n".encode()

_needs_dev_full = pytest.mark.skipif(
    not os.path.exists("/dev/full"), reason="no /dev/full on this platform (macOS)"
)


def _os_error_line(code: int) -> bytes:
    """The stderr line for a write that failed with errno *code*, as this platform words it."""
    return f"{_PREFIX}{OSError(code, os.strerror(code))}\n".encode()


@pytest.fixture
def with_findings(tmp_path: Path) -> Path:
    """A queries file with two rows and one finding per row."""
    path = tmp_path / "bad.jsonl"
    path.write_text('{"id": "q1"}\nnot json\n', encoding="utf-8")
    return path


@pytest.fixture
def large_report(tmp_path: Path) -> Path:
    """Enough malformed rows that the `--json` report is far larger than any stream buffer."""
    path = tmp_path / "many.jsonl"
    path.write_text("not json\n" * 4000, encoding="utf-8")
    return path


def _run(
    args: list[str],
    *,
    stdout: int | None = subprocess.PIPE,
    stderr: int | None = subprocess.PIPE,
    redirect: str = "",
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[bytes]:
    """Run `validate` in a child; *redirect* is `sh` redirection applied to it (`>&-`)."""
    command = [*_VALIDATE, *args]
    if redirect:
        command = ["sh", "-c", f'exec "$@" {redirect}', "sh", *command]
    return subprocess.run(
        command,
        cwd=_REPO,
        stdout=stdout,
        stderr=stderr,
        env=env,
        timeout=_TIMEOUT_S,
        check=False,
    )


def _run_closed_stdout(args: list[str]) -> subprocess.CompletedProcess[bytes]:
    """Descriptor 1 closed before the interpreter starts, so `sys.stdout` is `None`."""
    return _run(args, stdout=None, redirect=">&-")


def _run_broken_pipe(
    args: list[str], *, stderr_too: bool = False, redirect: str = ""
) -> subprocess.CompletedProcess[bytes]:
    """Stdout is a pipe whose read end was closed before the child was started."""
    read_end, write_end = os.pipe()
    os.close(read_end)
    try:
        return _run(
            args,
            stdout=write_end,
            stderr=write_end if stderr_too else subprocess.PIPE,
            redirect=redirect,
        )
    finally:
        os.close(write_end)


def _run_dev_full(args: list[str]) -> subprocess.CompletedProcess[bytes]:
    """Stdout is `/dev/full`, where every write fails with `ENOSPC`."""
    fd = os.open("/dev/full", os.O_WRONLY)
    try:
        return _run(args, stdout=fd)
    finally:
        os.close(fd)


_FAILURES = [
    pytest.param(_run_closed_stdout, lambda: _CLOSED_LINE, id="closed"),
    pytest.param(_run_broken_pipe, lambda: _os_error_line(errno.EPIPE), id="broken-pipe"),
    pytest.param(
        _run_dev_full, lambda: _os_error_line(errno.ENOSPC), id="dev-full", marks=_needs_dev_full
    ),
]
_FORMATS = [pytest.param([], id="text"), pytest.param(["--json"], id="json")]


# --- the report cannot be written: exit 2, one line, nothing else ------------


@pytest.mark.parametrize("flags", _FORMATS)
@pytest.mark.parametrize(("run", "expected_line"), _FAILURES)
def test_clean_file_with_unwritable_stdout_exits_2_with_one_line(run, expected_line, flags) -> None:
    done = run([str(_CLEAN), *flags])
    assert done.stderr == expected_line()
    assert done.returncode == 2


@pytest.mark.parametrize("flags", _FORMATS)
@pytest.mark.parametrize(("run", "expected_line"), _FAILURES)
def test_file_with_findings_and_unwritable_stdout_exits_2_not_1(
    run, expected_line, flags, with_findings: Path
) -> None:
    """Exit 1 would say "the file has findings" for a report nobody received.

    The finding lines text mode prints to stderr still come first, exactly as a
    run with a working stdout prints them, and the write failure follows.
    """
    working = _run([str(with_findings), *flags])
    assert working.returncode == 1
    done = run([str(with_findings), *flags])
    assert done.stderr == working.stderr + expected_line()
    assert done.returncode == 2


@pytest.mark.parametrize(("run", "expected_line"), _FAILURES)
def test_report_larger_than_the_buffer_exits_2_with_one_line(
    run, expected_line, large_report: Path
) -> None:
    """Here `write` itself fails, not the final flush: the buffer fills many times over."""
    working = _run([str(large_report), "--json"])
    assert working.returncode == 1
    assert len(working.stdout) > 256 * 1024
    done = run([str(large_report), "--json"])
    assert done.stderr == expected_line()
    assert done.returncode == 2


def test_stdout_that_cannot_encode_the_report_exits_2_with_one_line(tmp_path: Path) -> None:
    """`PYTHONIOENCODING=ascii` and a non-ASCII file name: the status line cannot be encoded."""
    path = tmp_path / "café.jsonl"
    path.write_bytes(_CLEAN.read_bytes())
    done = _run([str(path)], env={**os.environ, "PYTHONIOENCODING": "ascii"})
    lines = done.stderr.splitlines()
    assert len(lines) == 1, done.stderr
    assert lines[0].startswith(_PREFIX.encode() + b"'ascii' codec can't encode")
    assert done.stdout == b""
    assert done.returncode == 2


# --- stderr cannot be written either: still exit 2, and nothing raised --------


@pytest.mark.parametrize("flags", _FORMATS)
def test_stdout_and_stderr_both_closed_exits_2(flags) -> None:
    done = _run([str(_CLEAN), *flags], stdout=None, stderr=None, redirect=">&- 2>&-")
    assert done.returncode == 2


@pytest.mark.parametrize("flags", _FORMATS)
def test_stdout_and_stderr_on_the_same_broken_pipe_exits_2(flags) -> None:
    """`2>&1 | reader` after the reader has gone: the message cannot be delivered either."""
    done = _run_broken_pipe([str(_CLEAN), *flags], stderr_too=True)
    assert done.returncode == 2


@pytest.mark.parametrize("flags", _FORMATS)
def test_broken_stdout_pipe_with_stderr_closed_exits_2(flags) -> None:
    read_end, write_end = os.pipe()
    os.close(read_end)
    try:
        done = _run([str(_CLEAN), *flags], stdout=write_end, stderr=None, redirect="2>&-")
    finally:
        os.close(write_end)
    assert done.returncode == 2


@_needs_dev_full
@pytest.mark.parametrize("flags", _FORMATS)
def test_stdout_and_stderr_both_on_dev_full_exits_2(flags) -> None:
    fd = os.open("/dev/full", os.O_WRONLY)
    try:
        done = _run([str(_CLEAN), *flags], stdout=fd, stderr=fd)
    finally:
        os.close(fd)
    assert done.returncode == 2


# --- controls: these hold with and without the fix ---------------------------


@pytest.mark.parametrize("flags", _FORMATS)
def test_control_working_stdout_gets_the_report_and_exit_0(flags) -> None:
    done = _run([str(_CLEAN), *flags])
    assert done.returncode == 0
    assert done.stderr == b""
    assert done.stdout.endswith(b"\n")
    if flags:
        assert done.stdout.startswith(b"{")
    else:
        assert done.stdout.startswith(b"ok: ")


def test_control_working_stdout_with_findings_exits_1(with_findings: Path) -> None:
    done = _run([str(with_findings)])
    assert done.returncode == 1
    assert done.stdout.startswith(b"fail: ")
    assert _PREFIX.encode() not in done.stderr


def test_control_out_dev_stdout_already_exits_2_on_closed_stdout() -> None:
    """The behaviour the default destination is brought into line with."""
    done = _run([str(_CLEAN), "--out", "/dev/stdout"], stdout=None, redirect=">&-")
    assert done.returncode == 2
    assert done.stderr.startswith(b"failed to write /dev/stdout: ")
    assert len(done.stderr.splitlines()) == 1


def test_control_out_dev_stdout_already_exits_2_on_broken_pipe() -> None:
    done = _run_broken_pipe([str(_CLEAN), "--out", "/dev/stdout"])
    assert done.returncode == 2
    assert done.stderr.startswith(b"failed to write /dev/stdout: ")
    assert len(done.stderr.splitlines()) == 1


# --- in process: stand-in streams, which have no descriptor to re-point ------


class _FailingStream(io.StringIO):
    """Accepts `write`, fails `flush` with *error*, and has no descriptor."""

    def __init__(self, error: Exception) -> None:
        super().__init__()
        self._error = error

    def flush(self) -> None:
        raise self._error


def test_stdout_none_returns_2(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    monkeypatch.setattr(sys, "stdout", None)
    assert validate.main([str(_CLEAN)]) == 2
    monkeypatch.undo()
    assert capsys.readouterr().err == _CLOSED_LINE.decode()


def test_closed_stdout_object_returns_2(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    closed = io.StringIO()
    closed.close()
    monkeypatch.setattr(sys, "stdout", closed)
    assert validate.main([str(_CLEAN)]) == 2
    monkeypatch.undo()
    assert capsys.readouterr().err == f"{_PREFIX}I/O operation on closed file\n"


def test_flush_failure_on_a_stream_without_a_descriptor_returns_2(
    monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    error = OSError(errno.EIO, os.strerror(errno.EIO))
    monkeypatch.setattr(sys, "stdout", _FailingStream(error))
    assert validate.main([str(_CLEAN)]) == 2
    monkeypatch.undo()
    assert capsys.readouterr().err == f"{_PREFIX}{error}\n"


@pytest.mark.parametrize(
    "stderr",
    [
        pytest.param(lambda: None, id="none"),
        pytest.param(lambda: _FailingStream(OSError(errno.EPIPE, "Broken pipe")), id="oserror"),
        pytest.param(lambda: _FailingStream(ValueError("closed")), id="valueerror"),
    ],
)
def test_unwritable_stderr_does_not_raise_and_still_returns_2(
    stderr, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", stderr())
    assert validate.main([str(_CLEAN)]) == 2


def test_failed_stream_is_left_flushable_so_the_exit_flush_cannot_fail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """After a failed flush the text is still buffered and the interpreter flushes again at exit.

    That second failure is what replaced the exit status with 120. The stream's
    descriptor is pointed at the null device, so the next flush succeeds. The
    stream here is a pipe this test made, never the pytest process's stdout.
    """
    read_end, write_end = os.pipe()
    os.close(read_end)
    stream = os.fdopen(write_end, "w", encoding="utf-8")
    try:
        monkeypatch.setattr(sys, "stdout", stream)
        assert validate.main([str(_CLEAN)]) == 2
        monkeypatch.undo()
        stream.flush()
        assert os.fstat(stream.fileno()).st_rdev == os.stat(os.devnull).st_rdev
    finally:
        monkeypatch.undo()
        stream.close()
