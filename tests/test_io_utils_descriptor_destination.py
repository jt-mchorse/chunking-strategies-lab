"""`atomic_write_text` writes to the descriptor when `--out` is an alias for one (#334).

`--out /dev/stdout` exited 0 when the caller piped stdout and 2 when the caller
redirected it to a file: `os.stat("/dev/stdout")` reports the file behind the
descriptor, so the target looked regular, and on macOS the temp file was then
attempted at `/dev/fd/.1.<hex>.tmp`. On Linux the same path resolves to the
redirected file itself, so the helper would rename a new file over it and leave
the shell's descriptor on an orphaned inode; with `>> log` the earlier lines
are lost from the path.

The CLI arms run the real `python -m chunking_lab.validate` under `sh`, which
does the redirection, exactly as an operator would type it. What they expect is
the same on macOS and Linux and is never a per-platform constant: the report
bytes come from a run of the same command to a regular file, and every arm
that redirects to a file also asserts the file is still the inode the shell
opened. Nothing here is skipped on Linux; the two `/proc` arms are skipped
only where there is no `/proc/self/fd` (macOS).
"""

from __future__ import annotations

import os
import pty
import select
import subprocess
import sys
from pathlib import Path

import pytest

from chunking_lab.io_utils import _descriptor_alias, _own_descriptor, atomic_write_text

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX descriptor aliases")

_REPO = Path(__file__).resolve().parent.parent
_QUERIES = _REPO / "data" / "queries.jsonl"
_VALIDATE = '"$1" -m chunking_lab.validate "$2" --out'
_TIMEOUT_S = 120.0
_needs_proc_fd = pytest.mark.skipif(
    not os.path.isdir("/proc/self/fd"), reason="no /proc/self/fd on this platform (macOS)"
)


def _sh(script: str, *args: str | Path) -> subprocess.CompletedProcess[bytes]:
    """Run *script* under `sh` with `$1` the interpreter, `$2` the queries file, `$3`... *args*."""
    return subprocess.run(
        ["sh", "-c", script, "sh", sys.executable, str(_QUERIES), *map(str, args)],
        cwd=_REPO,
        capture_output=True,
        timeout=_TIMEOUT_S,
        check=False,
    )


def _assert_ok(done: subprocess.CompletedProcess[bytes]) -> None:
    assert done.returncode == 0, done.stderr.decode(errors="replace")
    assert done.stderr == b""


@pytest.fixture(scope="module")
def report(tmp_path_factory: pytest.TempPathFactory) -> bytes:
    """The bytes `validate --out <regular file>` writes for the committed queries."""
    out = tmp_path_factory.mktemp("reference") / "report.txt"
    _assert_ok(_sh(f'{_VALIDATE} "$3"', out))
    data = out.read_bytes()
    assert data.endswith(b"\n")
    assert len(data) > 1
    return data


# --- the CLI, with the shell doing the redirection -------------------------


def test_cli_stdout_redirected_to_a_file(tmp_path: Path, report: bytes) -> None:
    out = tmp_path / "o.txt"
    out.write_bytes(b"")
    inode = os.stat(out).st_ino
    done = _sh(f'{_VALIDATE} /dev/stdout > "$3"', out)
    _assert_ok(done)
    assert done.stdout == b""
    assert out.read_bytes() == report
    assert os.stat(out).st_ino == inode, "the redirected file was replaced by a rename"
    assert [p.name for p in tmp_path.iterdir()] == ["o.txt"]


def test_cli_stdout_appended_to_a_log_keeps_the_earlier_line(tmp_path: Path, report: bytes) -> None:
    log = tmp_path / "run.log"
    log.write_bytes(b"earlier line\n")
    inode = os.stat(log).st_ino
    _assert_ok(_sh(f'{_VALIDATE} /dev/stdout >> "$3"', log))
    assert log.read_bytes() == b"earlier line\n" + report
    assert os.stat(log).st_ino == inode
    assert [p.name for p in tmp_path.iterdir()] == ["run.log"]


def test_cli_stdout_piped(report: bytes) -> None:
    done = _sh(f"{_VALIDATE} /dev/stdout | cat")
    _assert_ok(done)
    assert done.stdout == report


def test_cli_dev_fd_3_on_a_file(tmp_path: Path, report: bytes) -> None:
    out = tmp_path / "r.txt"
    out.write_bytes(b"")
    inode = os.stat(out).st_ino
    done = _sh(f'{_VALIDATE} /dev/fd/3 3> "$3"', out)
    _assert_ok(done)
    assert done.stdout == b""
    assert out.read_bytes() == report
    assert os.stat(out).st_ino == inode
    assert [p.name for p in tmp_path.iterdir()] == ["r.txt"]


def test_cli_dev_fd_3_appended_keeps_the_earlier_line(tmp_path: Path, report: bytes) -> None:
    log = tmp_path / "run.log"
    log.write_bytes(b"earlier line\n")
    _assert_ok(_sh(f'{_VALIDATE} /dev/fd/3 3>> "$3"', log))
    assert log.read_bytes() == b"earlier line\n" + report


def test_cli_stderr_redirected_to_a_file(tmp_path: Path, report: bytes) -> None:
    out = tmp_path / "e.txt"
    done = _sh(f'{_VALIDATE} /dev/stderr 2> "$3"', out)
    assert done.returncode == 0
    assert out.read_bytes() == report
    assert [p.name for p in tmp_path.iterdir()] == ["e.txt"]


def test_cli_report_lands_between_the_shells_own_writes(tmp_path: Path, report: bytes) -> None:
    # One `>` for the whole group, so all three writers share one open file and
    # one position. A write through a SEPARATE open of the same file (what
    # opening /proc/self/fd/1 gives on Linux) would start at offset 0, and the
    # `echo after` that follows would then overwrite the start of the report.
    out = tmp_path / "group.txt"
    _assert_ok(_sh(f'{{ echo before; {_VALIDATE} /dev/stdout; echo after; }} > "$3"', out))
    assert out.read_bytes() == b"before\n" + report + b"after\n"


def test_cli_symlink_to_dev_stdout_appended(tmp_path: Path, report: bytes) -> None:
    logs = tmp_path / "logs"
    logs.mkdir()
    log = logs / "run.log"
    log.write_bytes(b"earlier line\n")
    link = tmp_path / "out.txt"
    link.symlink_to("/dev/stdout")
    _assert_ok(_sh(f'{_VALIDATE} "$4" >> "$3"', log, link))
    assert log.read_bytes() == b"earlier line\n" + report
    assert link.is_symlink()
    assert [p.name for p in logs.iterdir()] == ["run.log"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["logs", "out.txt"]


def test_cli_stdout_on_a_terminal(report: bytes) -> None:
    primary, secondary = pty.openpty()
    try:
        proc = subprocess.Popen(
            [sys.executable, "-m", "chunking_lab.validate", str(_QUERIES), "--out", "/dev/stdout"],
            cwd=_REPO,
            stdin=subprocess.DEVNULL,
            stdout=secondary,
            stderr=subprocess.PIPE,
        )
        os.close(secondary)
        secondary = -1
        # The terminal turns "\n" into "\r\n"; read until the whole report is in.
        want = report.replace(b"\n", b"\r\n")
        got = b""
        while len(got) < len(want):
            ready, _, _ = select.select([primary], [], [], _TIMEOUT_S)
            if not ready:
                break
            try:
                piece = os.read(primary, 4096)
            except OSError:  # Linux reports EIO once the other side is closed
                break
            if not piece:
                break
            got += piece
        _, err = proc.communicate(timeout=_TIMEOUT_S)
    finally:
        os.close(primary)
        if secondary != -1:
            os.close(secondary)
    assert proc.returncode == 0, err.decode(errors="replace")
    assert got == want


def test_cli_closed_descriptor_exits_2_and_names_no_temp_file() -> None:
    done = _sh(f"{_VALIDATE} /dev/fd/9 9>&-")
    assert done.returncode == 2
    err = done.stderr.decode()
    assert err.startswith("failed to write /dev/fd/9: ")
    assert ".tmp" not in err


def test_cli_read_only_descriptor_exits_2_and_leaves_the_file(tmp_path: Path) -> None:
    source = tmp_path / "input.txt"
    source.write_bytes(b"opened for reading\n")
    inode = os.stat(source).st_ino
    done = _sh(f'{_VALIDATE} /dev/fd/3 3< "$3"', source)
    assert done.returncode == 2
    assert done.stderr.decode().startswith("failed to write /dev/fd/3: ")
    assert source.read_bytes() == b"opened for reading\n"
    assert os.stat(source).st_ino == inode
    assert [p.name for p in tmp_path.iterdir()] == ["input.txt"]


@_needs_proc_fd
def test_cli_proc_self_fd_1_appended_keeps_the_earlier_line(tmp_path: Path, report: bytes) -> None:
    log = tmp_path / "run.log"
    log.write_bytes(b"earlier line\n")
    inode = os.stat(log).st_ino
    _assert_ok(_sh(f'{_VALIDATE} /proc/self/fd/1 >> "$3"', log))
    assert log.read_bytes() == b"earlier line\n" + report
    assert os.stat(log).st_ino == inode
    assert [p.name for p in tmp_path.iterdir()] == ["run.log"]


# --- the helper, in process ---------------------------------------------------


def test_own_descriptor_is_written_at_its_position_and_keeps_what_is_there(tmp_path: Path) -> None:
    out = tmp_path / "held.txt"
    out.write_bytes(b"earlier line\n")
    inode = os.stat(out).st_ino
    with open(out, "ab") as held:
        atomic_write_text(f"/dev/fd/{held.fileno()}", "first ü\n")
        held.write(b"then the owner\n")
        held.flush()
        atomic_write_text(f"/dev/fd/{held.fileno()}", "ü", encoding="latin-1")
        os.fstat(held.fileno())  # the helper closed its duplicate, not ours
    assert out.read_bytes() == b"earlier line\n" + "first ü\n".encode() + b"then the owner\n\xfc"
    assert os.stat(out).st_ino == inode
    assert [p.name for p in tmp_path.iterdir()] == ["held.txt"]


@_needs_proc_fd
def test_another_processes_descriptor_is_appended_to_not_truncated(tmp_path: Path) -> None:
    log = tmp_path / "child.log"
    log.write_bytes(b"earlier line\n")
    inode = os.stat(log).st_ino
    with open(log, "ab") as handle:
        child = subprocess.Popen(
            [sys.executable, "-c", "import sys; sys.stdin.read()"],
            stdin=subprocess.PIPE,
            stdout=handle,
        )
    try:
        alias = f"/proc/{child.pid}/fd/1"
        assert _descriptor_alias(alias) == alias
        assert _own_descriptor(alias) is None
        atomic_write_text(alias, "from outside\n")
    finally:
        child.communicate(timeout=_TIMEOUT_S)
    assert log.read_bytes() == b"earlier line\nfrom outside\n"
    assert os.stat(log).st_ino == inode
    assert [p.name for p in tmp_path.iterdir()] == ["child.log"]


@pytest.mark.parametrize(
    ("path", "descriptor"),
    [
        ("/dev/stdin", 0),
        ("/dev/stdout", 1),
        ("/dev/stderr", 2),
        ("/dev/fd/0", 0),
        ("/dev/fd/3", 3),
        ("/dev/fd/123", 123),
        ("/dev//fd/../fd/3", 3),
        ("/proc/self/fd/1", 1),
    ],
)
def test_alias_spellings_name_our_own_descriptor(path: str, descriptor: int) -> None:
    alias = _descriptor_alias(path)
    assert alias is not None
    assert _own_descriptor(alias) == descriptor


def test_proc_pid_fd_is_ours_only_for_our_pid() -> None:
    ours = f"/proc/{os.getpid()}/fd/4"
    theirs = f"/proc/{os.getpid() + 1}/fd/4"
    assert _own_descriptor(ours) == 4
    assert _own_descriptor(theirs) is None
    # Both are still aliases: neither may take the temp-file-plus-rename path.
    assert _descriptor_alias(theirs) == theirs
    found = _descriptor_alias(ours)
    assert found is not None
    assert _own_descriptor(found) == 4


@pytest.mark.parametrize(
    "path",
    [
        "/dev/null",
        "/dev/fd",
        "/dev/fd/",
        "/dev/fd/x",
        "/dev/fd/03",
        "/dev/fd/3/more",
        "/dev/fd/12345678901",
        "/dev/stdout.txt",
        "/tmp/dev/stdout",
        "/proc/self/fd",
        "/proc/self/fdinfo/1",
        "/proc/self/maps",
        "/proc/cpuinfo",
        "dev/stdout",
        "stdout",
        "",
        "has\x00nul",
    ],
)
def test_other_paths_are_not_aliases(
    path: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)  # the relative spellings must not resolve into /dev
    assert _descriptor_alias(path) is None


def test_alias_is_found_through_a_chain_of_user_symlinks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "sub").mkdir()
    first = tmp_path / "sub" / "first"
    first.symlink_to("/dev/fd/3")
    second = tmp_path / "second"
    second.symlink_to("sub/first")  # relative: resolved against the link's own directory
    for link in (first, second):
        alias = _descriptor_alias(link)
        assert alias is not None
        assert _own_descriptor(alias) == 3
    monkeypatch.chdir(tmp_path)
    alias = _descriptor_alias("second")
    assert alias is not None
    assert _own_descriptor(alias) == 3


def test_alias_is_found_through_a_symlinked_directory(tmp_path: Path) -> None:
    # On Linux /dev/fd is itself such a link, to /proc/self/fd.
    fds = tmp_path / "fds"
    fds.symlink_to("/dev/fd")
    alias = _descriptor_alias(fds / "3")
    assert alias is not None
    assert _own_descriptor(alias) == 3


def test_ordinary_files_links_and_loops_are_not_aliases(tmp_path: Path) -> None:
    regular = tmp_path / "stdout"
    regular.write_text("x")
    link = tmp_path / "link"
    link.symlink_to(regular)
    dangling = tmp_path / "dangling"
    dangling.symlink_to(tmp_path / "missing")
    loop_a, loop_b = tmp_path / "a", tmp_path / "b"
    loop_a.symlink_to(loop_b)
    loop_b.symlink_to(loop_a)
    for path in (regular, link, dangling, tmp_path / "missing", loop_a, tmp_path):
        assert _descriptor_alias(path) is None


# --- control: green against the unfixed helper ---------------------------------


def test_control_a_regular_file_named_stdout_is_still_replaced_by_rename(tmp_path: Path) -> None:
    target = tmp_path / "stdout"
    target.write_text("old\n")
    inode = os.stat(target).st_ino
    with open(target) as held:  # keeps the old inode number from being reused
        atomic_write_text(target, "new\n")
        assert os.stat(target).st_ino != inode
        assert held.read() == "old\n"
    assert target.read_text() == "new\n"
    assert [p.name for p in tmp_path.iterdir()] == ["stdout"]
