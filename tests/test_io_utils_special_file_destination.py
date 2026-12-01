"""`atomic_write_text` writes through a device or a FIFO, as `Path.write_text` does (#330).

Temp-file-plus-rename is wrong for an existing destination that is not a
regular file. The temp file is created beside the target, so `--out /dev/null`
failed on `/dev/.null.<hex>.tmp` and `validate` exited 2. The rename swaps the
directory entry, so a FIFO handed to the helper became a regular file and the
process reading the pipe waited forever. The symlink fix (#248) and the
read-only fix (#328) each restored `write_text` behaviour for one kind of
existing target; this is the kind neither covered.

The FIFO arms use a daemon reader thread and a join timeout, so a regression
fails instead of hanging the suite. The last four tests are controls: they
are green against the unfixed helper and pin what must not change.
"""

from __future__ import annotations

import errno
import os
import stat
import sys
import threading
from pathlib import Path

import pytest

from chunking_lab.io_utils import atomic_write_text
from chunking_lab.validate import main as validate_main

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX device and FIFO nodes")

_QUERIES = Path(__file__).resolve().parent.parent / "data" / "queries.jsonl"
_needs_mkfifo = pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="os.mkfifo is missing")
_not_root = pytest.mark.skipif(
    hasattr(os, "geteuid") and os.geteuid() == 0,
    reason="root bypasses file permission bits, so a 0444 file stays writable",
)
_JOIN_TIMEOUT_S = 10.0


def _is_chr(path: str | Path) -> bool:
    return stat.S_ISCHR(os.stat(path).st_mode)


def _is_fifo(path: str | Path) -> bool:
    return stat.S_ISFIFO(os.lstat(path).st_mode)


def _start_reader(fifo: Path) -> tuple[threading.Thread, list[bytes]]:
    """Read *fifo* to EOF on a daemon thread; the bytes land in the list."""
    got: list[bytes] = []

    def read() -> None:
        with open(fifo, "rb") as handle:
            got.append(handle.read())

    thread = threading.Thread(target=read, daemon=True)
    thread.start()
    return thread, got


def test_dev_null_is_written_through() -> None:
    atomic_write_text("/dev/null", "discarded\n")
    assert _is_chr("/dev/null")


def test_symlink_to_dev_null_is_written_through(tmp_path: Path) -> None:
    link = tmp_path / "sink.txt"
    link.symlink_to("/dev/null")
    atomic_write_text(link, "discarded\n")
    assert link.is_symlink()
    assert _is_chr("/dev/null")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["sink.txt"]


@_needs_mkfifo
def test_fifo_reader_gets_the_bytes_and_the_fifo_survives(tmp_path: Path) -> None:
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)
    thread, got = _start_reader(fifo)
    atomic_write_text(fifo, "data ü\n")
    thread.join(_JOIN_TIMEOUT_S)
    assert not thread.is_alive(), "the reader never saw EOF: the FIFO was not written through"
    assert got == ["data ü\n".encode()]
    assert _is_fifo(fifo)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["pipe"]


@_needs_mkfifo
def test_fifo_write_honours_the_encoding(tmp_path: Path) -> None:
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)
    thread, got = _start_reader(fifo)
    atomic_write_text(fifo, "ü", encoding="latin-1")
    thread.join(_JOIN_TIMEOUT_S)
    assert not thread.is_alive()
    assert got == [b"\xfc"]
    assert _is_fifo(fifo)


@_needs_mkfifo
def test_fifo_behind_a_symlink_is_written_through(tmp_path: Path) -> None:
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)
    link = tmp_path / "out.txt"
    link.symlink_to(fifo)
    thread, got = _start_reader(fifo)
    atomic_write_text(link, "via link\n")
    thread.join(_JOIN_TIMEOUT_S)
    assert not thread.is_alive()
    assert got == [b"via link\n"]
    assert _is_fifo(fifo)
    assert link.is_symlink()


def test_validate_out_dev_null_exits_0(capsys: pytest.CaptureFixture[str]) -> None:
    rc = validate_main([str(_QUERIES), "--out", "/dev/null"])
    captured = capsys.readouterr()
    assert rc == 0
    assert captured.err == ""
    assert captured.out == ""
    assert _is_chr("/dev/null")


# --- controls: green against the unfixed helper ---------------------------


def test_control_regular_file_is_still_replaced_by_rename(tmp_path: Path) -> None:
    target = tmp_path / "report.txt"
    target.write_text("old\n")
    inode = os.stat(target).st_ino
    # Hold the old inode open so the filesystem cannot hand the same number to
    # the temp file, which would make the comparison below meaningless.
    with open(target) as held:
        atomic_write_text(target, "new\n")
        assert os.stat(target).st_ino != inode
        assert held.read() == "old\n"
    assert target.read_text() == "new\n"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["report.txt"]


@_not_root
def test_control_readonly_file_is_still_refused(tmp_path: Path) -> None:
    target = tmp_path / "frozen.txt"
    target.write_text("old\n")
    target.chmod(0o444)
    try:
        with pytest.raises(PermissionError) as excinfo:
            atomic_write_text(target, "new\n")
        assert excinfo.value.errno == errno.EACCES
        assert target.read_text() == "old\n"
    finally:
        target.chmod(0o644)


def test_control_directory_is_still_refused(tmp_path: Path) -> None:
    target = tmp_path / "a_directory"
    target.mkdir()
    with pytest.raises(IsADirectoryError):
        atomic_write_text(target, "new\n")
    assert target.is_dir()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a_directory"]


@_needs_mkfifo
@_not_root
def test_control_unwritable_fifo_is_still_refused_with_eacces(tmp_path: Path) -> None:
    # No reader is needed: the open fails on the permission check before it
    # could block waiting for one. Green before the fix too (the #328 check
    # raised the same error), so this pins that the write-through branch did
    # not change the answer for a node the caller may not write.
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo, 0o400)
    with pytest.raises(PermissionError) as excinfo:
        atomic_write_text(fifo, "refused\n")
    assert excinfo.value.errno == errno.EACCES
    assert excinfo.value.filename == str(fifo)
    assert _is_fifo(fifo)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["pipe"]
