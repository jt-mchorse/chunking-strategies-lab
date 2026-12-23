"""Atomic on-disk write helper, the whole-file UTF-8 read, and the copy a frozen record needs.

`scripts/run_matrix.py` writes per-strategy `RetrievalRun` JSON
(canonical fixtures committed to `results/`) plus a markdown summary
that `tests/test_summary_snapshot.py` locks. `Path.write_text` is not
atomic: SIGINT/SIGTERM/disk-full/OOM between the implicit
`open(..., "w")` truncate and `close()` flush leaves the destination
zero-length or partial. The downside on the canonical-fixture write
path is particularly nasty: a half-written `canonical__*.json` either
fails the snapshot test loudly (good — but obscures the underlying
crash) or, worse, gets committed and silently changes the published
numbers.

Pattern mirrors the portfolio siblings:
- `rag_kit/io_utils.atomic_write_text` (rag-production-kit#44/#45)
- `eval_harness/io_utils.atomic_write_text` (llm-eval-harness#51, D-015)
- `emb_shootout/io_utils.atomic_write_text` (embedding-model-shootout#37, D-009)
- `prompt_regression/io.atomic_write_text` (prompt-regression-suite#40)
- `async_pipelines/io_utils.atomic_write_text` (python-async-llm-pipelines#36, D-011)
"""

from __future__ import annotations

import codecs
import contextlib
import errno
import io
import os
import re
import secrets
import stat
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

# Cap the target basename's contribution to the temp filename. The temp name is
# `.<base>.<random>.tmp`; the affixes add ~13-20 bytes, so prepending a full
# basename that is itself near NAME_MAX (255 on ext4/APFS) overflows the limit
# and the write fails with `OSError: [Errno 63] File name too long` — even though
# a plain `Path.write_text` of that same target succeeds (sibling of
# rag-production-kit#128 and mcp-server-cookbook#96). The base in the temp name
# is cosmetic (`ls`-ability); uniqueness comes from the random component
# `_open_temp` adds, so truncating it is safe. Budget is in BYTES (NAME_MAX is a byte
# limit) and we trim on a char boundary so multibyte names are never split
# mid-codepoint.
_MAX_TEMP_BASE_BYTES = 200


def _name_bytes(base: str) -> int:
    """Length of *base* in the bytes the filesystem actually sees.

    `os.fsencode`, not `base.encode("utf-8")` (#178). Both halves of the
    comment above are true and the old implementation still counted the wrong
    bytes: NAME_MAX limits the bytes handed to the kernel, which is
    `os.fsencode` — `sys.getfilesystemencoding()` together with
    `sys.getfilesystemencodeerrors()`, i.e. `surrogateescape` on POSIX.

    That handler is why the distinction bites rather than being pedantry. A
    path byte that is not valid UTF-8 arrives in Python as a lone surrogate in
    `U+DC80..U+DCFF`, and strict `str.encode("utf-8")` refuses to encode it —
    so `_cap_base_for_temp` used to raise `UnicodeEncodeError` on a destination
    the OS can name, *before* reaching the length question. `sys.argv` decodes
    with the same handler, so a shell `--out $'report\\xff.txt'` is enough.

    `UnicodeEncodeError` is a `ValueError`, so `validate`'s `except OSError`
    write guard missed it — and the cost of that miss is higher here than in
    the sibling repos. An uncaught exception exits the interpreter with code 1,
    and 1 is not "an error" in this CLI: it is *the corpus has findings*. The
    guard's own comment says it exists to stop a write failure "colliding with
    the 'findings' code and breaking the documented '0 clean / 1 findings /
    2 I/O error' contract" — which is precisely what a byte in the `--out`
    name did, handing a gating CI job a wrong content answer rather than a
    visible I/O failure.

    `os.fsencode` never raises: `surrogateescape` on POSIX, `surrogatepass` on
    Windows, so every `str` a `Path` can hold round-trips. For a name that is
    valid UTF-8 it returns exactly the old number, so the budget is unchanged
    for every name that worked before.
    """
    return len(os.fsencode(base))


def _cap_base_for_temp(base: str) -> str:
    if _name_bytes(base) <= _MAX_TEMP_BASE_BYTES:
        return base
    out = base
    while out and _name_bytes(out) > _MAX_TEMP_BASE_BYTES:
        out = out[:-1]
    return out


# Retries for a temp-name collision. Eight hex chars is 2**32 names per
# base, so a single collision is already vanishingly rare.
_TEMP_NAME_ATTEMPTS = 100


def _open_temp(target: Path) -> tuple[int, Path]:
    """Create `.<base>.<random>.tmp` beside *target*, honouring the umask.

    `tempfile.NamedTemporaryFile` / `mkstemp` always create **0600**, whatever
    the umask, and `os.replace` carries that mode onto the target, so every
    file this helper wrote was owner-only and an overwrite demoted an existing
    0644 file to 0600 -- which the `Path.write_text` it replaced never did
    (#212, portfolio-ops#81). Creating with `0o666` lets the *kernel* apply the
    umask. Reading the umask instead (`os.umask(0); os.umask(old)`) would set a
    process-wide umask of 0 for every other thread in between.
    """
    base = _cap_base_for_temp(target.name)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    for _ in range(_TEMP_NAME_ATTEMPTS):
        candidate = target.parent / f".{base}.{secrets.token_hex(4)}.tmp"
        try:
            return os.open(candidate, flags, 0o666), candidate
        except FileExistsError:
            continue
    raise FileExistsError(f"no usable temporary name beside {target}")


def _resolve_symlinked_target(target: Path) -> Path:
    """The file a write to *target* lands in: through a symlink, as `write_text` does (#248).

    `os.replace` renames onto the LINK, not the file it points at. So a
    symlinked `--out` became a regular file and the linked file kept its old
    contents, while the `Path.write_text` this helper replaced writes through
    the link. The mode copy in `atomic_write_text` already followed the link
    (`os.stat`), so the linked file's mode was copied onto a file that then
    replaced the link instead (sibling of python-async-llm-pipelines#157).

    Resolving here also places the temp file beside the RESOLVED file, which
    keeps the rename on one filesystem when the link points at a different
    one, and hands `_open_temp` the resolved basename to cap. A dangling link
    resolves to the path it names, and the write creates that file, as
    `write_text` would. With a link loop, non-strict `realpath` returns the
    path unresolved, and the mode copy's `os.stat` raises `OSError` (ELOOP),
    which the `--out` write-seam guard translates to exit 2. A plain path
    comes back unchanged.
    """
    if not target.is_symlink():
        return target
    return Path(os.path.realpath(target))


def _refuse_unwritable_target(target: Path) -> None:
    """Raise `PermissionError` if *target* exists and cannot be written (#328).

    `os.replace` swaps the directory ENTRY, so only the directory's write bit
    is checked and the target's own is never consulted: a `chmod 444` `--out`
    report or results file was silently rewritten. `Path.write_text`, the call
    this helper replaced, opens the file for writing and fails with `EACCES`.
    Raising the same error here, before the temp file exists, keeps that
    contract and leaves nothing behind; the `except OSError` write seams in
    `validate` and `scripts/run_matrix.py` turn it into exit 2, the documented
    I/O-error code. Port of prompt-regression-suite#318.

    `os.access` asks the kernel the same question the open would, so root
    (which `Path.write_text` lets through) still writes. The `os.stat` first
    keeps a missing target -- the create case -- out of the check, and lets a
    link loop raise its own `ELOOP` rather than a misleading `EACCES`. Like
    `Path.write_text`, this is a check at open time, not a lock: a `chmod`
    racing the write is not covered.
    """
    try:
        os.stat(target)
    except FileNotFoundError:
        return
    if not os.access(target, os.W_OK):
        raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(target))


def _is_special_file(target: Path) -> bool:
    """True if *target* exists and is neither a regular file nor a directory (#330).

    A character device (`/dev/null`), a FIFO or a socket. Temp-file-plus-rename
    is wrong for all of them: the temp file is created beside the target, so
    `--out /dev/null` failed with `EPERM` on `/dev/.null.<hex>.tmp`, and the
    rename swaps the directory entry, so a FIFO handed to `--out` became a
    regular file and the process reading the pipe waited forever.
    `Path.write_text`, the call this helper replaced, opens the node and writes
    through it. A missing target is the create case and answers False; any
    other `os.stat` failure (a link loop) also answers False, so the normal
    path raises it as before.
    """
    try:
        mode = os.stat(target).st_mode
    except OSError:
        return False
    return not stat.S_ISREG(mode) and not stat.S_ISDIR(mode)


# A path that names an OPEN DESCRIPTOR rather than a file: `/dev/stdout`,
# `/dev/fd/3`, `/proc/self/fd/1`, `/proc/<pid>/fd/1`. The number is capped at
# nine digits so `int()` of it always fits the C `int` that `os.dup` takes.
_DESCRIPTOR_ALIAS = re.compile(
    r"/dev/(?P<std>stdin|stdout|stderr)"
    r"|(?:/dev|/proc/(?P<pid>self|[0-9]+))/fd/(?P<fd>0|[1-9][0-9]{0,8})"
)
_STD_DESCRIPTORS = {"stdin": 0, "stdout": 1, "stderr": 2}

# Symlink hops `_descriptor_alias` follows before giving up, the kernel's own
# limit on Linux (`MAXSYMLINKS`); a link loop ends there and answers None.
_MAX_LINK_HOPS = 40


def _descriptor_alias(path: str | Path) -> str | None:
    """The descriptor alias *path* is or links to, e.g. `/dev/fd/1`, else None (#334).

    This has to be decided on the path AS GIVEN, one symlink hop at a time,
    because what the alias resolves to depends on the platform and on what the
    descriptor is, and none of the answers is the alias:

    - macOS, any descriptor: `realpath("/dev/stdout")` is `/dev/fd/1`, and
      `os.stat` of it reports the file BEHIND the descriptor. Redirected to a
      regular file it looked like one, and the temp file was attempted at
      `/dev/fd/.1.<hex>.tmp`: `--out /dev/stdout > report.txt` exited 2 while
      `--out /dev/stdout | cat` exited 0.
    - Linux, descriptor on a regular file: `/dev/stdout` links to
      `/proc/self/fd/1`, which links to the file itself, so `realpath` is the
      file's real path and the helper would rename a new file over it. The
      shell's descriptor is left on the orphaned inode, and with `>> log` every
      earlier line is gone from the path.
    - Linux, descriptor on a pipe: the last link reads `pipe:[N]`, a name that
      does not exist, so `realpath` is a missing path inside `/proc/<pid>/fd/`.

    Each hop is checked twice: as written, and with its directory part resolved
    (the last component is left alone), so `/dev/fd/3` on Linux, where `/dev/fd`
    is itself a link to `/proc/self/fd`, and a user's `out -> /dev/stdout` are
    both found. A path that is none of these (every ordinary file, a missing
    file, a link loop) answers None and takes the normal path unchanged.
    """
    try:
        current = os.path.abspath(path)
        for _ in range(_MAX_LINK_HOPS):
            parent, name = os.path.split(current)
            resolved = os.path.join(os.path.realpath(parent), name)
            for candidate in (current, resolved):
                if _DESCRIPTOR_ALIAS.fullmatch(candidate):
                    return candidate
            link = os.readlink(resolved)
            current = os.path.normpath(os.path.join(os.path.dirname(resolved), link))
    except (OSError, ValueError):
        # Not a link (`readlink` raises EINVAL), missing, or unusable as a path.
        pass
    return None


def _own_descriptor(alias: str) -> int | None:
    """The descriptor number, if *alias* names one of THIS process's descriptors.

    `/dev/stdout`, `/dev/fd/N`, `/proc/self/fd/N` and `/proc/<our pid>/fd/N` do;
    `/proc/<another pid>/fd/N` does not and answers None.
    """
    match = _DESCRIPTOR_ALIAS.fullmatch(alias)
    if match is None:
        return None
    if match["std"] is not None:
        return _STD_DESCRIPTORS[match["std"]]
    if match["pid"] in (None, "self", str(os.getpid())):
        return int(match["fd"])
    return None


def _flush_standard_streams() -> None:
    """Flush what this process has printed, before a write to one of its descriptors (#338).

    `print` goes to `sys.stdout`, which holds the text in a buffer whenever
    stdout is a pipe or a file and hands it to the descriptor when the buffer
    fills or the interpreter exits. `atomic_write_text("/dev/stdout", ...)`
    writes to a duplicate of descriptor 1 directly, so without this the text
    it wrote came out BEFORE the lines printed earlier: two printed lines and
    then a JSON payload reached `| cat` as the payload first.

    Both streams are flushed whichever own descriptor is the target, because
    the number does not say what it shares an open file with: `3>&1` makes
    `/dev/fd/3` the same pipe as stdout, and `2>&1` does the same for stderr.
    `sys.__stdout__` and `sys.__stderr__` are flushed as well, since a caller
    that swapped `sys.stdout` (`contextlib.redirect_stdout`) may have printed
    to the original before the swap.

    A stream that cannot be flushed is skipped, never raised: it is `None`
    when the descriptor was closed at start-up (`>&-`) or under `pythonw`,
    `flush` raises `ValueError` once the stream is closed or detached and
    `OSError` when its descriptor is gone or its reader has left, and a
    stand-in object need not have `flush` at all. None of those is a failure
    of the write the caller asked for, which is reported on its own terms.
    """
    seen: set[int] = set()
    for stream in (sys.stdout, sys.stderr, sys.__stdout__, sys.__stderr__):
        if stream is None or id(stream) in seen:
            continue
        seen.add(id(stream))
        with contextlib.suppress(OSError, ValueError, AttributeError):
            stream.flush()


def _open_descriptor_alias(path: str | Path, alias: str) -> int:
    """A new descriptor that writes where the one *alias* names writes (#334).

    One of this process's own descriptors is duplicated with `os.dup`, which
    shares the open file: the write lands at the descriptor's current position
    (the end, under `>>`) and moves that position, so whatever the shell writes
    next follows it. That is what opening `/dev/fd/N` does on macOS anyway; on
    Linux opening `/proc/self/fd/N` makes a SEPARATE open file at offset 0, and
    with the `O_TRUNC` of a plain `open(path, "w")` it would empty a `>> log`
    first. Duplicating gives one answer on both.

    Python's own buffered text for stdout and stderr is flushed before the
    duplicate is made (#338), so "the descriptor's current position" is after
    everything this process has already printed. See `_flush_standard_streams`.

    Another process's descriptor (`/proc/<pid>/fd/N`, Linux only) cannot be
    duplicated, so *path* is opened, without `O_CREAT` and without `O_TRUNC`,
    and with `O_APPEND` so the text follows what is already there.
    """
    own = _own_descriptor(alias)
    if own is not None:
        _flush_standard_streams()
        return os.dup(own)
    return os.open(path, os.O_WRONLY | os.O_APPEND | os.O_NOCTTY)


def atomic_write_text(path: str | Path, text: str, encoding: str = "utf-8") -> None:
    """Write *text* to *path* atomically.

    On success the destination contains exactly *text*. On any failure
    path (signal, disk-full, OOM during flush), the destination is
    either unchanged (overwrite case) or absent (new-file case) —
    never partial. Parent directories are created with `mkdir(parents=True,
    exist_ok=True)`. A symlinked destination is written THROUGH, as
    `Path.write_text` does (#248): see `_resolve_symlinked_target`. A
    read-only existing destination is refused with `PermissionError`, as
    `Path.write_text` refuses it, instead of being renamed over (#328): see
    `_refuse_unwritable_target`.

    An existing destination that is neither a regular file nor a directory
    (a character device such as `/dev/null`, a FIFO, a socket) is written
    straight through, as `Path.write_text` writes it, with no temp file and no
    rename (#330): atomicity has no meaning for a device or a pipe, and the
    rename would replace the node with a regular file. An `OSError` from that
    open or write propagates like any other. A directory destination is still
    refused by the rename.

    A destination that is an alias for an open descriptor (`/dev/stdout`,
    `/dev/stderr`, `/dev/fd/N`, `/proc/self/fd/N`, `/proc/<pid>/fd/N`, or a
    symlink to one) is written to that descriptor, with no temp file and no
    rename, whatever the descriptor is open on: a terminal, a pipe or a regular
    file (#334). See `_descriptor_alias` for why this is decided before the
    path is resolved. NOTHING IS TRUNCATED: with `--out /dev/stdout >> log` the
    earlier lines of `log` stay and *text* follows them, on macOS and on Linux.
    This is deliberately not what `Path.write_text("/dev/stdout")` does on
    Linux, where it re-opens the file with `O_TRUNC` and empties the log; a
    descriptor is a stream its owner positioned, and the "contains exactly
    *text*" promise above is about a file this helper was given by name. A
    descriptor that is closed or not open for writing raises `OSError`
    (`EBADF`). When the descriptor is one of this process's own, `sys.stdout`
    and `sys.stderr` are flushed first, so *text* follows what the process has
    already printed instead of overtaking it (#338).
    """
    alias = _descriptor_alias(path)
    if alias is not None:
        with os.fdopen(_open_descriptor_alias(path, alias), "w", encoding=encoding) as out:
            out.write(text)
        return
    target = _resolve_symlinked_target(Path(path))
    if _is_special_file(target):
        with open(target, "w", encoding=encoding) as out:
            out.write(text)
        return
    _refuse_unwritable_target(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        fd, tmp_path = _open_temp(target)
        with os.fdopen(fd, "w", encoding=encoding) as tmp:
            tmp.write(text)
            tmp.flush()
            os.fsync(tmp.fileno())
        # An overwrite keeps the existing file's mode, as `write_text` did:
        # without this the rename would swap a 0644 target for a temp created
        # at `0o666 & ~umask` (#212). A missing target is the new-file case.
        with contextlib.suppress(FileNotFoundError):
            os.chmod(tmp_path, stat.S_IMODE(os.stat(target).st_mode))
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            with contextlib.suppress(FileNotFoundError):
                tmp_path.unlink()


def read_utf8_text(path: Path) -> str:
    """The file decoded whole, a leading BOM dropped (#93, #95), as ``str``.

    Both queries readers (`load_queries`, `validate.validate_queries`) used to
    iterate a handle opened with ``encoding="utf-8-sig"``, which decodes in
    8 KiB pieces. A bad byte past the first piece raised a `UnicodeDecodeError`
    whose ``start`` counted from that piece and whose ``object`` was that piece:
    a bad byte at file offset 43364 on line 301 was reported as "position 2404",
    a different and valid byte, with no line (#273). The corpus reads
    (`corpus.read_corpus_text`) used ``read_text(encoding="utf-8-sig")``, which
    decodes whole but counts from the end of the BOM: a BOM-prefixed document
    reported its bad byte 3 too low, again at a different and valid byte, and
    again with no line (#298). Decoding the bytes whole gives the real offset;
    the error is re-raised with the file's bytes, that offset counted from the
    start of the file (BOM included), and the line it is on. Same type, so
    ``except UnicodeDecodeError`` / ``except ValueError`` callers are
    unaffected.

    Line endings are returned as they are in the file; a caller that wants the
    text-mode view translates them (`iter_query_lines`, `read_corpus_text`).
    """
    data = path.read_bytes()
    bom = len(codecs.BOM_UTF8) if data.startswith(codecs.BOM_UTF8) else 0
    try:
        return data[bom:].decode("utf-8")
    except UnicodeDecodeError as e:
        start = bom + e.start
        # Everything before the first bad byte decodes. Lines are counted the
        # way a text-mode handle splits them: \r\n, \r and \n.
        prefix = data[bom:start].decode("utf-8")
        line = prefix.replace("\r\n", "\n").replace("\r", "\n").count("\n") + 1
        raise UnicodeDecodeError(
            "utf-8", data, start, bom + e.end, f"{e.reason} (line {line})"
        ) from e


def display_path(path: str | os.PathLike[str]) -> str:
    """*path* as text that every UTF-8 writer can encode (#322).

    An operator path arrives through `sys.argv`, which decodes with
    `surrogateescape`: a byte that is not valid UTF-8 becomes a lone surrogate
    in `U+DC80..U+DCFF` (the #178 mechanism). `sys.stdout` encodes strictly
    unless the locale is C/POSIX or UTF-8 mode is on, and `atomic_write_text`
    always does, so echoing such a path raised `UnicodeEncodeError` -- not an
    `OSError`, so no guard caught it and a clean run exited 1, the "findings"
    code. `backslashreplace` is the handler `sys.stderr` already uses, so a path
    reads the same on both channels (`q\\udcff.jsonl`). Any other string is
    returned unchanged.
    """
    text = os.fspath(path)
    return text.encode("utf-8", "backslashreplace").decode("utf-8")


@contextlib.contextmanager
def backslashreplace_stdout() -> Iterator[None]:
    """Give `sys.stdout` the `backslashreplace` error handler for the block (#342).

    `display_path` makes one string safe for a UTF-8 writer. It cannot help when
    the stream itself is not UTF-8 (`PYTHONIOENCODING=ascii`, an ISO-8859-1
    locale): there a literal arrow or dash in a progress line, a non-ASCII path
    or the `--help` text raised `UnicodeEncodeError` and a clean run exited 1
    with a traceback after its first file was written. Switching the handler on
    the stream covers every line written to it, `argparse` output included, and
    is the handler `sys.stderr` always has, so a character reads the same on
    both channels (`\\u2192`). A stream that can encode the text writes it
    unchanged, so output on a UTF-8 stdout is the same as before.

    The stream's own handler is put back on exit, so an in-process caller's
    `sys.stdout` is left as it was. Nothing is done for a stdout that is `None`
    (descriptor 1 closed at start-up), has no `reconfigure` (an in-memory
    stand-in) or refuses it (closed or detached); the caller's own writes then
    behave as they did. Usable as a decorator.
    """
    stream = sys.stdout
    reconfigure = getattr(stream, "reconfigure", None)
    previous = getattr(stream, "errors", None)
    switched = False
    if callable(reconfigure) and isinstance(previous, str):
        # `reconfigure` flushes first, so OSError covers a stream that cannot
        # be flushed; ValueError a closed or detached one.
        with contextlib.suppress(OSError, ValueError):
            reconfigure(errors="backslashreplace")
            switched = True
    try:
        yield
    finally:
        if switched and callable(reconfigure):
            with contextlib.suppress(OSError, ValueError):
                reconfigure(errors=previous)


class _DiscardingStream(io.TextIOBase):
    """A text stream that accepts every write and keeps none of it."""

    def writable(self) -> bool:
        return True

    def write(self, s: str) -> int:
        return len(s)


@contextlib.contextmanager
def standing_in_for_a_missing_stderr() -> Iterator[None]:
    """Give the block a stderr to write to when the process has none (#346).

    Python sets `sys.stderr` to `None` when descriptor 2 is closed at start-up
    (`2>&-`, some cron wrappers and daemons). `sys.stderr.write(...)` then
    raises `AttributeError`, and `argparse`, which prints through
    `print(..., file=None)`, writes its usage text to stdout. Measured here:
    `python -m chunking_lab.validate BAD.jsonl --out FILE 2>&-` crashed on its
    first finding and never wrote FILE, a missing queries file and a bad
    `--ks` exited 1 where they exit 2, and a mistyped flag put the usage text
    on stdout. Handled around the whole of an entry point's `main`, so a
    stderr write added later is covered without anyone remembering to guard it.

    Two things are put in place for the block, and both are undone when it
    ends, so a program that calls `main([...])` in process finds `sys.stderr`
    and descriptor 2 as it left them:

    - `sys.stderr`, when it is `None`, is a stream that discards what it is
      given. With no stderr there is nowhere to deliver a diagnostic; stdout,
      the files written and the exit code are what they would have been.
    - Descriptor 2, when it is closed, is opened on the null device. The
      operating system hands out the lowest free number, so the next file
      opened was given descriptor 2: measured for every corpus document as it
      was read and for the temp file `atomic_write_text` creates behind
      `--out` and each results JSON. Anything writing to descriptor 2 by
      number (C code, `faulthandler`, a child process that inherits it) would
      have written into that file. It also makes `--out /dev/stderr` the
      discard it is under `2>/dev/null`. If the null device cannot be opened
      the block runs without it.

    A stderr that exists is left alone, whatever it is. So is a descriptor 2
    that is open, even when `sys.stderr` is `None`. Usable as a decorator.
    """
    occupied = _occupy_closed_descriptor_2()
    replaced = sys.stderr is None
    if replaced:
        sys.stderr = _DiscardingStream()
    try:
        yield
    finally:
        if replaced:
            sys.stderr = None
        if occupied is not None:
            _release_descriptor_2(occupied)


_STDERR_FD = 2


def _occupy_closed_descriptor_2() -> tuple[int, int] | None:
    """Open the null device on descriptor 2 if it is closed.

    Returns the `(st_dev, st_ino)` of what was opened, or `None` if
    descriptor 2 was already open or the null device could not be put there.
    """
    try:
        os.fstat(_STDERR_FD)
    except OSError as e:
        if e.errno != errno.EBADF:
            return None
    else:
        return None
    try:
        fd = os.open(os.devnull, os.O_WRONLY)
    except OSError:
        return None
    try:
        if fd != _STDERR_FD:
            # Descriptor 0 or 1 was closed as well and `os.open` returned that
            # one; `dup2` leaves the copy inheritable, as a stderr is.
            try:
                os.dup2(fd, _STDERR_FD)
            finally:
                os.close(fd)
        else:
            os.set_inheritable(_STDERR_FD, True)
        st = os.fstat(_STDERR_FD)
    except OSError:
        return None
    return (st.st_dev, st.st_ino)


def _release_descriptor_2(occupied: tuple[int, int]) -> None:
    """Close descriptor 2 again if it is still what `_occupy_closed_descriptor_2` opened.

    The block may have pointed descriptor 2 somewhere else in the meantime;
    that descriptor is not this function's to close.
    """
    try:
        st = os.fstat(_STDERR_FD)
    except OSError:
        return
    if (st.st_dev, st.st_ino) == occupied:
        with contextlib.suppress(OSError):
            os.close(_STDERR_FD)


def copy_json_value(value: Any) -> Any:
    """Copy a JSON value deeply over *containers*, leaving everything else alone.

    The copy a frozen record needs for a field whose **element type is not
    proved immutable** (#200).

    ``frozen=True`` prevents *rebinding* an attribute and says nothing about the
    object the attribute points at, so a ``dict`` field on a frozen record stays
    editable in place through any reference the caller still holds -- and
    nothing raises, because nothing is ever rebound.

    **Only `Chunk.metadata` needs this one**, and the reason the other three
    container fields on frozen records in this package do not is the whole
    decision (D-018). A shallow copy is complete exactly when the element type
    is proved immutable, and ``RetrievalRun`` *proves* it:
    ``_validate_metric_maps`` enforces non-bool finite numbers for
    ``recall_at_k`` / ``snippet_hit_at_k``, and ``_validate_notes`` enforces
    ``str`` for ``notes``. ``Chunk.metadata`` is ``dict[str, Any]`` with no
    validator at all, so ``Any`` proves nothing and ``dict(...)`` would leave
    every nested container the caller's.

    **Iterative, with an ``id()``-keyed memo, and that is not a style choice.**
    A recursive copy never terminates on a cyclic ``metadata`` and exhausts the
    stack on a deeply nested one -- and ``RecursionError`` is not a
    ``ValueError``. ``Chunk.__post_init__``'s own comment names that contract:
    the boundary raises "a field-named ``ValueError``" precisely so "a caller's
    ``except ValueError`` (the class ``check_chunk_input`` raises)" catches it.
    A recursive copy in the same method would hand that caller an exception
    class the comment argues against. ``rag-production-kit#227`` measured the
    same port going eight red against that repo's totality suite.

    A cycle is **preserved** rather than replaced with a marker: this is a
    copier, not a sanitizer, so the result is isomorphic to the input and any
    downstream serializer still sees exactly what it would have seen. The memo
    also preserves the input's *sharing* structure -- two keys pointing at one
    dict still point at one dict afterwards, a fresh one -- which keeps a
    DAG-shaped value linear rather than exponential.

    ``dict`` and ``list`` only. A mutable container nested inside a ``tuple``
    stays shared; rebuilding the tuple would lose a ``namedtuple``'s class,
    which is the measured reason ``llm-eval-harness``' D-027 drew the same line.
    Pinned by name in ``tests/test_frozen_record_container_aliasing.py`` so it
    reads as a decision rather than an oversight.
    """
    if not isinstance(value, (dict, list)):
        return value
    root: Any = {} if isinstance(value, dict) else []
    memo: dict[int, Any] = {id(value): root}
    # Every source container stays referenced while the walk runs, so CPython
    # cannot recycle an `id` out from under `memo`.
    keep: list[Any] = [value]
    stack: list[tuple[Any, Any]] = [(value, root)]
    while stack:
        src, dst = stack.pop()
        items = src.items() if isinstance(src, dict) else enumerate(src)
        for key, child in items:
            if isinstance(child, (dict, list)):
                copied = memo.get(id(child))
                if copied is None:
                    copied = {} if isinstance(child, dict) else []
                    memo[id(child)] = copied
                    keep.append(child)
                    stack.append((child, copied))
            else:
                copied = child
            if isinstance(dst, dict):
                dst[key] = copied
            else:
                dst.append(copied)
    return root
