"""Queries-JSONL collecting-mode lint (#37).

``chunking_lab.queries.load_queries`` raises ``ValueError`` on the first
malformed line, missing field, non-string value, duplicate ``id``, or
empty file. An operator who extends the pinned 12-query set with their
own retrieval cases sees one error per ``load_queries`` invocation: fix,
retry, fix, retry.

``validate_queries(path, corpus_dir=None)`` walks the same file in
*collecting* mode and returns every finding in one pass. Same shape as
``eval_harness.dataset.validate_dataset`` (llm-eval-harness#56/#57),
``prompt_regression.validate.validate_snapshots`` (prompt-regression-suite#49/#50),
and ``emb_shootout.validate.validate_corpus`` (embedding-model-shootout#45/#46).

A frozen ``ValidationReport`` carries the result: ``n_rows``,
``n_valid``, a tuple of ``ValidationFinding`` records (each
``(line_no, reason, code)``), and an ``ok`` property that is true iff
the file produced at least one valid row AND zero findings.

When ``corpus_dir`` is provided, each row's ``expected_doc`` is checked
for membership in the *loaded* corpus — the set of ``*.md`` files
``load_corpus`` enumerates, keyed by basename — not merely for existence
on disk. This is the cross-file invariant that catches typo'd doc
references that silently invalidate recall metrics (the run completes,
the number becomes meaningless): a non-``.md`` file, a directory named
``*.md``, or a case-mismatched name resolves on disk but is never a
loaded ``Document.filename``, so recall for that query is permanently 0.

Finding codes (1-indexed line numbers; blank lines silently skipped to
match ``load_queries``):

- ``malformed_json``           — ``json.loads`` raised: a syntax error, a
                                 value nested too deeply to parse, or an
                                 integer past the 4300-digit limit (#244).
- ``not_an_object``            — parsed JSON not a dict (e.g., bare string).
- ``missing_id`` /
  ``missing_question`` /
  ``missing_expected_doc`` /
  ``missing_expected_snippet`` — required field absent.
- ``non_string_<field>``       — field present but not a string (one per
                                 required field).
- ``empty_<field>``            — field present, string, empty *or
                                 whitespace-only* (one per required field;
                                 #92 — a blank field corrupts metrics the same
                                 way an empty one does).
- ``invisible_char_<field>``   — a character that renders as nothing and
                                 that ``str.strip()`` leaves in place: a
                                 Unicode format (Cf) character such as
                                 U+200B or U+FEFF (#162), a control (Cc)
                                 character that is not whitespace (#171),
                                 or any other default-ignorable code point
                                 such as U+FE0F (#344). In one of the three
                                 matched fields ``id`` / ``expected_doc`` /
                                 ``expected_snippet``.
- ``edge_whitespace_<field>``  — whitespace (any ``str.isspace()`` character)
                                 at the start or end of ``id`` or
                                 ``expected_doc``, which are compared for
                                 equality as written (#348). Not reported for
                                 ``expected_snippet`` or ``question``.
- ``unencodable_char_<field>`` — a lone surrogate, which has no UTF-8
                                 encoding, in any of the four fields (#216).
- ``duplicate_id``           — same ``id`` seen at multiple lines.
- ``expected_doc_not_found``   — *only when corpus_dir is provided* —
                                 ``expected_doc`` is not a loaded corpus
                                 document (a ``*.md`` file matched by name).
- ``expected_snippet_not_in_doc`` — *only when corpus_dir is provided* —
                                 ``expected_snippet`` is not a substring of
                                 that document's text, so snippet-hit can
                                 never credit it (#255).
- ``empty``                    — file contained zero rows; reported once
                                 with ``line_no=0``.

A missing ``path`` raises ``FileNotFoundError`` so the CLI surfaces it as
exit 2. A missing ``corpus_dir`` (when supplied but doesn't exist) does
the same — same convention as the sister-repo validators. A corpus
document that cannot be read, or is not valid UTF-8, raises an ``OSError``
whose ``filename`` is that document, so the CLI names it rather than the
queries file (#258). Every enumerated document is read, whether or not a row
names it, so the validator refuses the corpora ``load_corpus`` refuses (#268).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from chunking_lab._fields import require_non_negative_int
from chunking_lab.corpus import read_corpus_text
from chunking_lab.io_utils import (
    atomic_write_text,
    display_path,
    read_utf8_text,
    standing_in_for_a_missing_stderr,
)
from chunking_lab.queries import (
    EXACT_MATCH_FIELDS,
    JSON_ROW_ERRORS,
    MATCHED_FIELDS,
    edge_whitespace_reason,
    invisible_char_reason,
    iter_query_lines,
    json_row_error_reason,
    unencodable_char_reason,
)

REQUIRED_FIELDS: tuple[str, ...] = ("id", "question", "expected_doc", "expected_snippet")


class _CorpusDocumentReadError(OSError):
    """A corpus document a row names could not be read or decoded (#258).

    ``main`` reports every other ``OSError`` / ``UnicodeDecodeError`` as a
    failure to read the queries file, which was true until #255 made the
    corpus check open each ``expected_doc``. A ``UnicodeDecodeError`` carries
    no filename at all, so without this the operator was told the (valid)
    queries file was not UTF-8 and never learned which document was.
    """


@dataclass(frozen=True)
class ValidationFinding:
    """One row-level issue surfaced by ``validate_queries``.

    Mirrors the harness / emb-shootout shape so JSON consumers can route
    on ``code`` without parsing prose.
    """

    line_no: int
    reason: str
    code: str

    def __post_init__(self) -> None:
        # #180: same construction-boundary rule as `Chunk` and `RetrievalRun`.
        # `line_no` is interpolated into operator-facing findings and into the
        # JSON report; `True` renders as a finding on "line True".
        require_non_negative_int("line_no", self.line_no)

    def to_dict(self) -> dict[str, Any]:
        return {"line_no": self.line_no, "reason": self.reason, "code": self.code}


@dataclass(frozen=True)
class ValidationReport:
    """Result of walking a queries JSONL in collecting mode.

    ``ok`` is true iff the file contained at least one valid row AND
    there are zero findings. An empty file is a finding shape
    (``empty`` code, ``line_no=0``) — same convention as the sister
    validators.
    """

    path: str
    n_rows: int
    n_valid: int
    findings: tuple[ValidationFinding, ...]

    def __post_init__(self) -> None:
        # #180. `ok` reads `self.n_valid > 0`, and `True > 0` is True -- so a
        # bool `n_valid` reports a *valid* file off a count that was never a
        # count, which is the silent direction.
        require_non_negative_int("n_rows", self.n_rows)
        require_non_negative_int("n_valid", self.n_valid)

    @property
    def ok(self) -> bool:
        return not self.findings and self.n_valid > 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "ok": self.ok,
            "n_rows": self.n_rows,
            "n_valid": self.n_valid,
            "findings": [f.to_dict() for f in self.findings],
        }


def validate_queries(
    path: str | Path,
    corpus_dir: str | Path | None = None,
) -> ValidationReport:
    """Walk a queries JSONL in collecting mode; see module docstring."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)

    corpus_root: Path | None = None
    corpus_docs: set[str] | None = None
    corpus_texts: dict[str, str] = {}
    if corpus_dir is not None:
        corpus_root = Path(corpus_dir)
        if not corpus_root.exists():
            raise FileNotFoundError(corpus_root)
        # Mirror load_corpus's enumeration EXACTLY — `base.glob("*.md")` keyed by
        # `path.name`, files only — instead of a raw `.exists()` on
        # `corpus_root / expected_doc`. `.exists()` accepts anything on disk under
        # the corpus dir that is never a loaded `Document.filename`: a non-`.md`
        # file (recall silently 0.0 for that query), a directory named `*.md`
        # (load_corpus then crashes on read), or a case-mismatched name on a
        # case-insensitive FS. Comparing against the real document set closes all
        # three — exactly the "typo'd doc reference that invalidates recall" this
        # check exists to catch (#98).
        corpus_docs = {p.name for p in corpus_root.glob("*.md") if p.is_file()}
        # And mirror its refusal (#214): `load_corpus` raises on a corpus with no
        # documents -- a file passed as the directory, an empty directory, one
        # holding no `*.md` -- while this went on to report every row as
        # `expected_doc_not_found` at exit 1, the first one telling the operator
        # that `01_hnsw.md` is not a corpus document under `.../01_hnsw.md`. It is
        # an I/O-shaped error (exit 2), and the loader already says so.
        if not corpus_docs:
            raise FileNotFoundError(f"no markdown documents in: {corpus_root}")
        # Read every document now, as `load_corpus` does (#268). The snippet
        # check below used to read a document on its first reference, so one
        # that no valid row names -- not valid UTF-8, or unreadable -- was never
        # opened: the run validated `ok` at exit 0 and `load_corpus` then raised
        # on that same directory. Sorted so the first bad document reported is
        # the one `load_corpus` would raise on, by the same reader, so the bad
        # byte's offset and line match it (#298).
        for name in sorted(corpus_docs):
            doc_path = corpus_root / name
            try:
                corpus_texts[name] = read_corpus_text(doc_path)
            except UnicodeDecodeError as e:
                raise _CorpusDocumentReadError(None, f"not valid UTF-8: {e}", str(doc_path)) from e
            except OSError as e:
                raise _CorpusDocumentReadError(e.errno, e.strerror or str(e), str(doc_path)) from e

    findings: list[ValidationFinding] = []
    seen_ids: dict[str, int] = {}
    n_rows = 0
    n_valid = 0

    # utf-8-sig strips a leading BOM, matching load_queries for parity (#93):
    # otherwise a BOM-prefixed file reports a spurious malformed_json finding on
    # line 1 (`.strip()` does not remove U+FEFF).
    # Decoded whole by the reader `load_queries` uses, so a bad byte is
    # reported at its real offset and line (#273).
    with iter_query_lines(read_utf8_text(path)) as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            n_rows += 1
            try:
                obj = json.loads(stripped)
            except JSON_ROW_ERRORS as e:
                findings.append(
                    ValidationFinding(
                        line_no=line_no,
                        reason=(
                            f"invalid JSON: {e.msg}"
                            if isinstance(e, json.JSONDecodeError)
                            else f"invalid JSON: {json_row_error_reason(e)}"
                        ),
                        code="malformed_json",
                    )
                )
                continue
            if not isinstance(obj, dict):
                findings.append(
                    ValidationFinding(
                        line_no=line_no,
                        reason=(
                            f"row must be a JSON object with {list(REQUIRED_FIELDS)} fields, "
                            f"got {type(obj).__name__}"
                        ),
                        code="not_an_object",
                    )
                )
                continue

            row_findings = _validate_row(obj, line_no)
            findings.extend(row_findings)

            # The duplicate-id check is independent of the other field checks:
            # a duplicate id is a real, separate finding even when the row also
            # has (say) an empty question, and collecting mode must surface every
            # finding in one pass. Run it whenever the id field is itself valid
            # (present, string, non-empty) — a missing/empty/non-string id is
            # already reported by `_validate_row`, so guarding here avoids a
            # KeyError and avoids registering a junk `seen_ids` entry. A valid id
            # is recorded even when the row has other errors, so a later row
            # reusing it is still flagged.
            # `id_value.strip() != ""`, not `id_value != ""`: a whitespace-only
            # id (`"  "`) is already reported as `empty_id` by `_validate_row`
            # (`value.strip() == ""`, the #92 rule), so it is NOT a valid,
            # registrable id. The old literal-empty guard let it through, which
            # both registered a junk `seen_ids` entry (the exact thing the
            # comment above says it avoids) and emitted a spurious `duplicate_id`
            # finding on a repeat -- flagging as "duplicate" a value already
            # flagged as "empty". Stripping keeps the duplicate check in lockstep
            # with `_validate_row`'s emptiness check (#102).
            row_has_duplicate = False
            id_value = obj.get("id")
            if isinstance(id_value, str) and id_value.strip() != "":
                if id_value in seen_ids:
                    row_has_duplicate = True
                    findings.append(
                        ValidationFinding(
                            line_no=line_no,
                            reason=(
                                f"duplicate id {id_value!r}; first seen at line "
                                f"{seen_ids[id_value]}; query id must be unique within a file"
                            ),
                            code="duplicate_id",
                        )
                    )
                else:
                    seen_ids[id_value] = line_no

            # Only a fully clean row proceeds to the corpus check and n_valid.
            if row_findings or row_has_duplicate:
                continue

            if corpus_docs is not None:
                expected_doc = obj["expected_doc"]
                if expected_doc not in corpus_docs:
                    findings.append(
                        ValidationFinding(
                            line_no=line_no,
                            reason=(
                                f"expected_doc {expected_doc!r} is not a loaded corpus "
                                f"document (*.md file) under {corpus_root}"
                            ),
                            code="expected_doc_not_found",
                        )
                    )
                    # The row is well-formed JSONL-wise but invalid against
                    # the corpus; don't count toward n_valid so the operator
                    # sees a non-zero finding total without ambiguity.
                    continue
                # The row's other cross-file reference (#255). snippet-hit is a
                # substring test on chunk text and a chunk is a slice of its
                # document, so a snippet the document does not contain can
                # never hit from it: a typo'd `ef_constuction` validated clean
                # and pinned that query's snippet-hit at 0 -- the silent
                # invalidation the doc check above exists to catch, on the
                # other metric. Every document was read above, as `load_corpus`
                # reads it (#268).
                if obj["expected_snippet"] not in corpus_texts[expected_doc]:
                    findings.append(
                        ValidationFinding(
                            line_no=line_no,
                            reason=(
                                f"expected_snippet {obj['expected_snippet']!r} does not occur "
                                f"in {expected_doc!r}, so snippet-hit can never credit it"
                            ),
                            code="expected_snippet_not_in_doc",
                        )
                    )
                    continue

            n_valid += 1

    if n_rows == 0 and not findings:
        findings.append(
            ValidationFinding(
                line_no=0,
                reason=f"queries file {path} contains no rows",
                code="empty",
            )
        )

    return ValidationReport(
        path=str(path),
        n_rows=n_rows,
        n_valid=n_valid,
        findings=tuple(findings),
    )


def _validate_row(obj: dict[str, Any], line_no: int) -> list[ValidationFinding]:
    """Schema checks for the four required fields, collected per row.

    Multiple independent problems on the same row (e.g., missing ``id``
    AND empty ``question``) surface together so the operator sees them
    in one pass.
    """
    findings: list[ValidationFinding] = []
    for field in REQUIRED_FIELDS:
        if field not in obj:
            findings.append(
                ValidationFinding(
                    line_no=line_no,
                    reason=f"missing required field {field!r}",
                    code=f"missing_{field}",
                )
            )
            continue
        value = obj[field]
        if not isinstance(value, str):
            findings.append(
                ValidationFinding(
                    line_no=line_no,
                    reason=(f"field {field!r} must be a string, got {type(value).__name__}"),
                    code=f"non_string_{field}",
                )
            )
            continue
        if value.strip() == "":
            # `value.strip()`, not `value == ""`: a whitespace-only field is as
            # corrupting as an empty one (an `expected_snippet` of "   " matches
            # any chunk with three consecutive spaces → trivial snippet-hit@k),
            # so it is flagged under the same `empty_<field>` code. Keeps the
            # linter in lockstep with `Query.__post_init__` / `_require_str`,
            # which reject both (chunking-strategies-lab #92, completing #72).
            findings.append(
                ValidationFinding(
                    line_no=line_no,
                    reason=f"field {field!r} must not be empty or whitespace-only",
                    code=f"empty_{field}",
                )
            )
            continue
        # `value.strip()` above is only an emptiness test: it catches a value
        # made of nothing but whitespace, and a value with whitespace at one
        # end and something else beside it passes it unchanged. `id` and
        # `expected_doc` are compared for equality as written, so that padded
        # value never matches: one trailing space on every `expected_doc`
        # validated clean and published recall 0.000 (#348). No `continue`:
        # the same value can also carry an invisible character.
        if field in EXACT_MATCH_FIELDS:
            padded = edge_whitespace_reason(f"field {field!r}", value)
            if padded is not None:
                findings.append(
                    ValidationFinding(
                        line_no=line_no,
                        reason=padded,
                        code=f"edge_whitespace_{field}",
                    )
                )
        # Neither rule above sees the Unicode *format* (Cf) characters that
        # `str.isspace()` deliberately excludes -- U+200B, U+FEFF, U+2060,
        # U+00AD. They are invisible in an editor and silently turn a
        # published recall@k or snippet-hit@k into 0.000 (#162). So do the
        # non-whitespace controls (#171) and the default-ignorable characters
        # outside both categories, such as U+FE0F (#344). Reported here
        # as well as raised by `Query.__post_init__` so the linter stays in
        # lockstep with the loader, the same parity `empty_<field>` keeps.
        if field in MATCHED_FIELDS:
            reason = invisible_char_reason(f"field {field!r}", value)
            if reason is not None:
                findings.append(
                    ValidationFinding(
                        line_no=line_no,
                        reason=reason,
                        code=f"invisible_char_{field}",
                    )
                )
        # A lone surrogate, in every field (#216) -- the loader refuses it too.
        unencodable = unencodable_char_reason(f"field {field!r}", value)
        if unencodable is not None:
            findings.append(
                ValidationFinding(
                    line_no=line_no,
                    reason=unencodable,
                    code=f"unencodable_char_{field}",
                )
            )
    return findings


# ---------------------------------------------------------------------------
# CLI: python -m chunking_lab.validate
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m chunking_lab.validate",
        description=(
            "Lint a queries JSONL; report every malformed row in one pass. "
            "Exit 0 clean / 1 findings / 2 I/O error."
        ),
    )
    parser.add_argument("queries", help="Queries JSONL path (e.g. data/queries.jsonl).")
    parser.add_argument(
        "--corpus-dir",
        default=None,
        help=(
            "Optional corpus directory. When given, every row's expected_doc "
            "must be a loaded corpus document (*.md) here, reported as "
            "'expected_doc_not_found' otherwise, and its expected_snippet must "
            "occur in that document, reported as 'expected_snippet_not_in_doc' "
            "otherwise."
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit the report as JSON instead of the human-readable summary.",
    )
    parser.add_argument(
        "--out",
        default=None,
        help=(
            "Write the rendered output to this path instead of stdout. Parent dirs "
            "are auto-created via chunking_lab/io_utils.atomic_write_text. Parity "
            "with llm-eval-harness validate --out (#66). Findings still print to "
            "stderr in human-readable mode even when --out is set, so the operator's "
            "diagnostic channel is preserved."
        ),
    )
    return parser


def _point_at_devnull(stream: object) -> None:
    """Send what is left in *stream*'s buffer to the null device (#340).

    A write or flush that fails leaves the text in the stream's buffer, and the
    interpreter flushes `sys.stdout` and `sys.stderr` once more as it exits.
    That second attempt fails the same way, prints "Exception ignored ...
    BrokenPipeError" and replaces the exit status with 120, whatever `main`
    returned. Re-pointing the stream's descriptor at the null device, as the
    Python documentation's note on SIGPIPE does, lets the exit flush succeed,
    so the status `main` chose is the one the caller sees.

    Nothing is done for a stream with no descriptor of its own (an in-memory
    stand-in, a closed or detached stream), and nothing here raises.
    """
    with contextlib.suppress(OSError, ValueError, AttributeError):
        fd = stream.fileno()  # type: ignore[attr-defined]
        devnull = os.open(os.devnull, os.O_WRONLY)
        try:
            os.dup2(devnull, fd)
        finally:
            os.close(devnull)


def _write_report_to_stdout(rendered: str) -> str | None:
    """Write *rendered* to `sys.stdout` and flush it; the reason it failed, or `None` (#340).

    The flush is inside the guard because stdout is block-buffered when it is a
    pipe or a file: `write` only fills the buffer, and the failure (`EPIPE` when
    the reader has gone, `ENOSPC` on a full device, `EBADF`) is raised by the
    flush, which otherwise happens after `main` has returned.

    `sys.stdout` is `None` when descriptor 1 was closed before start-up (`>&-`);
    that is a destination that cannot be written, not a crash. `ValueError`
    covers a stream that has been closed or detached, and a stream encoding
    that cannot represent the text (`PYTHONIOENCODING=ascii`).
    """
    stream = sys.stdout
    if stream is None:
        return "stdout is closed"
    try:
        stream.write(rendered)
        stream.flush()
    except OSError as e:
        _point_at_devnull(stream)
        return str(e)
    except ValueError as e:
        return str(e)
    return None


def _write_error_line(message: str) -> None:
    """Write *message* to stderr without raising when stderr cannot be written (#340).

    The line reports a stdout that could not be written, and the two often fail
    together (`2>&1` into a pipe whose reader has gone, both closed by a
    supervisor). An exception here would turn the exit 2 the caller is about to
    return back into a traceback at exit 1, or into 120 at the exit flush, so a
    stderr that is `None`, closed or failing is skipped: the exit status still
    says the report was not written.
    """
    stream = sys.stderr
    if stream is None:
        return
    try:
        stream.write(message)
        stream.flush()
    except OSError:
        _point_at_devnull(stream)
    except ValueError:
        pass


# Around the whole of `main`, the argument parser included: with descriptor 2
# closed at start-up `sys.stderr` is `None`, and the first `sys.stderr.write`
# below was an `AttributeError` at exit 1 before the report was written (#346).
@standing_in_for_a_missing_stderr()
def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        report = validate_queries(args.queries, corpus_dir=args.corpus_dir)
    except FileNotFoundError as e:
        sys.stderr.write(f"file not found: {e}\n")
        return 2
    except _CorpusDocumentReadError as e:
        # Before the queries-file catches below, which would blame args.queries.
        sys.stderr.write(f"failed to read corpus document {e.filename}: {e.strerror}\n")
        return 2
    except OSError as e:
        sys.stderr.write(f"failed to read {args.queries}: {e}\n")
        return 2
    except UnicodeDecodeError as e:
        # `validate_queries` decodes the file whole before the first row
        # (`read_utf8_text`, #273), outside the per-row json.loads try.
        # A non-UTF-8 byte raises UnicodeDecodeError — a ValueError subclass, NOT
        # an OSError — which the narrow catches above miss, so it escaped as a
        # raw traceback at exit 1, breaking the documented "0 clean / 1 findings /
        # 2 I/O error" contract. A whole-file decode failure is an I/O error
        # (exit 2), not a per-row malformed_json finding; the message carries the
        # byte's file offset and line. Sibling of the
        # llm-eval-harness validate/run non-UTF-8 fix and prs/ems snapshot reads.
        sys.stderr.write(f"failed to read {args.queries}: not valid UTF-8: {e}\n")
        return 2

    if args.as_json:
        rendered = json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n"
    else:
        # Findings go to stderr regardless of --out so the operator's diagnostic
        # channel is preserved even when stdout is captured to a file. Parity
        # with llm-eval-harness validate (#66) and the sibling --out subcommands.
        for finding in report.findings:
            line_label = f"line {finding.line_no}" if finding.line_no else "file"
            sys.stderr.write(f"{line_label} [{finding.code}]: {finding.reason}\n")
        status = "ok" if report.ok else "fail"
        # `display_path`, not the raw argv string: this line goes to stdout or
        # into the `--out` report, and both encode strictly, so a non-UTF-8 byte
        # in the path made a clean file exit 1 with a traceback (#322).
        rendered = (
            f"{status}: {display_path(args.queries)} rows={report.n_rows} valid={report.n_valid} "
            f"findings={len(report.findings)}\n"
        )
    if args.out:
        # The output path is operator input too: an unwritable `--out` (a read-only
        # filesystem, a permission-denied dir, or a path component that is a file)
        # makes `atomic_write_text` raise OSError, which without this guard escaped
        # as a raw traceback at exit 1 — colliding with the "findings" code and
        # breaking the documented "0 clean / 1 findings / 2 I/O error" contract.
        # A whole-file write failure is an I/O error (exit 2), the output-write
        # sibling of the #125 input-read guard on this same script.
        try:
            atomic_write_text(args.out, rendered)
        except OSError as e:
            sys.stderr.write(f"failed to write {args.out}: {e}\n")
            return 2
    else:
        # The same contract for the default destination (#340): this was a bare
        # `sys.stdout.write`, so a clean file exited 1 with a traceback under
        # `>&-` and 120 when the reader of a pipe had gone, where
        # `--out /dev/stdout` exits 2 with one line.
        failure = _write_report_to_stdout(rendered)
        if failure is not None:
            _write_error_line(f"failed to write the report to stdout: {failure}\n")
            return 2
    return 0 if report.ok else 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
