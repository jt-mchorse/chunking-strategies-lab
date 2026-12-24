"""Loader for the pinned Q&A test set.

Each line of ``data/queries.jsonl`` is one query record:

    {
      "id": "q01",
      "question": "What parameter controls the candidate list size during HNSW build?",
      "expected_doc": "01_hnsw.md",
      "expected_snippet": "ef_construction"
    }

``expected_snippet`` is verbatim text from the expected document — the
retrieval matrix in issue #3 will check whether each strategy's
retrieved chunks contain the snippet, so strategies that fragment the
relevant passage fail this query.
"""

from __future__ import annotations

import io
import json
import unicodedata
from dataclasses import dataclass
from os import PathLike
from pathlib import Path

from chunking_lab.io_utils import read_utf8_text

_REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_QUERIES_PATH = _REPO_ROOT / "data" / "queries.jsonl"

#: Fields whose value is used to *match* or *key* a record, and so must contain
#: no invisible characters. `question` is deliberately absent: it is only ever
#: embedded, never compared, and directional marks (U+200E / U+200F) are
#: legitimate inside RTL question text.
MATCHED_FIELDS: tuple[str, ...] = ("id", "expected_doc", "expected_snippet")

#: The matched fields that are compared for *equality*, and so must not start or
#: end with whitespace (#348). `expected_doc` is compared with a document's file
#: name, and `id` is the key the duplicate check compares. `expected_snippet` is
#: deliberately absent: it is a substring test against chunk text, where a
#: leading or trailing space or newline is part of what is being looked for.
EXACT_MATCH_FIELDS: tuple[str, ...] = ("id", "expected_doc")

#: The Unicode versions whose ``DerivedCoreProperties.txt`` the table below was
#: extracted from. The property has the same 4174 members in every one of them,
#: which is why one table serves each interpreter this package runs on
#: (``unicodedata.unidata_version`` is 14.0.0 on Python 3.11, 15.0.0 on 3.12 and
#: 16.0.0 on 3.14). Adding a version here means re-running the extraction below
#: against that version's file and getting the same ranges.
DEFAULT_IGNORABLE_UNICODE_VERSIONS: tuple[str, ...] = (
    "14.0.0",
    "15.0.0",
    "15.1.0",
    "16.0.0",
    "17.0.0",
)

#: Unicode's ``Default_Ignorable_Code_Point`` property as inclusive
#: ``(first, last)`` ranges, ascending (#344). ``unicodedata`` does not expose
#: the property, so it is committed here rather than computed. Extracted, not
#: written from memory, from
#: ``https://www.unicode.org/Public/<version>/ucd/DerivedCoreProperties.txt``::
#:
#:     grep '; Default_Ignorable_Code_Point' DerivedCoreProperties.txt
#:
#: That prints 27 lines, one per run of code points sharing a general category;
#: runs that touch are merged here, which leaves 17 ranges.
DEFAULT_IGNORABLE_RANGES: tuple[tuple[int, int], ...] = (
    (0x00AD, 0x00AD),
    (0x034F, 0x034F),
    (0x061C, 0x061C),
    (0x115F, 0x1160),
    (0x17B4, 0x17B5),
    (0x180B, 0x180F),
    (0x200B, 0x200F),
    (0x202A, 0x202E),
    (0x2060, 0x206F),
    (0x3164, 0x3164),
    (0xFE00, 0xFE0F),
    (0xFEFF, 0xFEFF),
    (0xFFA0, 0xFFA0),
    (0xFFF0, 0xFFF8),
    (0x1BCA0, 0x1BCA3),
    (0x1D173, 0x1D17A),
    (0xE0000, 0xE0FFF),
)


def _is_default_ignorable(ch: str) -> bool:
    """True if *ch* has the ``Default_Ignorable_Code_Point`` property."""
    cp = ord(ch)
    return any(first <= cp <= last for first, last in DEFAULT_IGNORABLE_RANGES)


def _is_invisible(ch: str) -> bool:
    """True if *ch* is invisible when rendered AND survives ``str.strip()``.

    Three populations qualify. The first two are general categories (#162,
    #171); the third is a property that cuts across categories (#344).

    ``Cf`` (format) -- U+200B ZERO WIDTH SPACE, U+FEFF, U+2060 WORD JOINER,
    U+00AD SOFT HYPHEN, U+180E. These are what ``str.isspace()`` deliberately
    excludes, so they slipped past the emptiness guard (#162).

    ``Cc`` (control), **minus the ones Python calls whitespace**. The #162 rule
    excluded ``Cc`` wholesale on one stated reason: "a newline is ``Cc`` and is
    legitimate inside an ``expected_snippet`` that spans a line break". That is
    true, and it justifies excluding *newline* -- ``Cc`` has 65 members and the
    reason reaches at most the ten ``str.isspace()`` already recognises (tab,
    newline, vertical tab, form feed, carriage return, U+001C-U+001F, U+0085).
    The other 55 -- NUL, BEL, BACKSPACE, ESC, DELETE, and the C1 block
    U+0080-U+009F -- are invisible, survive ``.strip()``, and are not legitimate
    inside an id, a filename or a snippet. Measured on the same harness #162
    used (one golden query, a two-document corpus, ``FixedSizeStrategy``, k=3),
    changing nothing but one appended character::

        control (clean)     recall@3 1.000   snippet@3 1.000   validator CLEAN
        U+0000 NUL          recall@3 0.000   snippet@3 0.000   validator CLEAN
        U+0007 BEL          recall@3 0.000   snippet@3 0.000   validator CLEAN
        U+0008 BACKSPACE    recall@3 0.000   snippet@3 0.000   validator CLEAN
        U+001B ESC          recall@3 0.000   snippet@3 0.000   validator CLEAN
        U+007F DELETE       recall@3 0.000   snippet@3 0.000   validator CLEAN
        U+009B CSI          recall@3 0.000   snippet@3 0.000   validator CLEAN

    Byte-for-byte the failure #162 exists to prevent, reached through the
    sibling category. Partitioning ``Cc`` on ``str.isspace()`` rather than
    listing codepoints keeps the rule exactly as wide as its own justification:
    every character the newline argument covers stays legal, and nothing else
    does.

    Provenance, as with #162, is established rather than hypothetical. A NUL run
    inside a field is what a UTF-16 export read as UTF-8 leaves behind, and the
    C1 block is what a CP-1252 round trip produces -- the same spreadsheet-and-
    paste road that put a BOM at the start of this very file in #93.

    ``Default_Ignorable_Code_Point`` -- Unicode's own list of the code points
    that render as nothing, see `DEFAULT_IGNORABLE_RANGES`. It is not two
    general categories. 138 of its 4174 members are ``Cf`` and were already
    covered; the rest are the variation selectors, U+034F COMBINING GRAPHEME
    JOINER and the two Khmer inherent vowels (``Mn``), the four Hangul fillers
    (``Lo``) and reserved code points (``Cn``), and all of those passed (#344).
    Measured on q01 of the pinned queries against the pinned corpus,
    ``FixedSizeStrategy``, k=30, changing nothing but one appended character::

        control (clean)                   recall 1.000  snippet 1.000  validator CLEAN
        U+FE0F in expected_snippet        recall 1.000  snippet 0.000  validator CLEAN
        U+034F in expected_snippet        recall 1.000  snippet 0.000  validator CLEAN
        U+3164 in expected_snippet        recall 1.000  snippet 0.000  validator CLEAN
        U+FE0F in expected_doc            recall 0.000  snippet 1.000  validator CLEAN

    U+FE0F VARIATION SELECTOR-16 is the common one: it follows any
    emoji-presentation character pasted from a chat or a document. The ``Cf``
    rule stays as it is, because ``Cf`` is not a subset of the property (U+0600
    ARABIC NUMBER SIGN and the interlinear annotation marks are ``Cf`` and not
    default-ignorable), and no member of the property is whitespace, so the
    newline argument above is untouched.
    """
    category = unicodedata.category(ch)
    if category == "Cf":
        return True
    if category == "Cc":
        return not ch.isspace()
    return _is_default_ignorable(ch)


def find_invisible_char(value: str) -> tuple[int, str] | None:
    """Return ``(index, codepoint_label)`` of the first invisible character, else None.

    Named for what it finds rather than for one of the populations it covers.
    It was ``find_format_char`` while the rule was ``Cf``-only, and that name is
    part of why the rule stayed ``Cf``-only through #162 -- the finding code it
    has always produced is ``invisible_char_{field}``, so the *code* was the
    accurate half all along (#171). See :func:`_is_invisible` for the rule and
    the measured table.

    Both readers route through here: ``Query.__post_init__`` (strict) and
    ``validate.validate_queries`` (collecting), so the loader and the linter
    cannot disagree about a file -- the parity #162 established.
    """
    for i, ch in enumerate(value):
        if _is_invisible(ch):
            name = unicodedata.name(ch, "unnamed")
            return i, f"U+{ord(ch):04X} {name}"
    return None


def invisible_char_reason(field_name: str, value: str) -> str | None:
    """Human-facing reason string for an invisible character, or None if clean.

    Names the codepoint and its index rather than echoing the value, because
    the offending character is invisible in the author's editor -- a message
    that just prints the field back looks identical to a correct one. The
    control characters #171 adds make that sharper, not weaker: several of them
    (BACKSPACE, ESC, CSI) actively *rewrite* a terminal's rendering of whatever
    is echoed after them.
    """
    hit = find_invisible_char(value)
    if hit is None:
        return None
    index, label = hit
    return (
        f"{field_name} contains the invisible character {label} at index {index}; "
        "it survives str.strip() and silently breaks the exact/substring match "
        "this field is used for, reporting the metric as 0.000"
    )


def find_edge_whitespace(value: str) -> tuple[int, str] | None:
    """Return ``(index, codepoint_label)`` of whitespace at either end of *value*, else None.

    Whitespace is whatever ``str.isspace()`` says it is -- the set ``str.strip()``
    removes -- so this is true exactly when ``value != value.strip()``. The
    first character is reported in preference to the last. An empty string has
    no ends and returns None; the emptiness rule owns it.
    """
    if not value:
        return None
    for index in (0, len(value) - 1):
        ch = value[index]
        if ch.isspace():
            return index, f"U+{ord(ch):04X} {unicodedata.name(ch, 'unnamed')}"
    return None


def edge_whitespace_reason(field_name: str, value: str) -> str | None:
    """Reason string for whitespace at the start or end of *value*, or None (#348).

    For the fields in `EXACT_MATCH_FIELDS`. Both readers call ``value.strip()``,
    but only to ask whether anything is left: the value itself is stored and
    compared as written. So ``"01_hnsw.md "`` passed the emptiness rule, and
    `_is_invisible` skips every whitespace character, and the row loaded and
    validated clean. An ``expected_doc`` is compared with a document's file
    name, which the padded value never equals. Measured on the pinned queries
    and corpus (``FixedSizeStrategy(chunk_chars=600, overlap_chars=80)``,
    ``HashEmbedder``), one space appended to every ``expected_doc``::

        committed file      recall@5 0.917   validator CLEAN
        one trailing space  recall@5 0.000   validator CLEAN

    A padded ``id`` defeats the duplicate check the same way: the twelve rows
    plus the q01 row repeated under the id ``"q01 "`` loaded and published
    ``n_queries=13`` and recall@5 0.846, where the same row under ``"q01"`` is
    refused as a duplicate.

    The value is refused rather than stripped, as an invisible character is:
    a loader that repaired it would hide the defect from every other reader of
    the file. The message names the code point and its index instead of
    echoing the value, because a trailing space looks like nothing in a
    terminal too. Whitespace inside the value is not this rule's business: a
    file name may contain a space.
    """
    hit = find_edge_whitespace(value)
    if hit is None:
        return None
    index, label = hit
    end = "start" if index == 0 else "end"
    return (
        f"{field_name} has the whitespace character {label} at its {end} (index {index}); "
        "the value is compared for equality exactly as written, so the padded value "
        "never equals the unpadded one: a padded expected_doc matches no document and "
        "recall reads 0.000, and a padded id is not recognised as a duplicate"
    )


def unencodable_char_reason(field_name: str, value: str) -> str | None:
    """Reason string for a lone surrogate (category ``Cs``), or None (#216).

    Separate from the invisible-character rule on purpose, and applied to every
    field, ``question`` included. ``\\ud800`` is valid JSON escape syntax, so a
    row carrying one loads; but it is not a character, it cannot be encoded as
    UTF-8, and documents are read as strict UTF-8 -- so in a matched field it can
    never match (snippet-hit@k silently 0.000, #162's harm through a third
    category), and in ``question`` the embedder's UTF-8 encode raised
    ``UnicodeEncodeError`` and killed the run. ``question``'s exemption from
    :func:`_is_invisible` is about legitimate RTL marks; no surrogate is one.
    """
    for i, ch in enumerate(value):
        if unicodedata.category(ch) == "Cs":
            return (
                f"{field_name} contains the lone surrogate U+{ord(ch):04X} at index {i}; "
                "it is not a character and cannot be encoded as UTF-8, so it can never "
                "match a document and crashes the embedder"
            )
    return None


#: Everything `json.loads` raises on one line of text (#244). `JSONDecodeError`
#: is the syntax case and was the only one either reader caught, but it is a
#: `ValueError` subclass, and `json.loads` raises two more: a plain `ValueError`
#: for an integer literal past CPython's 4300-digit int-string limit, and
#: `RecursionError` for a deeply nested value. Both escaped as tracebacks. In
#: `validate` that was exit 1, which this CLI uses to mean "findings", with no
#: finding printed and the rows after it never checked.
JSON_ROW_ERRORS: tuple[type[Exception], ...] = (ValueError, RecursionError)


def json_row_error_reason(e: Exception) -> str:
    """The text after ``invalid JSON:`` for an exception in `JSON_ROW_ERRORS`.

    `RecursionError`'s own text differs by interpreter version ("maximum
    recursion depth exceeded" on 3.11, "Stack overflow" on 3.14), so it gets a
    fixed reason. Everything else is a `ValueError`, whose text already says
    what is wrong.
    """
    if isinstance(e, RecursionError):
        return "nested too deeply to parse"
    return str(e)


@dataclass(frozen=True)
class Query:
    """One question + golden-answer record."""

    id: str
    question: str
    expected_doc: str
    expected_snippet: str

    def __post_init__(self) -> None:
        # `Query` is on the public surface and is constructed directly (in the
        # metrics tests, the matrix script, and by any consumer who builds a
        # query set in code rather than from JSONL), so `load_queries`'
        # `_require_str` is not the only entry point. An unvalidated empty field
        # silently corrupts measurement: an empty `expected_snippet` makes
        # `expected_snippet in chunk.text` True for *every* chunk (`"" in s` is
        # always True), so snippet-hit@k reads a trivial 1.0 for every strategy;
        # an empty `expected_doc` is never a `source_doc_id`, so recall@k reads a
        # trivial 0.0. Fail loud at the dataclass boundary, the same backstop
        # pattern as `FixedSizeStrategy.__post_init__` (#29) and `_cosine` (#66).
        # `load_queries` still validates first with file:lineno context; this is
        # the in-memory invariant for the direct-construction path.
        for name, value in (
            ("id", self.id),
            ("question", self.question),
            ("expected_doc", self.expected_doc),
            ("expected_snippet", self.expected_snippet),
        ):
            if not isinstance(value, str):
                raise ValueError(f"{name} must be a string, got {type(value).__name__}")
            # `not value.strip()`, not `not value`: a whitespace-only field is as
            # corrupting as an empty one. `expected_snippet="   "` makes
            # `"   " in chunk.text` True for any chunk with three consecutive
            # spaces, so snippet-hit@k still reads a trivial 1.0 — the exact #72
            # bypass, reached with whitespace instead of "". `value.strip()` is
            # falsy for both, so the literal-empty case is still rejected.
            if not value.strip():
                raise ValueError(f"{name} must be non-empty and not whitespace-only")
            # `strip()` above is only an emptiness test: a value with whitespace
            # at one end and something else beside it passes it unchanged. In a
            # field compared for equality that padded value never matches
            # (#348), so it is refused here -- not stripped. See
            # `edge_whitespace_reason`.
            if name in EXACT_MATCH_FIELDS:
                padded = edge_whitespace_reason(name, value)
                if padded is not None:
                    raise ValueError(padded)
            # The emptiness rule covers a value that is *nothing but* the
            # codepoints `str.isspace()` calls whitespace, and the rule above
            # covers those codepoints at either end of an exact-match field.
            # Neither covers the Unicode *format* (Cf)
            # characters (#162), nor the *control* (Cc) characters that
            # `str.isspace()` does not recognise (#171), nor the default-
            # ignorable characters outside both categories, such as U+FE0F
            # (#344) -- all are equally invisible and equally corrupting. See
            # `_is_invisible` for the rule and the measured tables. Scoped to
            # the matched/keyed fields so a
            # legitimate directional mark in an RTL `question` is still accepted;
            # `metrics.py` embeds `question` and never compares it, which is why
            # that exclusion still holds.
            if name in MATCHED_FIELDS:
                reason = invisible_char_reason(name, value)
                if reason is not None:
                    raise ValueError(reason)
            # Every field, `question` included (#216).
            unencodable = unencodable_char_reason(name, value)
            if unencodable is not None:
                raise ValueError(unencodable)


def _require_str(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{name} must be non-empty and not whitespace-only")
    return value


def iter_query_lines(text: str) -> io.StringIO:
    """*text* as lines split exactly as a text-mode file handle splits them.

    ``newline=None`` is universal-newline mode, which is what ``open(..., "r")``
    gave both readers: ``\r\n``, ``\r`` and ``\n`` end a line, and nothing
    else does. ``str.splitlines()`` would also break on U+2028, U+0085 and
    friends, which JSON allows raw inside a string.
    """
    return io.StringIO(text, newline=None)


def load_queries(path: PathLike[str] | str | None = None) -> list[Query]:
    """Load all queries from a JSONL file. Validates required fields."""
    p = Path(path) if path is not None else DEFAULT_QUERIES_PATH
    if not p.exists():
        raise FileNotFoundError(f"queries file not found: {p}")
    out: list[Query] = []
    seen_ids: set[str] = set()
    # utf-8-sig transparently strips a leading BOM (EF BB BF — the default for
    # Windows Notepad and some spreadsheet exports) and is a no-op for BOM-less
    # UTF-8. `.strip()` below does not remove U+FEFF, so without this the BOM
    # reaches json.loads on line 1 and the whole file fails to load (#93).
    # utf-8-sig semantics -- see `read_utf8_text`, which also gives a bad
    # byte its real offset and line (#273).
    with iter_query_lines(read_utf8_text(p)) as f:
        for lineno, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except JSON_ROW_ERRORS as e:
                raise ValueError(f"{p}:{lineno}: invalid JSON: {json_row_error_reason(e)}") from e
            # A line can be well-formed JSON yet not an object — a bare number,
            # string, array, or bool. Without this guard the very next
            # `rec.get(...)` raises `AttributeError`, which escapes the
            # documented `ValueError` contract a caller catches around this
            # loader. The sibling validator (`validate.py`) already reports this
            # exact shape as a `not_an_object` finding; this keeps the two
            # file-walkers in parity on the same malformed input.
            if not isinstance(rec, dict):
                raise ValueError(
                    f"{p}:{lineno}: row must be a JSON object, got {type(rec).__name__}"
                )
            # `_require_str` names the file and line itself, so it runs outside
            # the `try`. What the `try` wraps is `Query.__post_init__`, whose
            # message has no file to name (it is also the direct-construction
            # path): an invisible character (#162, #171, #344), whitespace at
            # either end of an `id` or `expected_doc` (#348) or a lone surrogate
            # (#216). This was `except ValueError: raise`, a no-op, so those
            # rows -- the ones whose offending character the operator cannot
            # see -- were the only row errors that carried no line (#281).
            fields = {
                name: _require_str(rec.get(name), f"{p}:{lineno} {name!r}")
                for name in ("id", "question", "expected_doc", "expected_snippet")
            }
            try:
                q = Query(**fields)
            except ValueError as e:
                raise ValueError(f"{p}:{lineno}: {e}") from e
            if q.id in seen_ids:
                raise ValueError(f"{p}:{lineno}: duplicate query id {q.id!r}")
            seen_ids.add(q.id)
            out.append(q)
    if not out:
        raise ValueError(f"{p}: queries file is empty")
    return out
