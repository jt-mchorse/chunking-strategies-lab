"""Whitespace at the start or end of an ``id`` or ``expected_doc`` is refused (#348).

Both readers call ``value.strip()``, but only to ask whether a field is empty.
A value with whitespace at one end and something else beside it passes that
test unchanged, and the invisible-character rule (#162, #171, #344) skips every
character ``str.isspace()`` recognises. So ``"01_hnsw.md "`` loaded and
validated clean. An ``expected_doc`` is compared with a document's file name,
which the padded value never equals. Measured on the pinned queries and corpus
before the change (``FixedSizeStrategy(chunk_chars=600, overlap_chars=80)``,
``HashEmbedder``), one space appended to every ``expected_doc``::

    committed file      recall@5 0.917   validator CLEAN
    one trailing space  recall@5 0.000   validator CLEAN

``id`` is the key the duplicate check compares, and a padded id got past it:
the twelve rows plus the q01 row repeated under ``"q01 "`` published
``n_queries=13`` and recall@5 0.846.

Every character is built from its code point, never written as a literal: a
trailing space or a no-break space does not survive an editor or a copy-paste,
which is the defect.

The tests that are green without the fix are controls, and each says so.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from chunking_lab import queries as queries_module  # noqa: E402
from chunking_lab.queries import MATCHED_FIELDS, Query, load_queries  # noqa: E402
from chunking_lab.validate import main as validate_main  # noqa: E402
from chunking_lab.validate import validate_queries  # noqa: E402

#: The fields compared for equality. Written out here, and compared with the
#: package's own tuple in one test, so that every other test in this file still
#: imports and runs against a tree that has no such tuple.
PADDING_REFUSED = ("id", "expected_doc")
PADDING_ACCEPTED = ("expected_snippet", "question")

#: Every code point ``str.isspace()`` recognises, found by asking rather than
#: listed, so the sweep is as wide as the rule's own definition.
WHITESPACE = [cp for cp in range(sys.maxunicode + 1) if chr(cp).isspace()]

#: The paddings named in the issue, by code point.
NAMED = {
    "space": 0x20,
    "tab": 0x09,
    "newline": 0x0A,
    "no-break space": 0xA0,
    "ideographic space": 0x3000,
}

ZWSP = chr(0x200B)

SIDES = ("leading", "trailing")


def _label(cp: int) -> str:
    return f"U+{cp:04X}"


def _pad(value: str, cp: int, side: str) -> str:
    return chr(cp) + value if side == "leading" else value + chr(cp)


def _row(**over: str) -> dict[str, str]:
    base = {
        "id": "q1",
        "question": "How long is the refund window?",
        "expected_doc": "d1.md",
        "expected_snippet": "refund window",
    }
    base.update(over)
    return base


def _write(tmp_path: Path, *rows: dict[str, str]) -> Path:
    path = tmp_path / "queries.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def _corpus(tmp_path: Path) -> Path:
    """A corpus the clean row is valid against, snippet included."""
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "d1.md").write_text(
        "# Refunds\n\nThe refund window is thirty days.\n", encoding="utf-8"
    )
    return corpus


# --- the premise -------------------------------------------------------------


def test_the_whitespace_population_was_found() -> None:
    """Control. If the scan came back empty the sweeps below would cover nothing."""
    assert len(WHITESPACE) >= 20
    assert set(NAMED.values()) <= set(WHITESPACE)
    assert 0x200B not in WHITESPACE  # ZWSP is the other rule's character


@pytest.mark.parametrize("cp", sorted(NAMED.values()), ids=_label)
def test_strip_removes_the_padding_and_so_cannot_refuse_it(cp: int) -> None:
    """Control. ``strip()`` answers "is anything left", and something is."""
    padded = "d1.md" + chr(cp)
    assert padded.strip() == "d1.md"
    assert padded.strip() != ""
    assert padded != "d1.md"


def test_the_package_names_the_same_two_fields() -> None:
    assert queries_module.EXACT_MATCH_FIELDS == PADDING_REFUSED
    assert set(PADDING_REFUSED) < set(MATCHED_FIELDS)
    assert "expected_snippet" not in queries_module.EXACT_MATCH_FIELDS


# --- the rule, on the constructor --------------------------------------------


@pytest.mark.parametrize("cp", WHITESPACE, ids=_label)
@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("field", PADDING_REFUSED)
def test_query_refuses_every_whitespace_character_at_either_end(
    field: str, side: str, cp: int
) -> None:
    with pytest.raises(ValueError, match="whitespace character"):
        Query(**_row(**{field: _pad(_row()[field], cp, side)}))


def test_the_message_names_the_code_point_the_end_and_the_index() -> None:
    with pytest.raises(ValueError, match="whitespace character") as exc:
        Query(**_row(expected_doc="d1.md" + chr(0xA0)))
    message = str(exc.value)
    assert "expected_doc" in message
    assert "U+00A0 NO-BREAK SPACE" in message
    assert "at its end (index 5)" in message
    # Echoing the value would show the reader something that looks correct.
    assert chr(0xA0) not in message

    with pytest.raises(ValueError, match="whitespace character") as exc:
        Query(**_row(id=chr(0x09) + "q1"))
    message = str(exc.value)
    assert "U+0009" in message
    assert "at its start (index 0)" in message
    assert chr(0x09) not in message


# --- the rule, on both file readers ------------------------------------------


@pytest.mark.parametrize("name", sorted(NAMED))
@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("field", PADDING_REFUSED)
def test_loader_and_validator_agree_on_a_padded_value(
    tmp_path: Path, field: str, side: str, name: str
) -> None:
    path = _write(tmp_path, _row(**{field: _pad(_row()[field], NAMED[name], side)}))

    with pytest.raises(ValueError, match="whitespace character") as exc:
        load_queries(path)
    # The loader names the file and the line, as it does for the ZWSP sibling.
    assert str(exc.value).startswith(f"{path}:1: ")

    expected = [f"edge_whitespace_{field}"]
    plain = validate_queries(path)
    assert [f.code for f in plain.findings] == expected
    assert [f.line_no for f in plain.findings] == [1]
    assert not plain.ok
    assert plain.n_valid == 0

    # With a corpus the row stops at the same finding: the value is reported as
    # padded, not looked up as though the padding were part of a file name.
    with_corpus = validate_queries(path, corpus_dir=_corpus(tmp_path))
    assert [f.code for f in with_corpus.findings] == expected
    assert not with_corpus.ok


@pytest.mark.parametrize("field", PADDING_REFUSED)
def test_the_command_exits_1_with_and_without_a_corpus(
    tmp_path: Path, field: str, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _write(tmp_path, _row(**{field: _row()[field] + chr(0x20)}))
    corpus = _corpus(tmp_path)

    assert validate_main([str(path)]) == 1
    captured = capsys.readouterr()
    assert f"line 1 [edge_whitespace_{field}]" in captured.err
    assert captured.out.startswith("fail: ")

    assert validate_main([str(path), "--corpus-dir", str(corpus)]) == 1
    captured = capsys.readouterr()
    assert f"line 1 [edge_whitespace_{field}]" in captured.err
    assert "expected_doc_not_found" not in captured.err


def test_the_command_exits_0_on_the_unpadded_row(tmp_path: Path) -> None:
    """Control. The fixture row and corpus are clean, so a 1 above is the padding."""
    path = _write(tmp_path, _row())
    assert validate_main([str(path)]) == 0
    assert validate_main([str(path), "--corpus-dir", str(_corpus(tmp_path))]) == 0
    assert [q.id for q in load_queries(path)] == ["q1"]


def test_a_padded_id_no_longer_gets_past_the_duplicate_check(tmp_path: Path) -> None:
    """Two rows whose ids differ by one trailing space loaded as two queries."""
    path = _write(tmp_path, _row(), _row(id="q1" + chr(0x20)))

    with pytest.raises(ValueError, match="whitespace character") as exc:
        load_queries(path)
    assert str(exc.value).startswith(f"{path}:2: ")

    report = validate_queries(path)
    assert [(f.line_no, f.code) for f in report.findings] == [(2, "edge_whitespace_id")]
    assert report.n_valid == 1


def test_every_row_of_a_padded_file_is_reported(tmp_path: Path) -> None:
    """The issue's file: the same padding on every row, one finding per row."""
    rows = [_row(id=f"q{i}", expected_doc="d1.md" + chr(0x20)) for i in range(1, 4)]
    report = validate_queries(_write(tmp_path, *rows), corpus_dir=_corpus(tmp_path))
    assert [(f.line_no, f.code) for f in report.findings] == [
        (1, "edge_whitespace_expected_doc"),
        (2, "edge_whitespace_expected_doc"),
        (3, "edge_whitespace_expected_doc"),
    ]


@pytest.mark.parametrize("field", PADDING_REFUSED)
def test_padding_and_an_invisible_character_are_both_reported(tmp_path: Path, field: str) -> None:
    """Collecting mode: one rule does not hide the other on the same value."""
    path = _write(tmp_path, _row(**{field: _row()[field] + ZWSP + chr(0x20)}))
    assert [f.code for f in validate_queries(path).findings] == [
        f"edge_whitespace_{field}",
        f"invisible_char_{field}",
    ]
    # The loader stops at the first rule, which is the padding.
    with pytest.raises(ValueError, match="whitespace character"):
        load_queries(path)


# --- what the rule leaves alone ----------------------------------------------


@pytest.mark.parametrize("cp", sorted(NAMED.values()), ids=_label)
@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("field", PADDING_ACCEPTED)
def test_snippet_and_question_still_accept_edge_whitespace(
    tmp_path: Path, field: str, side: str, cp: int
) -> None:
    """Control. A snippet is a substring of chunk text and may begin or end with
    a space or a newline; a question is embedded and never compared."""
    value = _pad(_row()[field], cp, side)
    path = _write(tmp_path, _row(**{field: value}))

    assert getattr(Query(**_row(**{field: value})), field) == value
    assert getattr(load_queries(path)[0], field) == value
    report = validate_queries(path)
    assert report.findings == ()
    assert report.ok


def test_a_snippet_that_ends_in_a_space_is_still_valid_against_its_document(
    tmp_path: Path,
) -> None:
    """Control. The padded snippet occurs in the document, so the corpus check
    passes too -- the reason the field is not covered."""
    path = _write(tmp_path, _row(expected_snippet="refund window" + chr(0x20)))
    report = validate_queries(path, corpus_dir=_corpus(tmp_path))
    assert report.findings == ()
    assert report.ok


@pytest.mark.parametrize("field", PADDING_REFUSED)
def test_whitespace_inside_the_value_is_still_accepted(tmp_path: Path, field: str) -> None:
    """Control. A file name or an id may contain a space; only the ends are checked."""
    value = "refund" + chr(0x20) + "policy.md"
    path = _write(tmp_path, _row(**{field: value}))
    assert getattr(load_queries(path)[0], field) == value
    assert validate_queries(path).findings == ()


@pytest.mark.parametrize("field", PADDING_REFUSED)
def test_a_whitespace_only_value_is_still_reported_as_empty(tmp_path: Path, field: str) -> None:
    """Control. The emptiness rule runs first and keeps its own code and message."""
    path = _write(tmp_path, _row(**{field: chr(0x20) * 2}))
    assert [f.code for f in validate_queries(path).findings] == [f"empty_{field}"]
    with pytest.raises(ValueError, match="non-empty and not whitespace-only"):
        load_queries(path)
    with pytest.raises(ValueError, match="non-empty and not whitespace-only"):
        Query(**_row(**{field: chr(0x20) * 2}))


@pytest.mark.parametrize("field", PADDING_REFUSED)
def test_a_trailing_zero_width_space_is_still_the_other_rule(tmp_path: Path, field: str) -> None:
    """Control. The already-fixed sibling (#162) keeps its code."""
    path = _write(tmp_path, _row(**{field: _row()[field] + ZWSP}))
    assert [f.code for f in validate_queries(path).findings] == [f"invisible_char_{field}"]
    with pytest.raises(ValueError, match="invisible character"):
        load_queries(path)


def test_the_committed_queries_still_load_and_validate_clean() -> None:
    """Control. The rule refuses nothing in the pinned data."""
    queries_path = _REPO_ROOT / "data" / "queries.jsonl"
    loaded = load_queries(queries_path)
    assert len(loaded) >= 1
    for query in loaded:
        for field in PADDING_REFUSED:
            value = getattr(query, field)
            assert value == value.strip(), (query.id, field)
    assert validate_queries(queries_path).ok
    assert validate_queries(queries_path, corpus_dir=_REPO_ROOT / "data" / "corpus").ok
