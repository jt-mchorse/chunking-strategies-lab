"""Default-ignorable characters outside `Cf` and `Cc` are refused too (#344).

The invisible-character rule covered two general categories: `Cf` (#162) and
the non-whitespace part of `Cc` (#171). Unicode's own list of code points that
render as nothing is the `Default_Ignorable_Code_Point` property, and it cuts
across categories: the variation selectors and U+034F are `Mn`, the Hangul
fillers are `Lo`, and it reserves unassigned code points (`Cn`). A golden row
carrying one of those validated CLEAN, loaded, and published 0.000.

Every character here is built from its code point, because a literal one is
invisible in this file for the same reason it is invisible in a golden row.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from chunking_lab.corpus import Document
from chunking_lab.embedder import HashEmbedder
from chunking_lab.metrics import evaluate_strategy
from chunking_lab.queries import (
    DEFAULT_IGNORABLE_RANGES,
    DEFAULT_IGNORABLE_UNICODE_VERSIONS,
    DEFAULT_QUERIES_PATH,
    MATCHED_FIELDS,
    Query,
    find_invisible_char,
    load_queries,
)
from chunking_lab.strategies import FixedSizeStrategy
from chunking_lab.validate import validate_queries

VS16 = 0xFE0F  # VARIATION SELECTOR-16, Mn
CGJ = 0x034F  # COMBINING GRAPHEME JOINER, Mn
HANGUL_FILLER = 0x3164  # Lo

#: The three the issue measured, then one from each remaining kind of member:
#: the other Hangul fillers (Lo), the first variation selector and a Mongolian
#: one (Mn), a Khmer inherent vowel (Mn), a supplementary variation selector
#: (Mn, astral), and two reserved code points (Cn).
NEWLY_REFUSED = [
    VS16,
    CGJ,
    HANGUL_FILLER,
    0x115F,
    0x1160,
    0xFFA0,
    0xFE00,
    0x180B,
    0x17B4,
    0xE0100,
    0x2065,
    0xFFF0,
]


def _label(cp: int) -> str:
    return f"U+{cp:04X}"


def _row(**over: str) -> dict[str, str]:
    base = {
        "id": "q1",
        "question": "How long is the refund window?",
        "expected_doc": "d1.md",
        "expected_snippet": "refund window",
    }
    base.update(over)
    return base


def _table_code_points() -> list[int]:
    return [cp for first, last in DEFAULT_IGNORABLE_RANGES for cp in range(first, last + 1)]


# ----------------------------------------------------------------------
# The table itself
# ----------------------------------------------------------------------


def test_the_table_names_the_unicode_versions_it_was_extracted_from() -> None:
    """The ranges are data, and data has a source. A change to the table that
    does not also revisit this list fails here."""
    assert DEFAULT_IGNORABLE_UNICODE_VERSIONS == (
        "14.0.0",
        "15.0.0",
        "15.1.0",
        "16.0.0",
        "17.0.0",
    )
    # What the extraction printed for every one of those versions.
    assert len(DEFAULT_IGNORABLE_RANGES) == 17
    assert len(_table_code_points()) == 4174


def test_the_table_is_sorted_merged_and_inside_the_code_space() -> None:
    previous_last = -1
    for first, last in DEFAULT_IGNORABLE_RANGES:
        assert 0 <= first <= last <= 0x10FFFF
        # `> previous_last + 1`, not `>`: two ranges that touch should have
        # been merged into one, and a gap of zero would hide an overlap typo.
        assert first > previous_last + 1, f"{_label(first)} touches or overlaps the range before"
        previous_last = last


@pytest.mark.parametrize("cp", NEWLY_REFUSED, ids=_label)
def test_the_table_contains_the_reported_code_points(cp: int) -> None:
    assert cp in _table_code_points()


def test_no_member_is_whitespace() -> None:
    """Why the rule can take the whole property: nothing in it is a character
    the emptiness rule or the newline exemption is about."""
    for cp in _table_code_points():
        ch = chr(cp)
        assert not ch.isspace(), _label(cp)
        assert ch.strip() == ch, _label(cp)


# ----------------------------------------------------------------------
# The guard, over the whole property and on both readers
# ----------------------------------------------------------------------


def test_every_member_is_found_as_invisible() -> None:
    missed = [_label(cp) for cp in _table_code_points() if find_invisible_char(chr(cp)) is None]
    assert missed == []


@pytest.mark.parametrize("field", MATCHED_FIELDS)
def test_query_refuses_every_member_in_a_matched_field(field: str) -> None:
    accepted = []
    refused_for_another_reason = []
    for cp in _table_code_points():
        try:
            Query(**_row(**{field: _row()[field] + chr(cp)}))
        except ValueError as e:
            if "invisible character" not in str(e):
                refused_for_another_reason.append(_label(cp))
        else:
            accepted.append(_label(cp))
    assert accepted == []
    assert refused_for_another_reason == []


@pytest.mark.parametrize("cp", NEWLY_REFUSED, ids=_label)
@pytest.mark.parametrize("field", MATCHED_FIELDS)
def test_validator_reports_the_rows_the_loader_refuses(tmp_path: Path, field: str, cp: int) -> None:
    p = tmp_path / "queries.jsonl"
    p.write_text(json.dumps(_row(**{field: _row()[field] + chr(cp)})) + "\n", encoding="utf-8")

    report = validate_queries(p)
    assert [f.code for f in report.findings] == [f"invisible_char_{field}"]

    with pytest.raises(ValueError, match="invisible character") as exc:
        load_queries(p)
    assert str(exc.value).startswith(f"{p}:1: {field} contains the invisible character")


def test_the_message_names_the_code_point_and_index() -> None:
    with pytest.raises(ValueError, match="invisible character") as exc:
        Query(**_row(expected_doc="d1.md" + chr(VS16)))
    msg = str(exc.value)
    assert "U+FE0F VARIATION SELECTOR-16" in msg
    assert "index 5" in msg


def test_a_reserved_code_point_is_labelled_by_number() -> None:
    """U+E0FFF is permanently reserved, so it has no name on any interpreter;
    the label still has to say which character it was."""
    hit = find_invisible_char("ab" + chr(0xE0FFF))
    assert hit == (2, "U+E0FFF unnamed")


def test_two_ids_that_render_the_same_cannot_both_load(tmp_path: Path) -> None:
    """`--corpus-dir` never caught this one: `q1` and `q1` + U+FE0F are two
    distinct ids, so the duplicate-id rule saw nothing either."""
    rows = [_row(), _row(id="q1" + chr(VS16))]
    p = tmp_path / "queries.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    report = validate_queries(p)
    assert not report.ok
    assert [(f.line_no, f.code) for f in report.findings] == [(2, "invisible_char_id")]
    with pytest.raises(ValueError, match="invisible character"):
        load_queries(p)


# ----------------------------------------------------------------------
# End to end: the published metric is what moved
# ----------------------------------------------------------------------


def _run_metric(row: dict[str, str]) -> tuple[float, float]:
    corpus = [
        Document(filename="d1.md", text="The refund window is thirty days from delivery. " * 6),
        Document(filename="d2.md", text="Shipping takes three to five business days. " * 6),
    ]
    run = evaluate_strategy(
        FixedSizeStrategy(chunk_chars=80, overlap_chars=10),
        corpus,
        [Query(**row)],
        HashEmbedder(),
        ks=(1, 3),
        dataset_version="v1",
    )
    return run.recall_at_k[3], run.snippet_hit_at_k[3]


def test_control_row_scores_a_genuine_one() -> None:
    # Control: green before and after; the baseline the rows below corrupted.
    assert _run_metric(_row()) == (1.0, 1.0)


@pytest.mark.parametrize(
    ("field", "cp"),
    [
        ("expected_snippet", VS16),
        ("expected_snippet", CGJ),
        ("expected_snippet", HANGUL_FILLER),
        ("expected_doc", VS16),
    ],
    ids=lambda v: _label(v) if isinstance(v, int) else v,
)
def test_the_corrupting_rows_can_no_longer_reach_the_metric(field: str, cp: int) -> None:
    """Each of these published 1.000 on one axis and 0.000 on the other."""
    with pytest.raises(ValueError, match="invisible character"):
        _run_metric(_row(**{field: _row()[field] + chr(cp)}))


# ----------------------------------------------------------------------
# What the rule still accepts (controls: green before and after)
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "value",
    [
        "cafe" + chr(0x0301),  # a combining accent is Mn like U+FE0F, and visible
        chr(0xD55C) + chr(0xAE00),  # Hangul syllables, beside the fillers
        chr(0x6587) + chr(0x6863),  # CJK
        "I " + chr(0x2764) + " refunds",  # an emoji with no variation selector
        chr(0x1F600),  # astral, just below the supplementary selectors' plane
        chr(
            0xFFFD
        ),  # REPLACEMENT CHARACTER: visible, in the block the table reserves U+FFF0-U+FFF8 of
    ],
)
@pytest.mark.parametrize("field", MATCHED_FIELDS)
def test_visible_characters_are_still_accepted(field: str, value: str) -> None:
    assert find_invisible_char(value) is None
    Query(**_row(**{field: value}))


def test_whitespace_controls_are_still_accepted_in_a_snippet() -> None:
    Query(**_row(expected_snippet="refund window\nis thirty\tdays"))


def test_a_format_character_outside_the_property_is_still_refused() -> None:
    """`Cf` is not a subset of the property, so the `Cf` rule has to stay.
    U+0600 ARABIC NUMBER SIGN is `Cf` and not default-ignorable."""
    assert 0x0600 not in _table_code_points()
    with pytest.raises(ValueError, match="invisible character"):
        Query(**_row(expected_snippet="refund window" + chr(0x0600)))


def test_question_stays_outside_the_rule() -> None:
    """`question` is embedded, never compared; an emoji with its variation
    selector is ordinary question text."""
    Query(**_row(question="Do I " + chr(0x2764) + chr(VS16) + " the refund window?"))


def test_the_committed_golden_data_is_clean() -> None:
    report = validate_queries(DEFAULT_QUERIES_PATH)
    assert report.ok, [(f.line_no, f.code) for f in report.findings]
    assert load_queries()
