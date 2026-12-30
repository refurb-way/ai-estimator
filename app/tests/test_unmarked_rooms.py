import pytest

from app.schemas import PreviewMatchedRow
from app.services.unmarked_rooms import leave_unmarked_rooms_empty

LETTER = "Remove the existing flooring in the agreed rooms. Replace skirting boards in those rooms."


def _row(snippet, quantity=70.36, unit="m²", reason=None):
    return PreviewMatchedRow(
        INSIDEQUOTESGUID="1",
        WORKGUID="1",
        WorkName="Floor boards removal",
        Unit=unit,
        QUANTITY=quantity,
        WorkQTYforNorm=1,
        PROFIT=20,
        LabourMarkup=15,
        MaterialMarkup=10,
        NeedsReview=False,
        ReviewReason=reason,
        ClientCostPerUnit=2,
        ClientTotalCost=quantity * 2,
        Confidence=0.9,
        SourceSnippet=snippet,
    )


def test_rooms_still_to_be_marked_have_no_quantity():
    floor = _row("Remove the existing flooring in the agreed rooms.")
    skirting = _row("Replace skirting boards in those rooms.", 60.43, "lm")

    leave_unmarked_rooms_empty([floor, skirting], LETTER)

    for row in (floor, skirting):
        assert row.QUANTITY == 0 and row.ClientTotalCost == 0
        assert row.NeedsReview and row.ReviewReason.startswith("Needs measurement:")


def test_a_stated_size_named_rooms_and_counts_stay():
    sized = _row("Lay laminate in the agreed rooms, 32 m2 in all.", 32)
    named = _row("Lay laminate in the agreed rooms: kitchen and lounge.", 36)
    counted = _row("Hang doors in the agreed rooms.", 4, "No.")

    leave_unmarked_rooms_empty([sized, named, counted], LETTER)

    assert [sized.QUANTITY, named.QUANTITY, counted.QUANTITY] == [32, 36, 4]


def test_those_rooms_alone_points_at_rooms_the_scope_names():
    row = _row("Replace skirting boards in those rooms.", 24, "lm")

    leave_unmarked_rooms_empty(
        [row], "Kitchen and lounge. Replace skirting boards in those rooms."
    )

    assert row.QUANTITY == 24


def test_the_note_about_the_flooring_kind_survives():
    row = _row(
        "Install replacement flooring in the agreed rooms.",
        reason="Check the flooring type: the kind of flooring is not stated.",
    )

    leave_unmarked_rooms_empty([row], LETTER)

    assert row.ReviewReason.startswith("Needs measurement:")
    assert row.ReviewReason.endswith("the kind of flooring is not stated.")


@pytest.mark.parametrize(
    "line",
    [
        "Remove the flooring in the agreed rooms, except the kitchen.",
        "Remove the flooring in the agreed rooms excluding the master bedroom.",
        "Rooms to be agreed later, new boards 2 m long.",
        "Replace the flooring in the agreed rooms, ceiling height 2.4 m.",
        "Replace the flooring; the rooms are yet to be selected.",
        "Replace the flooring, rooms still to be chosen.",
        "Replace the flooring. The exact rooms and floor areas will be marked on the plan.",
        "Replace the flooring, rooms not yet decided.",
        "Replace the flooring; we will agree the rooms later.",
        "Replace the flooring, rooms TBC.",
        "Replace the flooring, rooms to be advised.",
        "Lay flooring in the agreed rooms, except the kitchen which is 11.95 m2.",
    ],
)
def test_no_size_is_kept_for_rooms_nobody_has_named(line):
    row = _row(line)

    leave_unmarked_rooms_empty([row], line)

    assert (row.QUANTITY, row.ClientTotalCost) == (0, 0)
    assert row.ReviewReason.startswith("Needs measurement:")


@pytest.mark.parametrize(
    "line, unit, stated",
    [
        ("Lay laminate in the agreed rooms, 24 square metres.", "m²", 24),
        ("Lay laminate in the agreed rooms (24 sq m).", "m²", 24),
        ("Lay laminate in the agreed rooms, 1,200 m2 in all.", "m²", 1200),
        ("Fit 24 m of skirting in the agreed rooms.", "lm", 24),
        ("Fit skirting in the agreed rooms: 24 linear metres.", "lm", 24),
        ("Fit skirting in the agreed rooms, 24 m.", "lm", 24),
    ],
)
def test_the_size_a_line_states_is_kept(line, unit, stated):
    row = _row(line, stated, unit)

    leave_unmarked_rooms_empty([row], line)

    assert row.QUANTITY == stated


def test_the_stated_area_replaces_a_sum_of_every_room():
    line = "Lay laminate in the agreed rooms, 24 square metres."
    row = _row(line, 70.36)

    leave_unmarked_rooms_empty([row], line)

    assert (row.QUANTITY, row.ClientTotalCost) == (24, 48)
    assert row.NeedsReview and row.ReviewReason.startswith("Check the quantity:")


@pytest.mark.parametrize(
    "line",
    [
        "Paint the walls in every room, colours to be agreed.",
        "Confirm the room sizes before ordering.",
        "Fit skirting in each room, finish to be confirmed.",
    ],
)
def test_a_choice_that_is_not_about_the_rooms_changes_nothing(line):
    row = _row(line)

    leave_unmarked_rooms_empty([row], line)

    assert row.QUANTITY == 70.36
