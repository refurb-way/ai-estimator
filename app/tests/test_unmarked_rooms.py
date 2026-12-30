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
