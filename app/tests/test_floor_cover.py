from __future__ import annotations

import pytest

from app.schemas import CandidateRow, PreviewMatchedRow, PreviewUnmatchedItem
from app.services.floor_cover import keep_unnamed_floor_covering

SCOPE = """3. Flooring
• Remove the existing flooring in the agreed rooms.
• Prepare the subfloor and install replacement flooring in the agreed rooms.
• Replace skirting boards in those rooms."""


def _work(code: str, name: str, **extra) -> CandidateRow:
    return CandidateRow(
        INSIDEQUOTESGUID=f"row-{code}",
        WorkName=name,
        Unit="m²",
        WorkLabourCost=10,
        WorkMatCost=5,
        **extra,
    )


WORKS = [
    _work("strip-carpet", "Carpet & underlay stripping"),
    _work("strip-laminate", "Laminate floor stripping"),
    _work("boards-out", "Floor boards  removal"),
    _work("engineered", "Hard/engineered wood floor install, glued"),
    _work("laminate", "Laminate (click system) floor install (Client supply)"),
    _work("chipboard", "Board up with chipboard (T&G 18mm, glued)"),
]


def _row(
    code: str, name: str, confidence: float, *, quantity: float = 0, source: str = ""
) -> PreviewMatchedRow:
    return PreviewMatchedRow(
        INSIDEQUOTESGUID=f"row-{code}",
        WorkName=name,
        Unit="m²",
        AREA="Agreed rooms",
        QUANTITY=quantity,
        PROFIT=20,
        LabourMarkup=15,
        MaterialMarkup=10,
        WorkLabourCost=10,
        WorkMatCost=5,
        WorkOtherCost=0,
        WorkQTYforNorm=1,
        ClientCostPerUnit=20,
        ClientTotalCost=20 * quantity,
        Confidence=confidence,
        NeedsReview=confidence < 0.9,
        SourceSnippet=source,
    )


def test_adds_one_covering_work_for_each_open_request_and_ticks_it():
    subfloor = _row(
        "chipboard",
        "Board up with chipboard (T&G 18mm, glued)",
        0.62,
        source="• Prepare the subfloor and install replacement flooring in the agreed rooms.",
    )
    rows = [_row("boards-out", "Floor boards  removal", 0.73), subfloor]

    added = keep_unnamed_floor_covering(rows, [], SCOPE, WORKS)

    assert [row.INSIDEQUOTESGUID for row in added] == [
        "row-strip-laminate",
        "row-laminate",
    ]
    for row in added:
        assert (row.QUANTITY, row.Confidence, row.NeedsReview) == (0, 0.75, True)
        assert row.ReviewReason.startswith("Needs measurement:")
        assert "not stated" in row.ReviewReason
    assert added[1].AREA == "Agreed rooms"
    # The model's own doubtful picks are left as they were.
    assert [row.Confidence for row in rows[:2]] == [0.73, 0.62]


def test_ticks_the_models_doubtful_covering_instead_of_adding_a_second_one():
    rows = [
        _row(
            "engineered", "Hard/engineered wood floor install, glued", 0.62, quantity=70
        )
    ]

    added = keep_unnamed_floor_covering(
        rows, [], "Install new flooring throughout.", WORKS
    )

    assert added == []
    assert rows[0].Confidence == 0.75
    assert rows[0].ReviewReason.startswith("Check the flooring type:")


def test_an_added_work_takes_its_line_off_the_unmatched_list():
    unmatched = [
        PreviewUnmatchedItem(
            source_text="•  Remove the existing floor finishes.", reason="no row"
        ),
        PreviewUnmatchedItem(source_text="Build two wardrobes.", reason="no row"),
    ]

    keep_unnamed_floor_covering(
        [], unmatched, "• Remove the existing floor finishes.", WORKS
    )

    assert [item.source_text for item in unmatched] == ["Build two wardrobes."]


@pytest.mark.parametrize(
    "scope",
    [
        "Install engineered wood flooring in the hall.",
        "Remove the existing carpet flooring.",
        "Master bedroom: exclude floor replacement.",
        "Do not install new flooring in the kitchen.",
        "New flooring will be fitted by others.",
        "Please separate flooring supply from installation costs.",
        "Kitchen flooring and its installation sequence will need coordinating.",
        "Identify any damaged flooring, and price repairs separately.",
        "Protect the existing flooring.",
    ],
)
def test_adds_nothing_when_the_kind_is_named_or_no_work_is_asked(scope):
    rows: list[PreviewMatchedRow] = []

    assert keep_unnamed_floor_covering(rows, [], scope, WORKS) == []
    assert rows == []


def test_keeps_the_models_confident_picks():
    rows = [
        _row("boards-out", "Floor boards  removal", 0.9),
        _row("engineered", "Hard/engineered wood floor install, glued", 0.95),
    ]

    assert keep_unnamed_floor_covering(rows, [], SCOPE, WORKS) == []
    assert [row.Confidence for row in rows] == [0.9, 0.95]


def test_does_not_guess_between_several_works_it_has_no_preference_for():
    works = [
        _work("engineered", "Hard/engineered wood floor install, glued"),
        _work("chevron", "Hard/engineered wood floor install - chevron"),
    ]

    assert keep_unnamed_floor_covering([], [], "Install new flooring.", works) == []
    assert (
        keep_unnamed_floor_covering([], [], "Install new flooring.", works[:1])[
            0
        ].INSIDEQUOTESGUID
        == "row-engineered"
    )


def test_an_added_work_takes_the_floor_area_its_line_states():
    (row,) = keep_unnamed_floor_covering(
        [], [], "• Replace the flooring in the hallway, 20 m².", WORKS
    )
    assert row.QUANTITY == 20
    assert row.ClientTotalCost > 0
    assert row.ReviewReason.startswith("Check the flooring type")


def test_a_line_the_model_quotes_without_its_area_also_leaves_the_unmatched_list():
    unmatched = [
        PreviewUnmatchedItem(
            source_text="Replace the flooring in the hallway", reason="kind not stated"
        )
    ]
    keep_unnamed_floor_covering(
        [], unmatched, "• Replace the flooring in the hallway, 20 m².", WORKS
    )
    assert unmatched == []


def test_a_line_another_floor_work_answers_is_not_priced_twice():
    scope = (
        "- Remove the existing floor finishes.\n"
        "- Remove the existing flooring in the agreed rooms."
    )
    tiles = _row(
        "tiles",
        "Tiles stripping",
        0.83,
        quantity=12,
        source="- Remove the existing floor finishes.",
    )
    rows = [tiles]

    added = keep_unnamed_floor_covering(rows, [], scope, WORKS)

    assert [row.SourceSnippet for row in added] == [
        "- Remove the existing flooring in the agreed rooms"
    ]
    assert keep_unnamed_floor_covering([tiles], [], tiles.SourceSnippet, WORKS) == []


def test_the_models_doubtful_stripping_is_ticked_instead_of_adding_laminate():
    line = "- Remove the existing floor finishes."
    tiles = _row("tiles", "Tiles stripping", 0.7, quantity=12, source=line)

    assert keep_unnamed_floor_covering([tiles], [], line, WORKS) == []
    assert tiles.Confidence == 0.75
    assert tiles.ReviewReason.startswith("Check the flooring type:")


def test_a_weak_stripping_pick_does_not_answer_the_line():
    line = "- Remove the existing floor finishes."
    tiles = _row("tiles", "Tiles stripping", 0.4, quantity=12, source=line)

    added = keep_unnamed_floor_covering([tiles], [], line, WORKS)

    assert [row.INSIDEQUOTESGUID for row in added] == ["row-strip-laminate"]
    assert tiles.Confidence == 0.4


def _added_for(line):
    added = keep_unnamed_floor_covering([], [], line, WORKS)
    return [row.INSIDEQUOTESGUID for row in added]


@pytest.mark.parametrize(
    "line",
    [
        "Uplift and dispose of the existing flooring.",
        "Existing flooring to be removed.",
        "Removal of existing floor coverings.",
    ],
)
def test_a_removal_worded_differently_is_priced(line):
    assert _added_for(line) == ["row-strip-laminate"]


@pytest.mark.parametrize(
    "line",
    [
        "New flooring throughout.",
        "Kitchen: new flooring",
        "Replacement flooring to the hallway.",
        "Installation of new flooring.",
        "New floor coverings to be fitted.",
        "Prepare the floor before laying new flooring.",
        "Install underlay and flooring.",
        "Install new skirting and flooring.",
    ],
)
def test_a_new_floor_worded_differently_is_priced(line):
    assert _added_for(line) == ["row-laminate"]


@pytest.mark.parametrize(
    "line",
    [
        "Install underfloor heating beneath the new floor finishes.",
        "Fit threshold strips between the flooring types.",
        "Replace the skirting after the flooring.",
        "Install new doors to suit the flooring.",
        "Run the pipework before the flooring is laid.",
        "Client will lay the new flooring.",
        "Client to supply and fit the flooring.",
        "New flooring to be laid by the client.",
        "I will fit the new flooring myself.",
        "Install porcelain flooring.",
        "Install new Karndean flooring.",
        "Fit new bamboo flooring.",
        "Price the job without any new flooring.",
        "New finish flooring is supplied and installed by others",
        "Please separate flooring supply from installation costs so we can compare options",
    ],
)
def test_no_floor_covering_is_assumed_beside_other_work(line):
    assert _added_for(line) == []
