import pytest

from app.schemas import CandidateRow, PreviewMatchedRow, PreviewUnmatchedItem
from app.services.named_layers import (
    add_flat_roof_waterproofing,
    add_roof_flashing,
    tick_named_layers,
)

FLOOR = "New ground floor construction: structural floor, PIR insulation, underfloor heating and screed."
ROOF = "New flat roof: timber joists, decking, insulation and waterproofing."


def _row(name, line, confidence=0.65, quantity=28.88):
    return PreviewMatchedRow(
        INSIDEQUOTESGUID=name,
        WORKGUID=name,
        WorkName=name,
        Unit="m²",
        QUANTITY=quantity,
        WorkQTYforNorm=1,
        PROFIT=20,
        LabourMarkup=15,
        MaterialMarkup=10,
        NeedsReview=True,
        ClientCostPerUnit=1,
        ClientTotalCost=quantity,
        Confidence=confidence,
        SourceSnippet=line,
    )


def test_a_layer_the_line_names_is_ticked_and_flagged():
    screed = _row("liquid screed, 50mm (small area up to 40 m2)", FLOOR, 0.72)
    insulation = _row("Insulate concrete floor (PIR 100mm)", FLOOR)
    membrane = _row("Single ply membrane", ROOF, 0.62, quantity=0)

    tick_named_layers([screed, insulation, membrane])

    assert [r.Confidence for r in (screed, insulation, membrane)] == [0.75] * 3
    assert screed.ReviewReason.startswith("Check the type:")
    assert membrane.ReviewReason.startswith("Needs measurement:")


def test_other_doubtful_rows_stay_unticked():
    structure = _row("Floor structure", FLOOR, 0.64)
    weak = _row("Single ply membrane", ROOF, 0.4)
    grp = _row("Single ply membrane", "New flat roof with GRP waterproofing.")
    excluded = _row("liquid screed, 50mm", "No new screed is required.")
    other_screed = _row("liquid screed, 50mm", "Lay a sand and cement screed.")
    under = _row("liquid screed, 50mm", "Pipes to go under screed by others.")

    rows = [structure, weak, grp, excluded, other_screed, under]
    before = [row.Confidence for row in rows]
    tick_named_layers(rows)

    assert [row.Confidence for row in rows] == before


def test_one_tick_for_one_line():
    sure = _row("Sand & cement screed, 65-75mm", FLOOR, 0.9)
    second = _row("Sand & cement screed, 65-75mm (big area over 100 m2)", FLOOR)

    tick_named_layers([sure, second])

    assert second.Confidence == 0.65


def test_a_layer_taken_out_or_under_another_floor_is_not_ticked():
    screed = _row("liquid screed, 50mm", "Remove the old floor finishes and screed.")
    kept = _row("liquid screed, 50mm", "Retain the existing screed.")
    insulation = _row(
        "Insulate concrete floor (PIR 100mm)", "Insulate the timber floor."
    )
    membrane = _row("Single ply membrane", "Strip the flat roof waterproofing.")

    rows = [screed, kept, insulation, membrane]
    tick_named_layers(rows)

    assert [row.Confidence for row in rows] == [0.65] * 4


WORKS = [
    CandidateRow(
        INSIDEQUOTESGUID=f"row-{name}",
        WorkName=name,
        Unit="m²",
        WorkLabourCost=10,
        WorkMatCost=5,
    )
    for name in ("GRP flat-roof weathering system", "Single ply membrane")
]
NEW_ROOF = (
    "- New flat roof of 18 m²: timber joists, decking, insulation and waterproofing."
)


def test_waterproofing_the_model_did_not_pick_is_added_and_flagged():
    unmatched = [
        PreviewUnmatchedItem(source_text="waterproofing", reason="no match"),
        PreviewUnmatchedItem(source_text="damp proof membrane", reason="no match"),
    ]
    rows = []

    added = add_flat_roof_waterproofing(rows, unmatched, NEW_ROOF, WORKS)

    assert [(r.WorkName, r.QUANTITY, r.Confidence) for r in added] == [
        ("Single ply membrane", 18, 0.75)
    ]
    assert rows == added and added[0].ReviewReason.startswith("Check the type:")
    assert [item.source_text for item in unmatched] == ["damp proof membrane"]


def test_the_models_own_doubtful_membrane_is_ticked_not_doubled():
    rows = [_row("Single ply membrane", NEW_ROOF, 0.5)]

    assert add_flat_roof_waterproofing(rows, [], NEW_ROOF, WORKS) == []
    assert [r.Confidence for r in rows] == [0.75]


@pytest.mark.parametrize(
    "scope",
    [
        "New flat roof with GRP waterproofing.",
        "Repair the flat roof waterproofing.",
        "Flat roof waterproofing by others.",
        "New flat roof: joists and decking only.",
        "Waterproofing to the bathroom floor.",
    ],
)
def test_no_waterproofing_is_assumed_for_other_roof_lines(scope):
    rows = []

    assert add_flat_roof_waterproofing(rows, [], scope, WORKS) == []
    assert rows == []


SCREED_WORK = "Sand & cement screed, 65-75mm"
INSULATION_WORK = "Insulate concrete floor (PIR 100mm)"


def _is_ticked_for(work, line):
    row = _row(work, line)
    tick_named_layers([row])
    return row.Confidence == 0.75


@pytest.mark.parametrize(
    "line",
    [
        "New floor build-up with insulation, no screed.",
        "Lay the new floor without screed.",
        "Screed is omitted from this price.",
        "The screed is already laid; tile onto it.",
        "Make good the screed where walls are removed.",
        "Patch repair the screed.",
        "The old screed is to be broken out.",
        "Screed to be removed and carted away.",
        "Apply a latex self-levelling screed.",
        "Moisture test the screed before tiling.",
        "insulation and screed are separate items",
    ],
)
def test_a_screed_line_that_asks_for_no_new_screed_stays_unticked(line):
    assert not _is_ticked_for(SCREED_WORK, line)


@pytest.mark.parametrize(
    "line",
    [
        "Build up the new floor: PIR insulation, underfloor heating and screed",
        "Break out the old concrete, then lay insulation and screed.",
        "Remove the old floor finishes and lay new screed.",
        "Floor build-up: insulation, screed and testing of the UFH.",
        "Lay screed with sealed perimeter joints.",
    ],
)
def test_a_screed_line_that_asks_for_screed_is_ticked(line):
    assert _is_ticked_for(SCREED_WORK, line)


@pytest.mark.parametrize(
    "line",
    [
        "Insulate the external walls on the ground floor.",
        "Insulate the loft floor.",
        "Insulate beneath the living-room and hallway floors",
        "Insulate the suspended floor.",
        "No floor insulation is needed.",
        "Floor works without insulation.",
        "Wall insulation to the first floor bedrooms.",
        "wall insulation is priced separately",
    ],
)
def test_insulation_of_something_else_does_not_tick_the_concrete_floor(line):
    assert not _is_ticked_for(INSULATION_WORK, line)


@pytest.mark.parametrize(
    "line",
    [
        "Insulate the ground floor.",
        "Install 100mm PIR insulation to the ground floor.",
        "Insulate the walls and floor of the extension.",
        "Floor insulation and new cavity walls.",
        "Floor insulation to the extension.",
    ],
)
def test_ground_floor_insulation_is_ticked(line):
    assert _is_ticked_for(INSULATION_WORK, line)


@pytest.mark.parametrize(
    "line",
    [
        "No waterproofing to the flat roof.",
        "Flat roof waterproofing is omitted.",
        "The flat roof waterproofing is already complete.",
        "Flat roof built without waterproofing.",
        "Survey the flat roof waterproofing.",
        "Fix the leak in the flat roof waterproofing.",
        "Strip the flat roof waterproofing.",
        "Make good the existing flat roof waterproofing.",
        "Cut through the flat roof waterproofing for the flue and seal.",
    ],
)
def test_no_new_roof_covering_is_assumed_or_ticked(line):
    rows = []

    assert add_flat_roof_waterproofing(rows, [], line, WORKS) == []
    assert not _is_ticked_for("Single ply membrane", line)


@pytest.mark.parametrize(
    ("line", "area"),
    [
        ("New flat roof over the existing kitchen with waterproofing.", 0),
        ("Build a new flat-roof to the extension, including waterproofing.", 0),
        ("New flat roof, water-proofed.", 0),
        (
            "Remove the existing flat roof and build a new flat roof with waterproofing.",
            0,
        ),
        (
            "Strip the flat roof covering and provide new waterproofing to the flat roof.",
            0,
        ),
        ("New flat roof with waterproofing, including testing of outlets.", 0),
        ("New flat roof of 18 square metres with waterproofing.", 18),
        ("New flat roof (1,200 m²) with waterproofing.", 1200),
        ("New flat roof of 28,88 m² with waterproofing.", 28.88),
        ("New flat roof with a 2 m² rooflight and waterproofing.", 0),
    ],
)
def test_a_new_roof_worded_differently_gets_its_waterproofing(line, area):
    added = add_flat_roof_waterproofing([], [], line, WORKS)

    assert [row.QUANTITY for row in added] == [area]


FLASHINGS = [
    CandidateRow(
        INSIDEQUOTESGUID=f"row-{name}",
        WorkName=name,
        Unit="lm",
        WorkLabourCost=10,
        WorkMatCost=5,
    )
    for name in (
        "Lead flashing install, straight (m)",
        "Step flashing roof to wall",
    )
]


def test_flashings_asked_for_a_new_roof_are_added_to_be_measured():
    line = "- Fascias, trims, flashings, gutter and downpipes to the new roof."
    rows = []

    added = add_roof_flashing(rows, [], line, FLASHINGS)

    assert [(r.WorkName, r.QUANTITY, r.Confidence) for r in added] == [
        ("Step flashing roof to wall", 0, 0.75)
    ]
    assert rows == added and added[0].ReviewReason.startswith("Needs measurement:")


def test_a_flashing_the_draft_already_has_is_not_doubled():
    rows = [_row("Step flashing roof to wall", "Flashings to the new roof.", 0.6)]

    assert add_roof_flashing(rows, [], "Flashings to the new roof.", FLASHINGS) == []


@pytest.mark.parametrize(
    "line",
    [
        "Supply and install a sun tunnel through the new roof, with flashing.",
        "Fit a rooflight to the flat roof, including flashings.",
        "Flashing around the flue through the new roof.",
        "Repair the flashing to the extension roof.",
        "Remove the flashings from the flat roof.",
        "New roof without flashings.",
        "Flashings to the new roof are by others.",
        "Lead flashing to the porch.",
    ],
)
def test_no_flashing_is_assumed_for_other_lines(line):
    assert add_roof_flashing([], [], line, FLASHINGS) == []


def test_a_sun_tunnels_own_flashing_is_not_the_roofs():
    rows = [
        _row("VELUX Sun Tunnel supply and install, incl. flashing", "A sun tunnel.")
    ]

    added = add_roof_flashing(rows, [], "Flashings to the new roof.", FLASHINGS)

    assert [r.WorkName for r in added] == ["Step flashing roof to wall"]
