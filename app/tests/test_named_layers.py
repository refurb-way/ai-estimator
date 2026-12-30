from app.schemas import PreviewMatchedRow
from app.services.named_layers import tick_named_layers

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
