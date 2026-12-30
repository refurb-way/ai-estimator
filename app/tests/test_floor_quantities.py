from types import SimpleNamespace

from app.schemas import CandidateRow, PreviewMatchedRow
from app.services.matcher import _floor_hint, _named_room_floor
from app.services.strip_extras import mark_optional_wall_tiling


def _row(name, area, snippet):
    return PreviewMatchedRow(
        INSIDEQUOTESGUID=name,
        WORKGUID=name,
        WorkName=name,
        Unit="m²",
        QUANTITY=0,
        WorkQTYforNorm=1,
        PROFIT=20,
        LabourMarkup=15,
        MaterialMarkup=10,
        NeedsReview=True,
        ClientCostPerUnit=1,
        ClientTotalCost=0,
        Confidence=0.9,
        AREA=area,
        SourceSnippet=snippet,
    )


def test_a_stripping_work_takes_the_floor_from_the_line_that_asked():
    assert (
        _floor_hint("Tiles stripping", "Remove the existing floor finishes.") == "floor"
    )
    assert _floor_hint("Tiles stripping", "Remove floor and wall finishes.") == ""
    assert _floor_hint("Tiles stripping", "Strip the tiles.") == ""
    assert _floor_hint("Wall paper stripping", "Protect the floor and strip.") == ""


def test_floor_and_wall_tiling_is_optional_when_only_floor_tiles_are_asked():
    line = "Install the WC, lay floor tiles and decorate."
    floor = _row("Floor tiling, standard tiles", "New WC", line)
    both = _row("Floor and wall tiling, large format", "New WC", line)

    mark_optional_wall_tiling([floor, both])

    assert floor.Confidence == 0.9
    assert both.Confidence < 0.75 and both.ReviewReason.startswith("Optional:")


def test_wall_tiling_stays_when_walls_are_asked_or_the_room_differs():
    floor = _row("Floor tiling, standard tiles", "WC", "Lay floor tiles.")
    walls = _row("Floor and walls tiling", "WC", "Tile the floor and walls.")
    elsewhere = _row("Floor and walls tiling", "Bathroom", "Lay floor tiles.")

    mark_optional_wall_tiling([floor, walls, elsewhere])

    assert walls.Confidence == 0.9 and elsewhere.Confidence == 0.9


def test_a_floor_work_takes_the_area_of_the_one_room_it_names():
    rooms = [
        SimpleNamespace(name="Kitchen/Breakfast Room", area_m2=11.95),
        SimpleNamespace(name="Bedroom", area_m2=12.73),
        SimpleNamespace(name="Principal Bedroom", area_m2=16.28),
        SimpleNamespace(name="Bedroom/Study", area_m2=5.36),
    ]
    scope = SimpleNamespace(room_takeoff=rooms)
    work = CandidateRow.model_construct(WorkName="Tiles stripping", Unit="m²")
    line = "Remove the existing floor finishes."

    def area(place, candidate=work, snippet=line):
        found = _named_room_floor(candidate, place, snippet, scope)
        return found.quantity if found else None

    assert area("Kitchen") == 11.95
    assert area("Bedroom") == 12.73
    assert area("New WC (utility room)") is None
    assert area("Agreed rooms") is None
    assert area("Living room") is None
    assert area("Kitchen", snippet="Remove floor and wall finishes.") is None
    walls = CandidateRow.model_construct(WorkName="Floor and wall tiling", Unit="m²")
    assert area("Kitchen", candidate=walls) is None
