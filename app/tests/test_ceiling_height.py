import pytest
from pydantic import ValidationError

from app.api.document_analysis import _coerce_rooms, plausible_ceiling_height
from app.schemas import ExtractedRoom
from app.services.scope_takeoff import (
    _estimate_room_wall_finish_area,
    _sum_estimated_wall_finish_area,
)


def room(**extra):
    return ExtractedRoom(
        level="Ground Floor",
        name="Reception",
        width_m=5.0,
        length_m=4.0,
        area_m2=20.0,
        **extra,
    )


class TestPlausibleCeilingHeight:
    @pytest.mark.parametrize(
        "raw,expected",
        [(3.06, 3.06), ("2.7", 2.7), (2.4, 2.4), (1.8, 1.8), (6.0, 6.0), (3.056, 3.06)],
    )
    def test_a_height_in_the_range_of_real_ceilings_is_kept(self, raw, expected):
        assert plausible_ceiling_height(raw) == expected

    @pytest.mark.parametrize("raw", [None, "", "abc", 0, -2.4, 1.5, 6.5, 2400, 306])
    def test_a_misread_is_dropped_not_trusted(self, raw):
        """2400 is millimetres, 306 centimetres, 1.5 a bench: none of them is a ceiling in metres."""
        assert plausible_ceiling_height(raw) is None


class TestReadingRooms:
    def test_a_printed_height_travels_with_its_own_room_only(self):
        rooms = _coerce_rooms(
            [
                {
                    "name": "Reception",
                    "width_m": 5.17,
                    "length_m": 4.65,
                    "ceiling_height_m": 3.06,
                },
                {"name": "Bedroom", "width_m": 4.33, "length_m": 2.94},
                {
                    "name": "Hall",
                    "width_m": 1.2,
                    "length_m": 3.0,
                    "ceiling_height_m": 2400,
                },
            ]
        )
        heights = {r.name: r.ceiling_height_m for r in rooms}
        assert heights == {"Reception": 3.06, "Bedroom": None, "Hall": None}


class TestSchema:
    def test_the_height_is_optional_and_must_be_positive(self):
        assert room().ceiling_height_m is None
        assert room(ceiling_height_m=3.06).ceiling_height_m == 3.06
        with pytest.raises(ValidationError):
            room(ceiling_height_m=0)


class TestWallAreaUsesThePrintedHeight:
    def test_a_printed_height_replaces_the_assumed_one(self):
        assumed = _estimate_room_wall_finish_area(room())
        printed = _estimate_room_wall_finish_area(room(ceiling_height_m=3.0))
        assert printed > assumed
        # the assumed height for a ground-floor room is 2.4 m, so 3.0 m gives exactly 3.0/2.4 as much wall
        assert printed == pytest.approx(assumed * 3.0 / 2.4, rel=0.01)

    def test_the_sum_over_rooms_mixes_printed_and_assumed_heights(self):
        both = _sum_estimated_wall_finish_area([room(ceiling_height_m=3.0), room()])
        assert both == pytest.approx(
            _estimate_room_wall_finish_area(room(ceiling_height_m=3.0))
            + _estimate_room_wall_finish_area(room()),
            abs=0.02,
        )
