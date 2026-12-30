from __future__ import annotations

import pytest

from app.services.ufh_summary import count_underfloor_heating_once
from app.tests.test_socket_count import _row

SCREEDED = "Water UFH, standard, under screeded floor"
LOW_PROFILE = "Water UFH, standard, low profile, incl boards"
ELECTRIC = "Electric UFH supply & install (for tiles): boards, mat, thermostat"
SUMMARY = "Wet underfloor heating to the kitchen and extension (about 61 m²), with manifold and commissioning."


def _per_area():
    return [
        _row(SCREEDED, unit="m²", quantity=28.88),
        _row(SCREEDED, unit="m²", quantity=32.5),
    ]


def test_a_line_that_sums_the_floors_is_not_priced_again():
    rows = _per_area() + [_row(LOW_PROFILE, unit="No.", quantity=1, snippet=SUMMARY)]
    count_underfloor_heating_once(rows)
    assert [r.WorkName for r in rows] == [SCREEDED, SCREEDED]
    assert rows[0].NeedsReview
    assert "61 m² underfloor heating line is counted" in rows[0].ReviewReason


@pytest.mark.parametrize(
    "name, snippet",
    [
        # Another floor: the stated area is not what the rows per m² add up to.
        (LOW_PROFILE, "Wet underfloor heating to the first floor (40 m²)."),
        # Another system of the same size.
        (ELECTRIC, "Electric underfloor heating, 61 m²."),
        # Controls state no area.
        (LOW_PROFILE, "Underfloor heating controls."),
    ],
)
def test_other_whole_system_rows_stay(name, snippet):
    rows = _per_area() + [_row(name, unit="No.", quantity=1, snippet=snippet)]
    count_underfloor_heating_once(rows)
    assert len(rows) == 3


def test_a_whole_system_row_alone_stays():
    rows = [_row(LOW_PROFILE, unit="No.", quantity=1, snippet=SUMMARY)]
    count_underfloor_heating_once(rows)
    assert len(rows) == 1


def test_the_floor_area_put_in_as_a_number_of_systems_is_not_priced_again():
    rows = _per_area() + [_row(LOW_PROFILE, unit="No.", quantity=61, snippet=SUMMARY)]
    count_underfloor_heating_once(rows)
    assert [r.WorkName for r in rows] == [SCREEDED, SCREEDED]
