from __future__ import annotations

import pytest

from app.services.area_counts import leave_area_counts_empty
from app.tests.test_socket_count import _row

KIT = "Water UFH, standard, low profile, incl boards"


def test_a_floor_area_is_not_a_number_of_kits():
    line = "Wet underfloor heating to the extension (about 61 m²)."
    rows = [_row(KIT, unit="No.", quantity=61, snippet=line)]

    leave_area_counts_empty(rows)

    assert (rows[0].QUANTITY, rows[0].ClientTotalCost) == (0, 0)
    assert rows[0].NeedsReview
    assert rows[0].ReviewReason.startswith("Needs count:")


@pytest.mark.parametrize(
    ("unit", "quantity", "line"),
    [
        ("No.", 4, "Fit 4 doors."),
        ("No.", 2, "Fit 2 rooflights over the 61 m² extension."),
        ("No.", 1, "One shower tray, 1 m²."),
        ("m²", 61, "Underfloor heating, 61 m²."),
        ("No.", 12, "Lay 12 m² of decking on 12 posts."),
    ],
)
def test_real_counts_and_areas_stay(unit, quantity, line):
    rows = [_row(KIT, unit=unit, quantity=quantity, snippet=line)]

    leave_area_counts_empty(rows)

    assert rows[0].QUANTITY == quantity
