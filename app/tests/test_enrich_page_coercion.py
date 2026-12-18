from __future__ import annotations

from unittest.mock import patch

from app.api import document_analysis as api


def _enrich(raw: dict) -> api.EnrichPageResponse:
    payload = api.EnrichPageRequest(
        page_image_base64="x", page_number=1, source_file="plan.pdf"
    )
    with patch.object(api, "enrich_page_with_vision", return_value=raw):
        return api.enrich_page(payload, None)


def test_text_in_a_numeric_field_does_not_lose_the_page():
    # Both values were written by the model on real drawings and answered 500 for the whole page.
    result = _enrich(
        {
            "rooms": [
                {
                    "name": "Kitchen",
                    "width_m": 4.51,
                    "length_m": "3.61",
                    "floor_level": 1,
                }
            ],
            "dimensions": [
                {"element": "Wall", "width_m": "300mm", "length_m": "1:50 @ A1"}
            ],
            "structural_notes": None,
            "uncertainties": ["scale not stated"],
            "page_type": None,
        }
    )
    room = result.rooms[0]
    assert (room.width_m, room.length_m, room.floor_level) == (4.51, 3.61, "1")
    wall = result.dimensions[0]
    assert (wall.width_m, wall.length_m) == (0.3, None)
    assert result.structural_notes == []
    assert result.uncertainties == ["scale not stated"]
    assert result.page_type == "other"


def test_lengths_are_read_in_metres_or_left_out():
    assert api._metres("3500 mm") == 3.5
    assert api._metres("120cm") == 1.2
    assert api._metres("2.4M") == 2.4
    assert api._metres(2) == 2.0
    for unusable in (None, "", "approx 3m", "4.5 x 3.2", "1:100", 0, -1, True, [3]):
        assert api._metres(unusable) is None
