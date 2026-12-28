from __future__ import annotations

from app.services.matcher import _build_duplicate_flags
from app.tests.test_socket_count import _row


def _strip(guid: str, area: str):
    row = _row("Laminate floor stripping", unit="m²", quantity=0, area=area)
    row.INSIDEQUOTESGUID = guid
    row.MatchedSectionKey = "demolition"
    return row


def test_one_work_in_two_named_rooms_is_not_a_duplicate():
    assert not _build_duplicate_flags(
        [_strip("catalog-1", "Kitchen"), _strip("catalog-1#2", "Hallway")]
    )


def test_one_work_twice_in_the_same_room_is_still_asked_about():
    assert _build_duplicate_flags(
        [_strip("catalog-1", "Kitchen"), _strip("catalog-1#2", "Kitchen")]
    )
