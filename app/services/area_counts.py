"""An area is not a number of things.

A work counted in No. (an underfloor heating kit, a shower tray) came back with the line's floor area as its count:
61 m² of heating became 61 kits, a row of £321,515. Such a count is not known, so it is left for the person to enter.
"""

from __future__ import annotations

import re

from app.schemas import PreviewMatchedRow
from app.services.preview_validator import NEEDS_COUNT_PREFIX, is_counted_unit
from app.services.unmarked_rooms import _AREA, _value

_NUMBER = re.compile(r"\d+(?:,\d{3})*(?:[.,]\d+)?")


def leave_area_counts_empty(rows: list[PreviewMatchedRow]) -> None:
    """Zero, in place, a count that is only the area its own line states."""
    for row in rows:
        if not is_counted_unit(row.Unit) or row.QUANTITY <= 1:
            continue
        line = row.SourceSnippet or ""
        areas = [m for m in _AREA.finditer(line) if _value(m.group(1)) == row.QUANTITY]
        if not areas:
            continue
        # "12 m² of decking on 12 posts": the line gives the figure as a count too.
        area_at = {m.start(1) for m in areas}
        if any(
            _value(m.group(0)) == row.QUANTITY and m.start() not in area_at
            for m in _NUMBER.finditer(line)
        ):
            continue
        row.QUANTITY = 0
        row.ClientTotalCost = 0
        row.NeedsReview = True
        row.ReviewReason = (
            f"{NEEDS_COUNT_PREFIX} the line gives an area ({areas[0].group(1)} m²), not a number of these. "
            "Enter how many are needed."
        )
