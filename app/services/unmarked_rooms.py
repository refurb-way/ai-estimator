"""Rooms the client has not marked yet have no size.

"Remove the existing flooring in the agreed rooms" names no room: which rooms those are is decided later. The model
filled such lines with the sum of every room in the schedule, the one the letter excludes included. A measured row for
an unmarked set of rooms keeps its place in the draft with no quantity, unless its line states one or names the rooms.
"""

from __future__ import annotations

import re

from app.schemas import PreviewMatchedRow
from app.services.calculator import calculate_client_total_cost

UNMARKED_REASON = "Needs measurement: the rooms are not marked yet. Enter the quantity once they are agreed."
_UNMARKED = re.compile(
    r"\b(?:agreed|selected)\s+rooms?\b|\brooms?\s+(?:still\s+)?to\s+be\s+(?:agreed|confirmed|marked)\b",
    re.IGNORECASE,
)
# "Those rooms" points back at the unmarked set only where the scope has one.
_BACK_REFERENCE = re.compile(r"\b(?:those|these)\s+rooms?\b", re.IGNORECASE)
_NAMED_ROOM = re.compile(
    r"\b(?:kitchen|bedroom|bathroom|ensuite|en-suite|wc|toilet|lounge|living|dining|reception|hall|hallway|landing|"
    r"study|utility|office|loft)\b",
    re.IGNORECASE,
)
_STATED_SIZE = re.compile(
    r"\d(?:[.,]\d+)?\s*(?:m²|m2|sq\.?\s*m|sqm|lm|linear\s+met|m\b)", re.IGNORECASE
)
_MEASURED_UNITS = {"m²", "m2", "lm", "m"}


def leave_unmarked_rooms_empty(rows: list[PreviewMatchedRow], scope_text: str) -> None:
    """Set the quantity of a measured row for rooms still to be marked to 0, flagged for measurement."""
    has_unmarked_set = bool(_UNMARKED.search(scope_text))
    for row in rows:
        line = row.SourceSnippet or ""
        if row.Unit not in _MEASURED_UNITS or not row.QUANTITY:
            continue
        if not (
            _UNMARKED.search(line)
            or (has_unmarked_set and _BACK_REFERENCE.search(line))
        ):
            continue
        if _NAMED_ROOM.search(line) or _STATED_SIZE.search(line):
            continue
        # The note that the kind of flooring is not stated still has to reach the person.
        kept = row.ReviewReason or ""
        row.ReviewReason = (
            f"{UNMARKED_REASON} {kept}" if "floor" in kept.lower() else UNMARKED_REASON
        )
        row.QUANTITY = 0
        row.ClientTotalCost = calculate_client_total_cost(0, row.ClientCostPerUnit)
        row.NeedsReview = True
