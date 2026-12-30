"""Rooms the client has not marked yet have no size.

"Remove the existing flooring in the agreed rooms" names no room: which rooms those are is decided later. The model
filled such lines with the sum of every room in the schedule, the one the letter excludes included. A measured row for
an unmarked set of rooms keeps its place in the draft, but keeps a quantity only when its line states that area or
length itself, or names the rooms.
"""

from __future__ import annotations

import re

from app.schemas import PreviewMatchedRow
from app.services.calculator import calculate_client_total_cost

UNMARKED_REASON = "Needs measurement: the rooms are not marked yet. Enter the quantity once they are agreed."
STATED_REASON = "Check the quantity: it is the figure the line states. Check it covers the rooms meant."


def _pattern(text: str) -> re.Pattern:
    return re.compile(text, re.IGNORECASE)


_UNMARKED = _pattern(
    r"\b(?:agreed|selected|chosen)\s+rooms?\b"
    r"|\brooms?(?:\s+and(?:\s+floor)?\s+areas)?(?:\s+(?:are|is|will|have|has|been|be|still|yet|not|to))*"
    r"\s+(?:agreed|selected|chosen|confirmed|marked|decided|specified|advised)\b"
    r"|\brooms?\s+(?:tbc|tbd|tba)\b"
    r"|\b(?:agree|select|choose|confirm|mark|decide)\s+(?:on\s+)?"
    r"(?:which\s+rooms?\b|the\s+rooms?\b(?:\s+\w+){0,2}?\s+later\b)"
)
# "Those rooms" points back at the unmarked set only where the scope has one.
_BACK_REFERENCE = _pattern(r"\b(?:those|these)\s+rooms?\b")
# What follows names rooms or sizes that are NOT part of the work.
_EXCLUDED = _pattern(
    r"\b(?:except|excluding|apart\s+from|other\s+than|but\s+not|not\s+including)\b.*"
)
_NAMED_ROOM = _pattern(
    r"\b(?:kitchen|bedroom|bathroom|ensuite|en-suite|wc|toilet|lounge|living|dining|reception|hall|hallway|landing|"
    r"study|utility|office|loft)\b"
)
_NUMBER = r"(\d+(?:,\d{3})*(?:\.\d+|,\d{1,2}(?!\d))?)"
_AREA = _pattern(
    _NUMBER
    + r"\s*(?:m²|m2\b|sqm\b|sq\.?\s*m(?:etres?|eters?)?\b|square\s+met(?:re|er)s?\b)"
)
# A length that can only be the quantity of the work.
_LENGTH = _pattern(
    _NUMBER
    + r"\s*(?:lm\b|linear\s+(?:m\b|met(?:re|er)s?\b)"
    + r"|(?:m\b|met(?:re|er)s?\b)(?=\s+(?:of\b|run\b|in\s+(?:total|all)\b|total\b)))"
)
# "24 m" may be the quantity or a dimension, so it can confirm a row's figure but never set it.
_BARE_LENGTH = _pattern(
    _NUMBER + r"\s*(?:m\b|met(?:re|er)s?\b)(?!\s*(?:long|high|wide|thick|deep|x\b|×))"
)
_PER_ROOM = _pattern(r"\beach\b|\bper\s+room\b")
_AREA_UNITS = {"m²", "m2"}
_LENGTH_UNITS = {"lm", "m"}


def _value(number: str) -> float:
    if re.fullmatch(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?", number):
        number = number.replace(",", "")
    return float(number.replace(",", "."))


def leave_unmarked_rooms_empty(rows: list[PreviewMatchedRow], scope_text: str) -> None:
    """Keep a measured row for rooms still to be marked only at a size its line states; else 0, to be measured."""
    has_unmarked_set = bool(_UNMARKED.search(scope_text))
    for row in rows:
        line = row.SourceSnippet or ""
        if row.Unit not in _AREA_UNITS | _LENGTH_UNITS or not row.QUANTITY:
            continue
        if not (
            _UNMARKED.search(line)
            or (has_unmarked_set and _BACK_REFERENCE.search(line))
        ):
            continue
        included = _EXCLUDED.sub("", line)
        if _NAMED_ROOM.search(included):
            continue
        area = row.Unit in _AREA_UNITS
        stated = [_value(n) for n in (_AREA if area else _LENGTH).findall(included)]
        confirming = stated + (
            [] if area else [_value(n) for n in _BARE_LENGTH.findall(included)]
        )
        if any(abs(value - row.QUANTITY) < 0.01 for value in confirming):
            continue
        if len(stated) == 1 and not _PER_ROOM.search(included):
            row.QUANTITY = stated[0]
            row.ReviewReason = STATED_REASON
        else:
            # The note that the kind of flooring is not stated still has to reach the person.
            kept = row.ReviewReason or ""
            row.ReviewReason = (
                f"{UNMARKED_REASON} {kept}"
                if "floor" in kept.lower()
                else UNMARKED_REASON
            )
            row.QUANTITY = 0
        row.ClientTotalCost = calculate_client_total_cost(
            row.QUANTITY, row.ClientCostPerUnit
        )
        row.NeedsReview = True
