"""One underfloor heating system is priced once.

A letter states the system twice: room by room, with each floor's area, and again in a line that sums them ("wet
underfloor heating to the kitchen and extension, about 61 m², with manifold and commissioning"). The summing line came
back as a second, whole-system work beside the rows priced per m².
"""

from __future__ import annotations

import re

from app.schemas import PreviewMatchedRow

_UFH_WORK = re.compile(r"under[\s-]?floor\s+heating|\bufh\b", re.IGNORECASE)
_STATED_AREA = re.compile(r"(\d+(?:[.,]\d+)?)\s*(?:m²|m2\b|sq\.?\s*m)", re.IGNORECASE)
_PER_AREA_UNITS = {"m²", "m2"}
# "About 61 m²" for floors of 28.88 and 32.5 m²: a rounded total, not another floor.
_SAME_AREA = 0.1


def _is_electric(row: PreviewMatchedRow) -> bool:
    return "electric" in row.WorkName.lower()


def count_underfloor_heating_once(rows: list[PreviewMatchedRow]) -> None:
    """Drop, in place, a whole-system row whose stated area the rows priced per m² already cover."""
    ufh = [row for row in rows if _UFH_WORK.search(row.WorkName)]
    per_area = [row for row in ufh if row.Unit in _PER_AREA_UNITS and row.QUANTITY > 0]
    dropped: set[int] = set()
    for row in ufh:
        if row.Unit in _PER_AREA_UNITS:
            continue
        same_kind = [r for r in per_area if _is_electric(r) == _is_electric(row)]
        covered = sum(r.QUANTITY for r in same_kind)
        for found in _STATED_AREA.finditer(row.SourceSnippet or ""):
            area = float(found.group(1).replace(",", "."))
            # One whole system, or the area itself put in as the number of systems.
            if row.QUANTITY not in (1, area):
                continue
            if same_kind and abs(covered - area) <= area * _SAME_AREA:
                dropped.add(id(row))
                note = (
                    f"The {found.group(1)} m² underfloor heating line is counted in the rows "
                    "priced per m², not added again."
                )
                kept = same_kind[0]
                kept.NeedsReview = True
                kept.ReviewReason = " ".join(filter(None, [kept.ReviewReason, note]))
                break
    rows[:] = [row for row in rows if id(row) not in dropped]
