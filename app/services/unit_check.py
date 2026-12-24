"""A measured quantity is only right in the unit the work is priced in.

A scope says "foundations 22 m" or "slab 26 m2"; the work that matches may be priced per m3 (a trench is length x width x
depth) or per m2 (a wall is length x height). The model puts a number in QUANTITY either way, and a 22 m length typed
into a per-m3 row prices 22 m3. This module notices the mismatch from the scope line the row came from and says, in
words, how to get from what the plan states to what the work is priced in. It only flags and explains: it never
changes a quantity, because the missing dimension (depth, height, width) is not in the scope.
"""

from __future__ import annotations

import re

LENGTH, AREA, VOLUME = "length", "area", "volume"

_UNIT_FAMILY = {
    "m": LENGTH,
    "lm": LENGTH,
    "linear m": LENGTH,
    "linear metre": LENGTH,
    "linear meter": LENGTH,
    "m2": AREA,
    "m²": AREA,
    "sqm": AREA,
    "sq m": AREA,
    "m3": VOLUME,
    "m³": VOLUME,
    "cum": VOLUME,
}

_STATED = re.compile(
    r"(?<![\w.])(\d+(?:[.,]\d+)?)\s*(m2|m²|sqm|sq m|m3|m³|lm|linear m(?:etres?|eters?)?|m)(?![\w²³])",
    re.IGNORECASE,
)

# What to do to go from the stated family to the work's family.
_HOW = {
    (LENGTH, AREA): "length × height (or width), e.g. a wall: 24 m × 2.4 m high",
    (LENGTH, VOLUME): "length × width × depth, e.g. a trench: 22 m × 0.6 m × 1 m",
    (AREA, VOLUME): "area × depth, e.g. a slab: 26 m² × 0.15 m",
    (AREA, LENGTH): "the run in metres (an edge or a pipe), not the area",
    (VOLUME, AREA): "the area it covers: volume ÷ depth",
    (VOLUME, LENGTH): "the run in metres: volume ÷ cross-section",
}

_FAMILY_WORD = {LENGTH: "a length (m)", AREA: "an area (m²)", VOLUME: "a volume (m³)"}


def unit_family(unit: str | None) -> str | None:
    if not unit:
        return None
    return _UNIT_FAMILY.get(unit.strip().lower())


def stated_measures(text: str | None) -> list[tuple[float, str]]:
    """Every "number + measured unit" in a scope line, as (value, family)."""
    found: list[tuple[float, str]] = []
    for match in _STATED.finditer(text or ""):
        family = unit_family(match.group(2))
        if family:
            found.append((float(match.group(1).replace(",", ".")), family))
    return found


def unit_family_mismatch(row_unit: str | None, scope_line: str | None) -> str | None:
    """One sentence when the scope line states its measure in another family than the row's unit, else None.

    Quiet when the line also states a measure in the row's own family (the plan gave the right one), and when it states
    none, or when the row is a count/lump/hourly unit (a different, noisier question).
    """
    row_family = unit_family(row_unit)
    if row_family is None:
        return None
    stated = stated_measures(scope_line)
    if not stated or any(family == row_family for _, family in stated):
        return None
    value, family = stated[0]
    how = _HOW.get((family, row_family))
    shown = f"{value:g}"
    unit_text = {LENGTH: "m", AREA: "m²", VOLUME: "m³"}[family]
    sentence = (
        f"The scope states {shown} {unit_text}, {_FAMILY_WORD[family]}, but this work is priced in {row_unit}, "
        f"{_FAMILY_WORD[row_family]}."
    )
    return f"{sentence} Enter {how}." if how else sentence
