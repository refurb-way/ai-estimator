"""Paint stripping beside a prepare-and-paint line for the same thing is an extra, not part of the price by default.

A "prepare and paint" work for a door, window or staircase already carries the preparation. A draft that also ticks
door stripping and frame stripping prices the same doors three times. The stripping rows stay in the draft, unticked,
unless the person's own words say the old paint has to come off.

The same for tiling: where only floor tiles are asked for and a floor-only tiling row is already in the room, a
"floor and wall tiling" row beside it would price that floor twice, so it stays unticked.
"""

from __future__ import annotations

import re

from app.schemas import PreviewMatchedRow

OPTIONAL_PREFIX = "Optional:"
OPTIONAL_REASON = (
    f"{OPTIONAL_PREFIX} the prepare-and-paint line already includes preparation. "
    "Tick this only if the old paint has to come off."
)
# Below the confidence at which the draft ticks a row by itself.
_UNTICKED_CONFIDENCE = 0.74

# What a stripping work strips -> the word its prepare-and-paint work names.
_SUBJECTS = {
    "door": "door",
    "frame": "door",
    "window": "window",
    "staircase": "staircase",
}

_STRIP = re.compile(r"\bstrip(?:ped|ping|s)?\b(?![\s-]*out)", re.IGNORECASE)
_PAINTED_THING = re.compile(
    r"paint|door|frame|window|stair|woodwork|joinery|bare|back to", re.IGNORECASE
)
_CONDITIONAL = re.compile(
    r"and/or|\bor\s+sand|\bas\s+(?:appropriate|necessary|required|needed)\b|\bif\b|\bwhere\b|\bdepending\b",
    re.IGNORECASE,
)


def asks_for_stripping(text: str) -> bool:
    """True when some sentence asks outright for old paint to come off (not "strip back and/or sand as appropriate")."""
    return any(
        _STRIP.search(sentence)
        and _PAINTED_THING.search(sentence)
        and not _CONDITIONAL.search(sentence)
        for sentence in re.split(r"[\n.;!?]+", text or "")
    )


def _stripped_thing(name: str) -> str | None:
    lowered = name.lower()
    if "paint stripping" not in lowered:
        return None
    return next(
        (paint for word, paint in _SUBJECTS.items() if lowered.startswith(word)), None
    )


def _paints(name: str, thing: str) -> bool:
    lowered = name.lower()
    return "prepare and paint" in lowered and thing in lowered and "sill" not in lowered


_FLOOR_AND_WALL = re.compile(r"\bfloor\s+and\s+walls?\s+tiling\b", re.IGNORECASE)
_FLOOR_ONLY = re.compile(r"\bfloor\s+tiling\b", re.IGNORECASE)
WALL_TILING_REASON = (
    f"{OPTIONAL_PREFIX} only floor tiles are asked for here, and floor tiling is already in the draft. "
    "Tick this only if the walls are tiled too."
)


def mark_optional_wall_tiling(rows: list[PreviewMatchedRow]) -> None:
    """One "lay floor tiles" line must not price the floor twice: untick "floor and wall tiling" beside "floor tiling"."""

    def place(row: PreviewMatchedRow) -> str:
        return (row.AREA or "").strip().lower()

    floors = {place(row) for row in rows if _FLOOR_ONLY.search(row.WorkName)}
    for row in rows:
        if (
            _FLOOR_AND_WALL.search(row.WorkName)
            and place(row) in floors
            and "wall" not in (row.SourceSnippet or "").lower()
        ):
            row.Confidence = min(row.Confidence, _UNTICKED_CONFIDENCE)
            row.NeedsReview = True
            row.ReviewReason = WALL_TILING_REASON


def mark_optional_stripping(rows: list[PreviewMatchedRow], scope_text: str) -> None:
    """Untick the stripping rows whose thing already has a prepare-and-paint row, unless the scope asks to strip."""
    if asks_for_stripping(scope_text):
        return
    for row in rows:
        thing = _stripped_thing(row.WorkName)
        if thing and any(_paints(other.WorkName, thing) for other in rows):
            row.Confidence = min(row.Confidence, _UNTICKED_CONFIDENCE)
            row.NeedsReview = True
            row.ReviewReason = OPTIONAL_REASON
