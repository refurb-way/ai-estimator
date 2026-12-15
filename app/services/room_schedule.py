"""The room schedule of a drawing pack, written in the form the scope extractor reads back.

A plan that prints its rooms' sizes (an estate agent's plan, a measured survey) gives the takeoff everything it needs:
wall, ceiling, skirting and floor areas, sockets and lights are all worked out per room from width, length and height
(`scope_takeoff.build_room_takeoff`). But the takeoff only sees a room that reaches the draft as a line
`Kitchen: 4.5 x 3.2` under the "Floor Areas & Rooms" heading, and the text a drawing pack is turned into used to carry
only the model's trade lines and, in its fallback, a room's name and area. So a pack that *had* sizes produced a draft in
which every row was quantity 1. This builds that block from the pack's own numbers, deterministically (a model is never
asked to copy a figure), so the sizes and the printed ceiling heights arrive exactly as the plan gave them.
"""

from __future__ import annotations

from app.services.scope_parsing import ROOM_LEVEL_ORDER

# A ceiling is between a low loft or cellar (1.8 m) and a tall hall or double-height room (6 m); anything else is a misread
# (a dimension in millimetres, a floor-to-floor figure) and is dropped, not trusted.
MIN_CEILING_HEIGHT_M = 1.8
MAX_CEILING_HEIGHT_M = 6.0

SCHEDULE_HEADING = "FLOOR AREAS & ROOMS"

# Spaces a plan draws and measures but that have no interior to finish: listed in a schedule they would be given walls,
# a ceiling and skirting by the takeoff (a 6 x 4 m garden is not a room to plaster and paint).
OUTDOOR_WORDS = (
    "garden",
    "patio",
    "terrace",
    "balcony",
    "yard",
    "driveway",
    "parking",
    "decking",
    "lawn",
    "courtyard",
)

_LEVEL_ALIASES = {
    "basement": "Basement",
    "cellar": "Basement",
    "lower ground": "Lower Ground Floor",
    "lower ground floor": "Lower Ground Floor",
    "ground": "Ground Floor",
    "ground floor": "Ground Floor",
    "gf": "Ground Floor",
    "g": "Ground Floor",
    "first": "First Floor",
    "first floor": "First Floor",
    "1st": "First Floor",
    "1st floor": "First Floor",
    "1": "First Floor",
    "ff": "First Floor",
    "second": "Second Floor",
    "second floor": "Second Floor",
    "2nd": "Second Floor",
    "2nd floor": "Second Floor",
    "2": "Second Floor",
    "sf": "Second Floor",
    "loft": "Loft",
    "attic": "Loft",
    "roof space": "Loft",
}


def plausible_ceiling_height(value) -> float | None:
    try:
        height = float(value)
    except (TypeError, ValueError):
        return None
    if MIN_CEILING_HEIGHT_M <= height <= MAX_CEILING_HEIGHT_M:
        return round(height, 2)
    return None


def canonical_level(raw) -> str | None:
    """'Ground floor', 'GF', '1st' ... as one of the level names the extractor knows; None when it is not one of them."""
    if not isinstance(raw, str):
        return None
    key = " ".join(raw.lower().replace("-", " ").replace("_", " ").split())
    return _LEVEL_ALIASES.get(key)


def _positive(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def _number(value: float) -> str:
    text = f"{value:.2f}".rstrip("0").rstrip(".")
    return text or "0"


def room_schedule_lines(rooms: list) -> list[str]:
    """`Floor Areas & Rooms` block lines for the rooms that have a width and a length; [] when none do.
    Outdoor spaces (a garden, a patio) are left out.

    A room with no level is listed first, before any level line, so the extractor gives it the project's default level
    rather than a wrong stated one. The order of levels is the building's, bottom to top."""
    by_level: dict[str | None, list[str]] = {}
    for room in rooms or []:
        if not isinstance(room, dict):
            continue
        width = _positive(room.get("width_m"))
        length = _positive(room.get("length_m"))
        name = " ".join(str(room.get("name") or "").replace(":", " ").split())
        if not (width and length and name):
            continue
        if any(word in name.lower() for word in OUTDOOR_WORDS):
            continue
        line = f"{name}: {_number(width)} × {_number(length)}"
        height = plausible_ceiling_height(room.get("ceiling_height_m"))
        if height:
            line += f", ceiling {_number(height)} m"
        level = canonical_level(room.get("floor_level") or room.get("level"))
        by_level.setdefault(level, []).append(line)

    if not by_level:
        return []
    lines = [SCHEDULE_HEADING]
    lines.extend(by_level.get(None, []))
    for level in ROOM_LEVEL_ORDER:
        if by_level.get(level):
            lines.append(level)
            lines.extend(by_level[level])
    return lines


def room_schedule_block(rooms: list) -> str:
    lines = room_schedule_lines(rooms)
    return "\n".join(lines) + "\n" if lines else ""


def append_room_schedule(scope_text: str, rooms: list) -> str:
    """The scope text with the pack's room schedule added at the end; unchanged when no room has a size."""
    block = room_schedule_block(rooms)
    if not block:
        return scope_text
    return scope_text.rstrip("\n") + "\n\n" + block
