"""One stated number of sockets is priced once.

A long scope is read in pieces, and each piece is told the whole job's counts. "Electrical first and second fix" under
one heading and "11 sockets" under another then both came back as eleven sockets, in two different socket works.
"""

from __future__ import annotations

import re

from app.schemas import PreviewMatchedRow

_TICKED_CONFIDENCE = 0.75

_OUTLET_WORK = re.compile(r"\bsockets?\b.*\bsupply and install\b", re.IGNORECASE)
_OTHER_SOCKET = re.compile(r"shaver|electric car|charger|fire", re.IGNORECASE)
_STATED = re.compile(
    r"\b(\d+)\s+(?:(?:new|additional|extra|double|single|power)\s+){0,2}sockets?\b",
    re.IGNORECASE,
)

_ASSUMED_PLAIN = "The type of socket is not stated, so standard double sockets are assumed; the count is the one in the scope."


def _stated_count(scope_text: str) -> tuple[int, str] | None:
    """The scope's one number of sockets and the line that states it. Several numbers (room by room) give none."""
    found = [
        (int(match.group(1)), line.strip())
        for line in (scope_text or "").splitlines()
        for match in _STATED.finditer(line)
    ]
    return found[0] if len(found) == 1 else None


def count_sockets_once(rows: list[PreviewMatchedRow], scope_text: str) -> None:
    """Drop, in place, the further socket works that carry the same stated count."""
    stated = _stated_count(scope_text)
    if not stated:
        return
    count, line = stated
    same = [
        row
        for row in rows
        if _OUTLET_WORK.search(row.WorkName)
        and not _OTHER_SOCKET.search(row.WorkName)
        and row.QUANTITY == count
    ]
    if len(same) < 2:
        return

    usb_asked = "usb" in scope_text.lower()
    preferred = [
        row for row in same if ("usb" in row.WorkName.lower()) == usb_asked
    ] or same
    kept = preferred[0]
    quoting = next((row for row in same if line in (row.SourceSnippet or "")), None)
    if quoting is not None and quoting is not kept:
        kept.SourceSnippet = quoting.SourceSnippet
        kept.AREA = quoting.AREA
    if not usb_asked and "usb" not in kept.WorkName.lower():
        # The count is stated and the plain socket is the ordinary one: it belongs in the price, flagged.
        kept.Confidence = max(kept.Confidence, _TICKED_CONFIDENCE)
        kept.NeedsReview = True
        kept.ReviewReason = _ASSUMED_PLAIN

    dropped = {id(row) for row in same if row is not kept}
    rows[:] = [row for row in rows if id(row) not in dropped]
