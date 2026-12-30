"""A layer the scope names without saying which kind: screed, floor insulation, flat-roof waterproofing.

The model picks a work for it but, not knowing the kind, scores it below the confidence at which the draft ticks a row,
so a layer the client asked for drops out of the price. As with an unnamed floor covering, that pick is ticked and
flagged for the person to check. Only the model's own pick is ticked, never a work it did not choose, and never one
whose kind differs from a kind the line does name.
"""

from __future__ import annotations

import re

from app.schemas import PreviewMatchedRow
from app.services.floor_cover import _NOT_WANTED

_TICKED_CONFIDENCE = 0.75
# Below this the model doubts the work itself, not only its kind.
_LEAST_CONFIDENCE = 0.6


def _pattern(text: str) -> re.Pattern:
    return re.compile(text, re.IGNORECASE)


def _taking_out(thing: str) -> re.Pattern:
    """A line that takes the layer out, or keeps the one that is there, asks for no new one."""
    return _pattern(
        rf"\b(?:remove|strip|break|demolish|take up|existing|retain)\w*\b[^,.;]{{0,40}}(?:{thing})"
    )


# (the work, what the scope line must ask for, lines that mean something else for it)
_LAYERS = (
    (
        _pattern(r"^(?:liquid screed|sand\s*(?:&|and)\s*cement screed)"),
        (_pattern(r"(?<!under )\bscreed\b"),),
        (
            (_pattern(r"liquid"), _pattern(r"\bsand\b|cement")),
            (_pattern(r"sand"), _pattern(r"\bliquid\b|anhydrite")),
            (_pattern(r"screed"), _taking_out(r"screed")),
        ),
    ),
    (
        _pattern(r"^insulate concrete floor"),
        (_pattern(r"\binsulat"), _pattern(r"\bfloor")),
        (
            (_pattern(r"pir"), _pattern(r"\beps\b|polystyrene|mineral wool|rockwool")),
            (
                _pattern(r"concrete"),
                _pattern(r"\btimber\b|\bjoists?\b|floor\s*boards?"),
            ),
            (_pattern(r"insulat"), _taking_out(r"insulation")),
        ),
    ),
    (
        _pattern(r"^single ply membrane"),
        (_pattern(r"\bflat roof"), _pattern(r"\bwaterproof|\broof covering")),
        (
            (
                _pattern(r"single ply"),
                _pattern(r"\bgrp\b|fibreglass|\bfelt\b|\bepdm\b|\blead\b|\bzinc\b"),
            ),
            (_pattern(r"membrane"), _taking_out(r"waterproofing|roof covering")),
        ),
    ),
)


def _reason(quantity: float) -> str:
    assumed = "the scope does not say which kind, so this one is assumed. Change it if another is wanted"
    if quantity:
        return f"Check the type: {assumed}."
    return f"Needs measurement: {assumed}, and enter the area."


def tick_named_layers(rows: list[PreviewMatchedRow]) -> None:
    """Tick the model's doubtful pick for a layer its scope line asks for, once per line."""
    for work, asks, other_kinds in _LAYERS:
        covered = {
            row.SourceSnippet
            for row in rows
            if work.search(row.WorkName) and row.Confidence >= _TICKED_CONFIDENCE
        }
        for row in sorted(rows, key=lambda item: -item.Confidence):
            line = row.SourceSnippet or ""
            if (
                not work.search(row.WorkName)
                or not _LEAST_CONFIDENCE <= row.Confidence < _TICKED_CONFIDENCE
                or line in covered
                or not all(ask.search(line) for ask in asks)
                or _NOT_WANTED.search(line)
                or any(
                    name.search(row.WorkName) and kind.search(line)
                    for name, kind in other_kinds
                )
            ):
                continue
            row.Confidence = _TICKED_CONFIDENCE
            row.NeedsReview = True
            row.ReviewReason = _reason(row.QUANTITY)
            covered.add(line)
