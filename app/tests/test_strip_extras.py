"""Stripping beside a prepare-and-paint row for the same doors is left unticked unless the scope asks for it."""

from __future__ import annotations

import pytest

from app.schemas import LLMPreviewMatchedRow, LLMPreviewOutput, PreviewRequest
from app.services import matcher
from app.services.strip_extras import OPTIONAL_PREFIX, asks_for_stripping

CONDITIONAL = (
    "Strip back and/or sand existing doors, door frames and any skirting boards, as appropriate to their condition.\n"
    "Include filling, priming, undercoating and repainting the retained woodwork.\n"
    "Kitchen strip-out and preparation."
)


@pytest.mark.parametrize(
    "text",
    [
        "Strip the old paint from the internal doors back to bare wood",
        "Door paint stripping to 7 doors",
        "Strip all doors and repaint.",
    ],
)
def test_an_outright_request_is_recognised(text):
    assert asks_for_stripping(text)


@pytest.mark.parametrize(
    "text",
    [
        CONDITIONAL,
        "Strip doors where the paint is flaking",
        "Strip out the kitchen and paint the doors",
        "Remove the existing floor finishes and strip wallpaper",
    ],
)
def test_conditional_or_unrelated_stripping_is_not_a_request(text):
    assert not asks_for_stripping(text)


def candidate(guid, name):
    return {
        "INSIDEQUOTESGUID": guid,
        "WORKGUID": f"w-{guid}",
        "WorkName": name,
        "Unit": "No.",
        "WorkLabourCost": 100,
        "WorkMatCost": 5,
        "WorkOtherCost": 0,
        "WorkQTYforNorm": 1,
        "PROFIT": 12,
        "LabourMarkup": 10,
        "MaterialMarkup": 15,
    }


class Client:
    last_preview_metadata: dict = {}

    def preview_match(self, *, candidate_rows, **_):
        return LLMPreviewOutput(
            matched_rows=[
                LLMPreviewMatchedRow(
                    INSIDEQUOTESGUID=row.INSIDEQUOTESGUID,
                    QUANTITY=7,
                    Confidence=0.9,
                    NeedsReview=False,
                )
                for row in candidate_rows
            ],
            unmatched_items=[],
            assumptions=[],
        )


def draft(prompt, *names):
    request = PreviewRequest(
        quote_guid="q-doors",
        prompt=prompt,
        candidate_rows=[
            candidate(f"c{index}", name) for index, name in enumerate(names)
        ],
    )
    response = matcher._generate_llm_preview(request, Client())
    return response, {row.WorkName: row for row in response.matched_rows}


DOOR_WORKS = (
    "Door paint stripping",
    "Frame paint stripping",
    "Old door and frame prepare and paint",
)


def test_the_doors_are_priced_once_and_stripping_waits_for_a_tick():
    response, rows = draft(CONDITIONAL, *DOOR_WORKS)

    paint = rows["Old door and frame prepare and paint"]
    assert paint.Confidence == 0.9
    for name in DOOR_WORKS[:2]:
        assert rows[name].Confidence < 0.75
        assert rows[name].NeedsReview
        assert rows[name].ReviewReason.startswith(OPTIONAL_PREFIX)
        assert rows[name].QUANTITY == 7
    # Door and frame stripping are not offered up as "the same work twice" once neither is ticked.
    assert not response.duplicate_flags


def test_stripping_the_scope_asks_for_stays_ticked():
    _, rows = draft(
        "Strip the paint from the doors and frames back to bare wood and repaint them",
        *DOOR_WORKS,
    )

    assert all(rows[name].Confidence == 0.9 for name in DOOR_WORKS)


def test_stripping_on_its_own_stays_ticked():
    _, rows = draft(CONDITIONAL, "Door paint stripping", "Frame paint stripping")

    assert all(row.Confidence == 0.9 for row in rows.values())
