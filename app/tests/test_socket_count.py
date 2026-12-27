from __future__ import annotations

import pytest

from app.schemas import CandidateRow, PreviewMatchedRow
from app.services.matcher import _apply_specialist_trade_review
from app.services.socket_count import count_sockets_once

PLAIN = "Double socket supply and install: (Client supply)"
USB = "Double socket with USB supply and install: (PS for supply: £25)"
SCOPE = "Kitchen\n- Electrical first and second fix.\nElectrical\n- 23 downlights and 11 sockets."


def _row(
    name: str,
    *,
    unit: str,
    quantity: float,
    confidence: float = 0.9,
    area: str = "",
    snippet: str = "",
) -> PreviewMatchedRow:
    return PreviewMatchedRow(
        INSIDEQUOTESGUID=f"row-{name}",
        WorkName=name,
        Unit=unit,
        AREA=area,
        QUANTITY=quantity,
        PROFIT=20,
        LabourMarkup=15,
        MaterialMarkup=10,
        WorkLabourCost=10,
        WorkMatCost=5,
        WorkOtherCost=0,
        WorkQTYforNorm=1,
        ClientCostPerUnit=20,
        ClientTotalCost=20 * quantity,
        Confidence=confidence,
        NeedsReview=confidence < 0.9,
        SourceSnippet=snippet,
    )


def _sockets() -> list[PreviewMatchedRow]:
    return [
        _row(
            PLAIN,
            unit="No.",
            quantity=11,
            confidence=0.62,
            area="Kitchen",
            snippet="- Electrical first and second fix.",
        ),
        _row(
            USB,
            unit="No.",
            quantity=11,
            confidence=0.68,
            snippet="- 23 downlights and 11 sockets.",
        ),
    ]


def test_one_stated_count_is_priced_once_on_the_plain_socket() -> None:
    rows = _sockets()

    count_sockets_once(rows, SCOPE)

    assert [row.WorkName for row in rows] == [PLAIN]
    assert rows[0].QUANTITY == 11
    assert rows[0].Confidence == 0.75
    assert rows[0].NeedsReview
    assert rows[0].SourceSnippet == "- 23 downlights and 11 sockets."
    assert rows[0].AREA == ""


def test_usb_sockets_are_the_ones_kept_when_the_scope_says_usb() -> None:
    rows = _sockets()

    count_sockets_once(rows, SCOPE.replace("11 sockets", "11 sockets with USB"))

    assert [row.WorkName for row in rows] == [USB]


@pytest.mark.parametrize(
    "scope",
    [
        "Kitchen: 4 sockets\nBedroom: 7 sockets",
        "Kitchen: 11 sockets\nBedroom: 11 sockets",
        "Electrical first and second fix.",
    ],
)
def test_room_by_room_or_unstated_counts_are_left_alone(scope: str) -> None:
    rows = _sockets()

    count_sockets_once(rows, scope)

    assert len(rows) == 2


def test_other_socket_works_and_other_counts_stay() -> None:
    rows = [
        *_sockets(),
        _row(
            "Shaver socket supply and install (Client supply)", unit="No.", quantity=11
        ),
        _row(USB, unit="No.", quantity=2),
    ]

    count_sockets_once(rows, SCOPE)

    assert [(row.WorkName.split()[0], row.QUANTITY) for row in rows] == [
        ("Double", 11),
        ("Shaver", 11),
        ("Double", 2),
    ]


def _ufh(
    quantity: float, snippet: str, unit: str = "m²", confidence: float = 0.9
) -> PreviewMatchedRow:
    row = _row(
        "Water UFH, standard, under screeded floor",
        unit=unit,
        quantity=quantity,
        confidence=confidence,
        snippet=snippet,
    )
    _apply_specialist_trade_review(
        row,
        row=CandidateRow(INSIDEQUOTESGUID=row.INSIDEQUOTESGUID, WorkName=row.WorkName),
        segment=row.WorkName,
    )
    return row


def test_underfloor_heating_named_with_an_area_is_ticked_and_still_flagged() -> None:
    row = _ufh(28.88, "New floor: insulation, underfloor heating and screed.")

    assert row.Confidence == 0.75
    assert row.NeedsReview
    assert "specialist review" in row.ReviewReason


@pytest.mark.parametrize(
    ("quantity", "snippet", "unit", "confidence", "expected"),
    [
        (0, "Fit underfloor heating.", "m²", 0.9, 0.74),
        (20, "Warm floor in the new kitchen.", "m²", 0.9, 0.74),
        (1, "Underfloor heating controls.", "No.", 0.9, 0.74),
        (20, "Fit UFH to the kitchen.", "m²", 0.6, 0.6),
    ],
)
def test_underfloor_heating_otherwise_stays_unticked(
    quantity: float, snippet: str, unit: str, confidence: float, expected: float
) -> None:
    assert _ufh(quantity, snippet, unit, confidence).Confidence == expected
