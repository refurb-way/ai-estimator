"""A work the scope names but gives no size or count for stays in the draft at quantity 0, flagged, instead of being dropped."""

from __future__ import annotations

import pytest

from app.schemas import (
    LLMPreviewMatchedRow,
    LLMPreviewOutput,
    PreviewRequest,
)
from app.services import matcher
from app.services.preview_validator import (
    NEEDS_COUNT_PREFIX,
    NEEDS_MEASUREMENT_PREFIX,
    is_measured_unit,
    validate_and_materialize_match,
)
from app.schemas import CandidateRow


def candidate(guid, name, unit):
    return {
        "INSIDEQUOTESGUID": guid,
        "WORKGUID": f"w-{guid}",
        "WorkName": name,
        "Unit": unit,
        "WorkLabourCost": 10,
        "WorkMatCost": 4,
        "WorkOtherCost": 1,
        "WorkQTYforNorm": 1,
        "PROFIT": 20,
        "LabourMarkup": 15,
        "MaterialMarkup": 10,
    }


def row_for(unit):
    return CandidateRow(**candidate("c1", "Brick wall", unit))


def llm_row(**kwargs):
    return LLMPreviewMatchedRow(INSIDEQUOTESGUID="c1", **kwargs)


def test_measured_units_are_areas_lengths_and_volumes_only():
    assert all(is_measured_unit(u) for u in ("m²", "m2", "m³", "lm", "m", " M² "))
    assert not any(is_measured_unit(u) for u in ("No.", "item", "hour", None, ""))


def test_a_measured_work_without_a_size_is_kept_at_zero_and_flagged_when_allowed():
    matched, _ = validate_and_materialize_match(
        llm_row(QUANTITY=0, NeedsReview=True),
        {"c1": row_for("m²")},
        allow_unmeasured=True,
    )

    assert matched.QUANTITY == 0
    assert matched.ClientTotalCost == 0
    assert matched.NeedsReview
    assert (matched.ReviewReason or "").startswith(NEEDS_MEASUREMENT_PREFIX)
    assert "m²" in matched.ReviewReason


def test_the_code_writes_the_reason_not_the_model():
    matched, _ = validate_and_materialize_match(
        llm_row(QUANTITY=0, ReviewReason="whatever the model said"),
        {"c1": row_for("lm")},
        allow_unmeasured=True,
    )
    assert matched.ReviewReason.startswith(NEEDS_MEASUREMENT_PREFIX)


def test_without_the_allowance_a_zero_quantity_is_still_refused():
    with pytest.raises(ValueError):
        validate_and_materialize_match(llm_row(QUANTITY=0), {"c1": row_for("m²")})


@pytest.mark.parametrize("unit", ["No.", "item", "pcs", "each"])
def test_a_counted_work_without_a_count_is_kept_at_zero_and_asks_for_the_number(unit):
    matched, _ = validate_and_materialize_match(
        llm_row(QUANTITY=0), {"c1": row_for(unit)}, allow_unmeasured=True
    )

    assert matched.QUANTITY == 0
    assert matched.ClientTotalCost == 0
    assert matched.NeedsReview
    assert matched.ReviewReason.startswith(NEEDS_COUNT_PREFIX)


@pytest.mark.parametrize("unit", ["hour", "day", ""])
def test_hours_and_days_without_a_quantity_are_still_refused(unit):
    with pytest.raises(ValueError):
        validate_and_materialize_match(
            llm_row(QUANTITY=0), {"c1": row_for(unit)}, allow_unmeasured=True
        )


def test_a_stated_size_is_untouched():
    matched, _ = validate_and_materialize_match(
        llm_row(QUANTITY=24, NeedsReview=False),
        {"c1": row_for("m²")},
        allow_unmeasured=True,
    )
    assert matched.QUANTITY == 24
    assert not matched.NeedsReview


def test_a_row_with_a_figure_never_says_it_needs_one():
    matched, _ = validate_and_materialize_match(
        llm_row(
            QUANTITY=60.43,
            NeedsReview=True,
            ReviewReason="Needs measurement: skirting length",
        ),
        {"c1": row_for("lm")},
        allow_unmeasured=True,
    )
    assert matched.ReviewReason == "Check the quantity: skirting length"


def test_a_quantity_leaves_the_service_with_two_decimals_at_most():
    matched, _ = validate_and_materialize_match(
        llm_row(QUANTITY=4, NeedsReview=False), {"c1": row_for("lm")}
    )
    matched.QUANTITY = 27.480000000000004  # as the takeoff sets it after validation

    assert matched.model_dump()["QUANTITY"] == 27.48
    assert '"QUANTITY":27.48,' in matched.model_dump_json()


def test_the_draft_keeps_an_unsized_wall_and_an_uncounted_door():
    class Client:
        last_preview_metadata: dict = {}

        def preview_match(self, *, candidate_rows, **_):
            return LLMPreviewOutput(
                matched_rows=[
                    LLMPreviewMatchedRow(
                        INSIDEQUOTESGUID=row.INSIDEQUOTESGUID, QUANTITY=0
                    )
                    for row in candidate_rows
                ],
                unmatched_items=[],
                assumptions=[],
            )

    request = PreviewRequest(
        quote_guid="q-nosize",
        prompt="Brick and block cavity walls\nFit new internal doors",
        candidate_rows=[
            candidate("c-wall", "Brick and block cavity wall building", "m²"),
            candidate("c-door", "Internal doors fit", "No."),
        ],
    )

    response = matcher._generate_llm_preview(request, Client())

    kept = {row.WorkName: row for row in response.matched_rows}
    wall = kept["Brick and block cavity wall building"]
    assert wall.QUANTITY == 0
    assert wall.NeedsReview
    assert wall.ReviewReason.startswith(NEEDS_MEASUREMENT_PREFIX)
    door = kept["Internal doors fit"]
    assert door.QUANTITY == 0
    assert door.ReviewReason.startswith(NEEDS_COUNT_PREFIX)
    assert not response.unmatched_items
