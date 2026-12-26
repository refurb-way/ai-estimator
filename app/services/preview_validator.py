from __future__ import annotations

from app.schemas import (
    CandidateRow,
    LLMPreviewMatchedRow,
    PreviewAssumption,
    PreviewMatchedRow,
)
from app.services.calculator import (
    calculate_client_total_cost,
    resolve_client_cost_per_unit,
)


def _resolve_optional_numeric_override(
    llm_value: float | None,
    candidate_value: float,
    allow_zero_override: bool,
) -> float:
    if llm_value is None:
        return candidate_value
    if llm_value == 0 and candidate_value != 0 and not allow_zero_override:
        return candidate_value
    return llm_value


NEEDS_MEASUREMENT_PREFIX = "Needs measurement:"

# Units priced from a measurement the scope may simply not give (an area, a length, a volume).
MEASURED_UNITS = {"m2", "m²", "m3", "m³", "lm", "m"}


def is_measured_unit(unit: str | None) -> bool:
    return (unit or "").strip().lower().replace(" ", "") in MEASURED_UNITS


NEEDS_COUNT_PREFIX = "Needs count:"

# Units that are a number of things the scope may not state (how many doors, how many kitchen units).
COUNTED_UNITS = {"no", "no.", "nr", "each", "pcs", "item"}


def is_counted_unit(unit: str | None) -> bool:
    return (unit or "").strip().lower().replace(" ", "") in COUNTED_UNITS


def needs_count_reason() -> str:
    return (
        f"{NEEDS_COUNT_PREFIX} the scope names this work but does not say how many. "
        "Enter the number once it is counted."
    )


def needs_measurement_reason(unit: str | None) -> str:
    return (
        f"{NEEDS_MEASUREMENT_PREFIX} the scope names this work but gives no size for it. "
        f"Enter the quantity in {(unit or 'its unit').strip()} once it is measured."
    )


def validate_and_materialize_match(
    llm_row: LLMPreviewMatchedRow,
    candidate_lookup: dict[str, CandidateRow],
    allow_profit_override: bool = False,
    allow_labour_markup_override: bool = False,
    allow_material_markup_override: bool = False,
    allow_unmeasured: bool = False,
) -> tuple[PreviewMatchedRow, list[PreviewAssumption]]:
    candidate = candidate_lookup.get(llm_row.INSIDEQUOTESGUID)
    if candidate is None:
        raise ValueError(
            f"Unknown INSIDEQUOTESGUID returned by model: {llm_row.INSIDEQUOTESGUID}"
        )

    assumptions: list[PreviewAssumption] = []

    quantity = llm_row.QUANTITY if llm_row.QUANTITY is not None else candidate.QUANTITY
    unmeasured = False
    if quantity is None or quantity <= 0:
        # A work the scope names but gives no size or count for stays in the draft at quantity 0, flagged, so the
        # person fills it in instead of the work being dropped. Never an invented size or count.
        if not (
            allow_unmeasured
            and (is_measured_unit(candidate.Unit) or is_counted_unit(candidate.Unit))
        ):
            raise ValueError(f"Invalid quantity for row {candidate.INSIDEQUOTESGUID}")
        quantity = 0.0
        unmeasured = True

    profit = _resolve_optional_numeric_override(
        llm_value=llm_row.PROFIT,
        candidate_value=candidate.PROFIT,
        allow_zero_override=allow_profit_override,
    )
    labour_markup = _resolve_optional_numeric_override(
        llm_value=llm_row.LabourMarkup,
        candidate_value=candidate.LabourMarkup,
        allow_zero_override=allow_labour_markup_override,
    )
    material_markup = _resolve_optional_numeric_override(
        llm_value=llm_row.MaterialMarkup,
        candidate_value=candidate.MaterialMarkup,
        allow_zero_override=allow_material_markup_override,
    )

    if not 0 <= profit <= 200:
        raise ValueError(f"Invalid PROFIT for row {candidate.INSIDEQUOTESGUID}")
    if not 0 <= labour_markup <= 200:
        raise ValueError(f"Invalid LabourMarkup for row {candidate.INSIDEQUOTESGUID}")
    if not 0 <= material_markup <= 100:
        raise ValueError(f"Invalid MaterialMarkup for row {candidate.INSIDEQUOTESGUID}")

    markup_overridden = (
        profit != candidate.PROFIT
        or labour_markup != candidate.LabourMarkup
        or material_markup != candidate.MaterialMarkup
    )

    area = (llm_row.AREA if llm_row.AREA is not None else candidate.AREA) or ""
    if len(area) > 50:
        area = area[:50]
        assumptions.append(
            PreviewAssumption(
                text=f"AREA was truncated to 50 characters for row '{candidate.WorkName}'.",
                kind="area_truncated",
                severity="info",
            )
        )

    confidence = llm_row.Confidence if llm_row.Confidence is not None else 0.7
    confidence = min(1, max(0, confidence))
    needs_review = (
        llm_row.NeedsReview if llm_row.NeedsReview is not None else confidence < 0.75
    )
    review_reason = llm_row.ReviewReason
    if unmeasured:
        needs_review = True
        review_reason = (
            needs_measurement_reason(candidate.Unit)
            if is_measured_unit(candidate.Unit)
            else needs_count_reason()
        )
    elif review_reason and review_reason.startswith(
        (NEEDS_MEASUREMENT_PREFIX, NEEDS_COUNT_PREFIX)
    ):
        # The row has a figure (from the takeoff or the scope), so it is one to check, not one that is missing.
        _, _, rest = review_reason.partition(":")
        review_reason = f"Check the quantity: {rest.strip()}"
    elif needs_review and not review_reason:
        review_reason = "Model flagged this row for manual review."

    client_cost_per_unit = resolve_client_cost_per_unit(
        is_fixed_rate=candidate.IsFixedRate,
        fixed_client_rate=candidate.FixedClientRate,
        work_labour_cost=candidate.WorkLabourCost,
        work_mat_cost=candidate.WorkMatCost,
        work_other_cost=candidate.WorkOtherCost,
        labour_markup=labour_markup,
        material_markup=material_markup,
        profit=profit,
        work_qty_for_norm=candidate.WorkQTYforNorm,
    )
    client_total_cost = calculate_client_total_cost(quantity, client_cost_per_unit)

    matched_row = PreviewMatchedRow(
        INSIDEQUOTESGUID=candidate.INSIDEQUOTESGUID,
        WORKGUID=candidate.WORKGUID,
        WorkName=candidate.WorkName,
        Unit=candidate.Unit,
        AREA=area,
        QUANTITY=quantity,
        PROFIT=profit,
        LabourMarkup=labour_markup,
        MaterialMarkup=material_markup,
        WorkLabourCost=candidate.WorkLabourCost,
        WorkMatCost=candidate.WorkMatCost,
        WorkOtherCost=candidate.WorkOtherCost,
        WorkQTYforNorm=candidate.WorkQTYforNorm,
        ClientCostPerUnit=client_cost_per_unit,
        ClientTotalCost=client_total_cost,
        Confidence=round(confidence, 2),
        NeedsReview=needs_review,
        ReviewReason=review_reason,
        MarkupOverridden=markup_overridden,
    )
    return matched_row, assumptions
