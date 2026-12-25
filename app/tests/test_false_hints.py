"""Questions and warnings that appeared on a real strip-out brief without a reason."""

import pytest

from app.schemas import PreviewMatchedRow
from app.services.intake_normalizer import _door_count_question, _supply_question
from app.services.matcher import _build_duplicate_flags
from app.services.scope_coverage import build_scope_coverage_assumptions


@pytest.mark.parametrize(
    "prompt",
    [
        "Dismantle and remove the existing kitchen units, worktops and appliances.",
        "Remove the existing sanitaryware, taps, floor and wall finishes.",
        "Kitchen flooring and its installation sequence will need coordinating with the other contractor.",
        "When should the other contractor start the kitchen and bathroom refurbishment?",
        "Install new floor tiles to the kitchen floor.",
    ],
)
def test_no_supply_question_when_nothing_is_put_in(prompt):
    assert _supply_question(prompt) is None


@pytest.mark.parametrize(
    "prompt",
    [
        "Remove the old kitchen and install new kitchen units.",
        "Full kitchen refurbishment.",
        "Fit the appliances.",
        "New sanitaryware to the bathroom.",
    ],
)
def test_supply_question_when_the_job_fits_something(prompt):
    assert _supply_question(prompt) is not None


@pytest.mark.parametrize(
    "prompt",
    [
        "Replace skirting boards, including preparation and painting.",
        "Gloss the skirting.",
        "Remove the door and frame.",
    ],
)
def test_no_door_count_without_doors_to_paint(prompt):
    assert _door_count_question(prompt) is None


@pytest.mark.parametrize(
    "prompt",
    [
        "Sand existing doors, door frames and retained skirting boards.",
        "Gloss all woodwork.",
        "Paint the doors.",
    ],
)
def test_door_count_when_doors_are_painted(prompt):
    assert _door_count_question(prompt) is not None


def _row(row_id, name):
    return PreviewMatchedRow(
        INSIDEQUOTESGUID=row_id,
        WorkName=name,
        Unit="No.",
        AREA="Whole project",
        QUANTITY=1,
        PROFIT=20,
        LabourMarkup=15,
        MaterialMarkup=10,
        WorkQTYforNorm=1,
        ClientCostPerUnit=10,
        ClientTotalCost=10,
        Confidence=0.9,
    )


def test_isolating_water_counts_as_plumbing():
    rows = [_row("1", "Isolate and make safe water, waste and heating services")]

    texts = " ".join(
        a.text
        for a in build_scope_coverage_assumptions(
            "Kitchen strip-out and refurbishment", rows
        )
    )

    assert "plumbing" not in texts


def test_water_based_paint_is_not_plumbing():
    rows = [_row("1", "Paint walls with water-based paint")]

    texts = " ".join(
        a.text for a in build_scope_coverage_assumptions("Kitchen refurbishment", rows)
    )

    assert "plumbing" in texts


def test_electrical_and_water_isolation_are_two_works():
    rows = [
        _row("1", "Isolate and make safe electrical services before strip-out"),
        _row(
            "2",
            "Isolate and make safe water, waste and heating services before strip-out",
        ),
    ]

    assert _build_duplicate_flags(rows) == []
