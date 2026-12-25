"""Found by walking a new company through a draft: a tiling-area question for a job that only takes tiles out, and a
"no insulation rows" warning for a scope that never mentions insulation."""

from types import SimpleNamespace

import pytest

from app.schemas import ExtractedSection
from app.services.intake_normalizer import _tiling_question
from app.services.scope_coverage import _section_completeness_assumptions

NO_WET_ROOMS = SimpleNamespace(
    takeoff_summary=SimpleNamespace(
        estimated_wet_room_wall_tiling_area_m2=0,
        estimated_wet_room_floor_tiling_area_m2=0,
    )
)


@pytest.mark.parametrize(
    "prompt",
    [
        "Remove floor tiles.",
        "Strip out old ceramic tiles and skim the walls",
        "Remove wall and floor tiles",
        "Floor tile removal in the hall",
        "Hack off existing wall tiles",
    ],
)
def test_taking_tiles_out_asks_no_tiling_area(prompt):
    assert _tiling_question(prompt, NO_WET_ROOMS) is None


@pytest.mark.parametrize(
    "prompt",
    [
        "Tile the bathroom walls",
        "Remove old tiles and retile the walls",
        "Remove floor tiles and lay new porcelain tiles",
    ],
)
def test_laying_tiles_still_asks_for_the_area(prompt):
    assert _tiling_question(prompt, NO_WET_ROOMS) is not None


def _gap_texts(lines, matched_tokens):
    section = ExtractedSection(
        key="ceilings_and_insulation", title="Ceilings & insulation", lines=lines
    )
    scope = SimpleNamespace(sections=[section])
    return [a.text for a in _section_completeness_assumptions(scope, matched_tokens)]


def test_mixed_section_only_expects_what_its_lines_speak_of():
    assert _gap_texts(["Skim the kitchen ceiling"], {"plaster", "skim"}) == []
    (missing,) = _gap_texts(["Skim the kitchen ceiling"], set())
    assert "found yet for plastering / wall preparation." in missing
    (missing,) = _gap_texts(["Insulate and skim the ceiling"], {"skim"})
    assert "found yet for insulation." in missing
