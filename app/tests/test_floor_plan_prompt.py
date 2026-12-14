from app.services.document_enrichment_service import _FLOOR_PLAN_PROMPT


def test_the_prompt_tells_the_model_how_agent_plans_print_room_sizes():
    assert "3.77 x 3.17M" in _FLOOR_PLAN_PROMPT
    assert "do not\n   convert the feet and inches" in _FLOOR_PLAN_PROMPT


def test_the_prompt_asks_for_a_printed_ceiling_height_as_a_note_and_forbids_guessing_sizes():
    assert "CH 3.06m" in _FLOOR_PLAN_PROMPT
    assert "Ceiling height 3.06 m" in _FLOOR_PLAN_PROMPT
    assert "rather than estimating" in _FLOOR_PLAN_PROMPT
