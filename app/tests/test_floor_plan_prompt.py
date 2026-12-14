from app.services.document_enrichment_service import _FLOOR_PLAN_PROMPT


def test_the_prompt_tells_the_model_how_agent_plans_print_room_sizes():
    assert "3.77 x 3.17M" in _FLOOR_PLAN_PROMPT
    assert "do not\n   convert the feet and inches" in _FLOOR_PLAN_PROMPT


def test_the_prompt_forbids_guessing_sizes():
    assert "rather than estimating" in _FLOOR_PLAN_PROMPT


def test_a_ceiling_height_is_not_to_be_turned_into_a_note_or_a_work_item():
    """Asking for it as a structural note put 'Ceiling height 3.06 m' into the scope text, and AI Draft answered with an
    invented 'metal stud ceiling structure' row. A height belongs in a room field, not in the scope."""
    assert "not work" in _FLOOR_PLAN_PROMPT
    assert "do not list it in structural_notes" in _FLOOR_PLAN_PROMPT
    assert "ceiling_height_m" in _FLOOR_PLAN_PROMPT
    assert "never copy it to other rooms" in _FLOOR_PLAN_PROMPT
    assert "add a line to structural_notes" not in _FLOOR_PLAN_PROMPT
