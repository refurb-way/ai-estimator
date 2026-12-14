from app.services.scope_coverage import _detect_scope_profiles, _without_room_inventory

DRAWING_PROMPT = (
    "SCOPE OF WORK:\n\nAREAS:\nBathroom (First Floor)\nKitchen/Dining\nLoft Plans (Loft Plans)\nGarage\n\n"
    "GENERAL:\n- Proposed roof structure changes\n\nSTRUCTURE:\n- Remove ground floor walls as noted\n"
)


def keys(prompt: str) -> set[str]:
    return {profile.key for profile in _detect_scope_profiles(prompt)}


def test_rooms_listed_in_the_areas_block_do_not_make_a_kitchen_bathroom_or_loft_job():
    assert keys(DRAWING_PROMPT) == set()


def test_the_areas_block_is_removed_up_to_the_first_blank_line_only():
    stripped = _without_room_inventory(DRAWING_PROMPT)
    assert "Kitchen/Dining" not in stripped
    assert "Proposed roof structure changes" in stripped
    assert "Remove ground floor walls" in stripped


def test_a_kitchen_mentioned_in_the_scope_itself_still_raises_the_profile():
    prompt = "SCOPE OF WORK:\n\nAREAS:\nKitchen\nHall\n\nKITCHEN:\n- Strip out old units and fit new kitchen units\n"
    assert "kitchen_refurbishment" in keys(prompt)


def test_a_plain_typed_description_is_unchanged():
    assert "bathroom_renovation" in keys(
        "Bathroom renovation: remove suite, retile, new shower"
    )
    assert "loft_conversion" in keys("Loft conversion with dormer and new staircase")
