from app.services.scope_from_pack_service import _scope_text_with_sections


def test_the_summary_is_followed_by_the_work_lines_trade_by_trade():
    text = _scope_text_with_sections(
        "Rear extension and internal alterations.",
        [
            {
                "key": "demolition",
                "title": "Demolition",
                "lines": [
                    "Remove existing conservatory",
                    "Remove load-bearing wall: Dining",
                ],
            },
            {"key": "structure", "title": "Structure", "lines": ["New steel beams"]},
        ],
    )
    assert text.startswith("SCOPE OF WORK:\nRear extension and internal alterations.")
    assert (
        "DEMOLITION:\n- Remove existing conservatory\n- Remove load-bearing wall: Dining"
        in text
    )
    assert "STRUCTURE:\n- New steel beams" in text


def test_without_any_work_lines_the_summary_is_returned_unchanged():
    assert _scope_text_with_sections("Just a summary.", []) == "Just a summary."
    assert (
        _scope_text_with_sections(
            "Just a summary.", [{"key": "x", "lines": ["  ", ""]}]
        )
        == "Just a summary."
    )


def test_empty_summary_and_odd_entries_do_not_break_it():
    text = _scope_text_with_sections(
        "",
        [
            None,
            {"lines": ["Fit new door"]},
            {"title": "Electrics", "lines": ["Replace consumer unit"]},
        ],
    )
    assert text.startswith("SCOPE OF WORK:\n\n")
    assert "GENERAL:\n- Fit new door" in text
    assert "ELECTRICS:\n- Replace consumer unit" in text
