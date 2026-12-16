"""A drawing pack's room sizes must reach the takeoff, in the form the scope extractor reads back."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from app.services import scope_from_pack_service
from app.services.room_schedule import (
    SCHEDULE_HEADING,
    append_room_schedule,
    canonical_level,
    room_schedule_block,
    room_schedule_lines,
)
from app.services.scope_extractor import extract_scope
from app.services.scope_from_pack_service import (
    _build_user_content,
    _fallback_scope,
    generate_scope_from_context_pack,
)
from app.services.scope_takeoff import build_room_takeoff

PACK = {
    "rooms": [
        {
            "name": "Kitchen",
            "floor_level": "Ground floor",
            "width_m": 4.51,
            "length_m": 3.61,
            "ceiling_height_m": 3.06,
        },
        {"name": "Living Room", "floor_level": "GF", "width_m": 5.2, "length_m": 3.8},
        {
            "name": "Bedroom 1",
            "floor_level": "First floor",
            "width_m": 4.0,
            "length_m": 3.5,
            "ceiling_height_m": 2.5,
        },
        {
            "name": "Landing",
            "floor_level": "First floor",
            "area_m2": 4.2,
        },  # an area only: no size to schedule
    ],
    "work_items": [{"trade": "Decorating", "description": "Paint walls and ceilings"}],
}


class TestBlock:
    def test_sized_rooms_are_listed_by_level_with_their_printed_height(self):
        assert room_schedule_lines(PACK["rooms"]) == [
            SCHEDULE_HEADING,
            "Ground Floor",
            "Kitchen: 4.51 × 3.61, ceiling 3.06 m",
            "Living Room: 5.2 × 3.8",
            "First Floor",
            "Bedroom 1: 4 × 3.5, ceiling 2.5 m",
        ]

    def test_a_room_without_both_sides_is_left_out(self):
        assert (
            room_schedule_block(
                [{"name": "Landing", "area_m2": 4.2}, {"name": "Hall", "width_m": 2.0}]
            )
            == ""
        )

    def test_nothing_is_added_to_a_text_when_no_room_has_a_size(self):
        assert (
            append_room_schedule("SCOPE OF WORK:\n", [{"name": "Hall", "area_m2": 5}])
            == "SCOPE OF WORK:\n"
        )

    def test_levels_come_out_bottom_to_top_whatever_the_order_given(self):
        rooms = [
            {"name": "Loft room", "floor_level": "Loft", "width_m": 3, "length_m": 3},
            {"name": "Cellar", "floor_level": "Basement", "width_m": 3, "length_m": 4},
        ]
        assert room_schedule_lines(rooms) == [
            SCHEDULE_HEADING,
            "Basement",
            "Cellar: 3 × 4",
            "Loft",
            "Loft room: 3 × 3",
        ]

    def test_a_room_of_unknown_level_is_listed_before_any_level_line(self):
        rooms = [
            {"name": "Annexe", "floor_level": "Mezzanine", "width_m": 3, "length_m": 3},
            {"name": "Kitchen", "floor_level": "Ground", "width_m": 4, "length_m": 3},
        ]
        assert room_schedule_lines(rooms) == [
            SCHEDULE_HEADING,
            "Annexe: 3 × 3",
            "Ground Floor",
            "Kitchen: 4 × 3",
        ]

    def test_a_height_that_is_a_misread_is_not_printed(self):
        line = room_schedule_lines(
            [{"name": "Hall", "width_m": 2, "length_m": 5, "ceiling_height_m": 2700}]
        )[1]
        assert line == "Hall: 2 × 5"

    def test_an_outdoor_space_is_not_scheduled_as_a_room_to_finish(self):
        rooms = [
            {
                "name": "Garden",
                "floor_level": "Ground floor",
                "width_m": 6,
                "length_m": 4,
            },
            {
                "name": "Rear Patio",
                "floor_level": "Ground floor",
                "width_m": 3,
                "length_m": 3,
            },
            {
                "name": "Kitchen",
                "floor_level": "Ground floor",
                "width_m": 4,
                "length_m": 3,
            },
        ]
        assert room_schedule_lines(rooms) == [
            SCHEDULE_HEADING,
            "Ground Floor",
            "Kitchen: 4 × 3",
        ]

    def test_a_colon_in_a_name_cannot_break_the_line(self):
        assert (
            room_schedule_lines([{"name": "Bed: master", "width_m": 3, "length_m": 4}])[
                1
            ]
            == "Bed master: 3 × 4"
        )

    def test_level_names_are_recognised_in_the_forms_plans_use(self):
        for raw, expected in {
            "Ground floor": "Ground Floor",
            "GF": "Ground Floor",
            "1st Floor": "First Floor",
            "first-floor": "First Floor",
            "Lower ground": "Lower Ground Floor",
            "Attic": "Loft",
        }.items():
            assert canonical_level(raw) == expected
        assert canonical_level("Mezzanine") is None
        assert canonical_level(None) is None


class TestRoundTrip:
    """The point of the block: what the plan printed is what the takeoff starts from."""

    def test_the_extractor_reads_back_size_level_and_height(self):
        scope = extract_scope(
            append_room_schedule(
                "SCOPE OF WORK:\n\nDECORATING:\n- Paint walls\n", PACK["rooms"]
            )
        )
        rooms = {room.name: room for room in scope.rooms}

        assert set(rooms) == {"Kitchen", "Living Room", "Bedroom 1"}
        kitchen = rooms["Kitchen"]
        assert (kitchen.level, kitchen.width_m, kitchen.length_m, kitchen.area_m2) == (
            "Ground Floor",
            4.51,
            3.61,
            16.28,
        )
        assert kitchen.ceiling_height_m == 3.06
        assert rooms["Living Room"].ceiling_height_m is None
        assert rooms["Bedroom 1"].level == "First Floor"
        assert rooms["Bedroom 1"].ceiling_height_m == 2.5

    def test_the_takeoff_uses_the_printed_height_for_wall_area(self):
        scope = extract_scope(append_room_schedule("SCOPE OF WORK:\n", PACK["rooms"]))
        takeoff = {row.name: row for row in build_room_takeoff(scope.rooms)}

        # perimeter x height x 0.85 for openings: printed 3.06 m for the kitchen, the assumed 2.4 m for the living room
        assert takeoff["Kitchen"].estimated_wall_finish_area_m2 == round(
            2 * (4.51 + 3.61) * 3.06 * 0.85, 2
        )
        assert takeoff["Living Room"].estimated_wall_finish_area_m2 == round(
            2 * (5.2 + 3.8) * 2.4 * 0.85, 2
        )
        assert takeoff["Kitchen"].estimated_ceiling_finish_area_m2 == 16.28

    def test_a_height_typed_after_a_size_in_a_hand_written_prompt_is_read_too(self):
        scope = extract_scope(
            "FLOOR AREAS & ROOMS\nGround Floor\nHall: 2.1 x 5.4, CH 2.9m\nStudy: 3 x 3\n"
        )
        rooms = {room.name: room for room in scope.rooms}
        assert rooms["Hall"].ceiling_height_m == 2.9
        assert rooms["Study"].ceiling_height_m is None


class TestScopeText:
    def test_the_fallback_text_carries_sizes_and_keeps_an_area_only_room_as_an_area(
        self,
    ):
        text = _fallback_scope(PACK)

        assert "Kitchen: 4.51 × 3.61, ceiling 3.06 m" in text
        assert "AREAS:\nLanding (First floor) — 4.2 m²" in text
        assert "Kitchen (Ground floor)" not in text  # a sized room is not listed twice
        assert text.index("DECORATING:") < text.index(SCHEDULE_HEADING)

    def test_what_the_model_reads_names_the_size_and_the_printed_height(self):
        content = _build_user_content(PACK)
        assert "Kitchen (Ground floor, 4.51 x 3.61 m, ceiling 3.06 m)" in content
        assert "Landing (First floor, 4.2 m²)" in content

    def test_the_model_s_answer_is_followed_by_the_plan_s_own_room_sizes(self):
        """The sizes are appended by code after the model has answered, so a model can never alter a figure."""
        settings = MagicMock(
            openai_api_key="key", openai_intake_model="m", openai_timeout_seconds=5.0
        )
        reply = MagicMock()
        reply.choices = [
            MagicMock(
                message=MagicMock(
                    content='{"scope_text": "Refresh.", "sections": [{"key": "decorating", "title": "Decorating", "lines": ["Paint walls: Kitchen"]}]}'
                )
            )
        ]
        reply.usage = MagicMock(prompt_tokens=1, completion_tokens=1)
        client = MagicMock()
        client.chat.completions.create.return_value = reply
        with (
            patch.object(scope_from_pack_service, "settings", settings),
            patch("openai.OpenAI", return_value=client),
        ):
            result = generate_scope_from_context_pack(PACK)

        text = result["scope_text"]
        assert "DECORATING:\n- Paint walls: Kitchen" in text
        assert text.rstrip().endswith("Bedroom 1: 4 × 3.5, ceiling 2.5 m")
        assert text.index("DECORATING:") < text.index(SCHEDULE_HEADING)
        # and it parses: the draft will have rooms to take off from
        assert len(extract_scope(text).rooms) == 3


class TestDraftQuantities:
    def test_a_draft_built_from_the_scope_gets_its_quantities_from_the_room_sizes(self):
        """Through the whole matcher (no model): the same scope text with and without the schedule."""
        import app.services.matcher as matcher
        from app.schemas import PreviewRequest

        base = (
            "SCOPE OF WORK:\n\nDECORATING:\n- Paint walls: Kitchen\n- Paint ceilings: Kitchen\n\n"
            "FLOORING:\n- Lay new floor: Kitchen\n"
        )
        rows = [
            {
                "INSIDEQUOTESGUID": guid,
                "WorkName": name,
                "Unit": "m2",
                "WorkLabourCost": 5,
                "WorkMatCost": 1,
            }
            for guid, name in [
                ("r1", "Wall painting"),
                ("r2", "Ceiling painting"),
                ("r3", "Floor laminate"),
            ]
        ]
        pack_rooms = [
            {
                "name": "Kitchen",
                "floor_level": "Ground floor",
                "width_m": 4.51,
                "length_m": 3.61,
                "ceiling_height_m": 3.06,
            }
        ]
        request = PreviewRequest(
            quote_guid="q",
            prompt=append_room_schedule(base, pack_rooms),
            candidate_rows=rows,
        )
        with patch.object(matcher.LLMClient, "is_enabled", return_value=False):
            quantities = {
                row.WorkName: row.QUANTITY
                for row in matcher.generate_preview(request).matched_rows
            }

        assert quantities == {
            "Wall painting": round(
                2 * (4.51 + 3.61) * 3.06 * 0.85, 2
            ),  # the printed height, not the assumed 2.4 m
            "Ceiling painting": 16.28,
            "Floor laminate": 16.28,
        }


class TestMeasuredLengthsInTheModelContext:
    def test_a_measured_length_is_given_with_its_scale_and_source_and_never_as_a_work_item(
        self,
    ):
        pack = {
            "rooms": [],
            "measurements": [
                {
                    "label": "Demolition",
                    "length_m": 86.2,
                    "scale": "1:50",
                    "scale_verified": True,
                    "source_page": 3,
                    "source_file": "BR-Pack.pdf",
                },
                {
                    "label": "Existing Site Boundary",
                    "length_m": 66.0,
                    "scale": "1:50",
                    "scale_verified": False,
                    "source_page": 3,
                    "source_file": "BR-Pack.pdf",
                },
                {"label": "", "length_m": 5.0},
            ],
        }
        content = _build_user_content(pack)

        assert "MEASURED FROM THE DRAWINGS:" in content
        assert "Demolition: 86.2 m at 1:50 (page 3 of BR-Pack.pdf)" in content
        assert (
            "Existing Site Boundary: 66.0 m at 1:50 (page 3 of BR-Pack.pdf, scale not checked against the sheet size)"
            in content
        )
        assert "WORK ITEMS" not in content
        assert "5.0 m" not in content  # an entry without a label is not passed on

    def test_nothing_is_added_when_nothing_was_measured(self):
        assert "MEASURED FROM THE DRAWINGS" not in _build_user_content(
            {"rooms": [], "measurements": []}
        )


class TestMeasuredDemolitionLine:
    def test_the_line_the_drawings_page_adds_is_read_as_a_quantity(self):
        """Contract with the page (lib/drawingMeasurements.ts, measuredScopeExtras): one wording, read as a measured quantity."""
        scope = extract_scope(
            "SCOPE OF WORK:\n\nDEMOLITION:\n- Demolish walls shown on the demolition plan: 206.9 m²\n"
        )
        section = next(s for s in scope.sections if s.key == "demolition")
        assert [(i.name, i.value, i.unit) for i in section.measure_items] == [
            ("Demolish walls shown on the demolition plan", 206.9, "m2")
        ]


class TestMeasuredLengthBasisInTheModelContext:
    def test_the_model_is_told_how_a_dashed_length_was_arrived_at(self):
        base = {
            "label": "Demolition",
            "length_m": 144.1,
            "scale": "1:50",
            "scale_verified": True,
            "source_page": 3,
            "source_file": "p.pdf",
        }
        outline = _build_user_content(
            {"rooms": [], "measurements": [{**base, "basis": "outline"}]}
        )
        dashes = _build_user_content(
            {"rooms": [], "measurements": [{**base, "basis": "dashes_only"}]}
        )
        line = _build_user_content(
            {"rooms": [], "measurements": [{**base, "basis": "line"}]}
        )
        assert "outline estimated from the dashes and the key's dash pattern" in outline
        assert (
            "drawn dashes only: the gaps are not counted, so the real outline is longer"
            in dashes
        )
        assert "(page 3 of p.pdf)" in line
