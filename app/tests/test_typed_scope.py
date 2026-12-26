"""A typed letter: works are picked from the person's own words (the service's rewrite cuts sentences at commas and
loses bullets), and a work is listed twice only for another named room or surface."""

from app.schemas import (
    LLMPreviewMatchedRow,
    LLMPreviewOutput,
    PreviewRequest,
    PreviewUnmatchedItem,
    PromptNormalizationAnswer,
    PromptNormalizationRequest,
)
from app.services import matcher
from app.services.intake_normalizer import normalize_intake_prompt

LETTER = "\n".join(
    [
        "1. Kitchen strip-out",
        "• Disconnect plumbing and electrical services, then make safe.",
        "• Remove the units, worktops and appliances.",
        "• Remove the floor finishes.",
        "• Leave the room cleared and ready.",
        "2. Painting and decorating",
        "• Prepare and paint the walls and ceilings in every room.",
        "• Replace the skirting boards.",
        "• Sand the retained doors, frames and skirting.",
        "• Repaint the retained woodwork.",
        "• Protect the communal areas.",
    ]
)


def _candidate(guid: str, name: str, unit: str = "m2") -> dict:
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


class Client:
    """Answers with the rows of the first call only, and remembers what each call was given."""

    def __init__(self, rows=()):
        self.rows = list(rows)
        self.calls = []
        self.last_preview_metadata = {}

    def preview_match(self, *, prompt, extracted_scope=None, **_):
        self.calls.append((prompt, extracted_scope))
        rows = (
            self.rows if prompt.startswith("1. Kitchen") or len(self.calls) == 1 else []
        )
        return LLMPreviewOutput(matched_rows=rows, unmatched_items=[], assumptions=[])


def _normalised_request(answers=(), **changes):
    answers = [
        PromptNormalizationAnswer(question_id=key, value=value)
        for key, value in answers
    ]
    normalised = normalize_intake_prompt(
        PromptNormalizationRequest(prompt=LETTER, clarification_answers=answers)
    )
    return PreviewRequest(
        **{
            "quote_guid": "q",
            "prompt": LETTER,
            "normalized_prompt_markdown": normalised.normalized_prompt_markdown,
            "normalized_scope": normalised.normalized_scope,
            "clarification_answers": answers,
            "candidate_rows": [_candidate("catalog-1", "Strip units")],
            **changes,
        }
    )


def test_works_are_picked_from_the_persons_own_lines_with_their_answers():
    client = Client()

    matcher._generate_llm_preview(
        _normalised_request([("ceiling_height", "3.0m")]), client
    )

    prompts = [prompt for prompt, _ in client.calls]
    assert len(prompts) > 1
    sent = "\n".join(prompts)
    for line in LETTER.splitlines():
        assert line in sent
    assert all("ceiling height: 3.0m" in prompt for prompt in prompts)


def test_text_the_person_rewrote_is_used_as_they_left_it():
    client = Client()
    request = _normalised_request(
        normalized_prompt_markdown="DEMOLITION:\n- Remove one door",
        normalized_scope=None,
    )

    matcher._generate_llm_preview(request, client)

    assert [prompt for prompt, _ in client.calls] == ["DEMOLITION:\n- Remove one door"]


def test_each_piece_is_asked_to_cover_only_its_own_sections():
    client = Client()

    matcher._generate_llm_preview(_normalised_request(), client)

    for prompt, scope in client.calls:
        for section in scope.sections:
            for line in section.lines:
                assert line.strip("•- ").split(",")[0] in prompt, (line, prompt)


def _pick(line, area, row_id="catalog-1", quantity=3):
    return LLMPreviewMatchedRow(
        INSIDEQUOTESGUID=row_id, AREA=area, QUANTITY=quantity, SourceSnippet=line
    )


def _draft(picks, name="Tiles stripping", unit="m2"):
    scope = "\n".join(dict.fromkeys(line for line, _ in picks if line))
    request = PreviewRequest(
        quote_guid="q",
        prompt=scope,
        candidate_rows=[_candidate("catalog-1", name, unit)],
    )
    rows = [_pick(line or None, area) for line, area in picks]
    return matcher._generate_llm_preview(request, Client(rows)).matched_rows


def _areas(rows):
    return [row.AREA for row in rows]


def test_one_room_written_two_ways_is_one_row():
    for first, second in [
        ("Living room and hallway", "Living-room and hallway"),
        ("New WC (utility room)", "Utility room"),
        ("Living room and hallway", "Living room"),
    ]:
        rows = _draft([("Lay the tiles.", first), ("Grout the joints.", second)])

        assert _areas(rows) == [first], (first, second)


def test_another_named_room_is_another_row():
    rows = _draft(
        [
            ("Disconnect the kitchen services.", "Kitchen"),
            ("Disconnect the bathroom services.", "Bathroom"),
        ],
        name="Disconnect services",
        unit="No.",
    )

    assert _areas(rows) == ["Kitchen", "Bathroom"]


def test_a_second_line_about_the_same_room_is_not_a_second_row():
    rows = _draft([("Strip the tiles.", "Kitchen"), ("Remove old tiles.", "Kitchen")])

    assert _areas(rows) == ["Kitchen"]


def test_a_whole_project_work_is_listed_once():
    rows = _draft(
        [
            ("Cleaning of the kitchen after completion.", "Kitchen"),
            ("Cleaning of the bathroom after completion.", "Bathroom"),
        ],
        name="Cleaning after completion (whole project)",
        unit="No.",
    )

    assert _areas(rows) == ["Kitchen"]


def test_a_work_asked_for_in_every_room_covers_the_one_named_earlier():
    rows = _draft(
        [
            ("Lay floor tiles and decorate.", "Utility room"),
            ("Paint the walls in every room.", "Throughout"),
        ],
        name="Ceiling and walls paint",
    )

    assert _areas(rows) == ["Throughout"]


def test_a_whole_wall_or_one_floor_throughout_is_not_the_whole_job():
    for line in [
        "Paint the whole wall behind the hob.",
        "Paint throughout the ground floor.",
    ]:
        rows = _draft(
            [("Paint the bedroom walls.", "Bedroom"), (line, "Kitchen")],
            name="Ceiling and walls paint",
        )

        assert _areas(rows) == ["Bedroom", "Kitchen"], line


def test_a_second_rooms_row_is_not_given_the_figure_of_a_whole_level():
    scope = (
        "FLOOR AREAS & ROOMS\nKitchen: 4 x 3\nHall: 3 x 2\n"
        "Replace the kitchen skirting.\nReplace the WC skirting."
    )
    request = PreviewRequest(
        quote_guid="q",
        prompt=scope,
        candidate_rows=[_candidate("catalog-1", "Skirting boards supply", "lm")],
    )
    picks = [
        _pick("Replace the kitchen skirting.", "Kitchen", quantity=14),
        _pick("Replace the WC skirting.", "WC", quantity=0),
    ]

    rows = matcher._generate_llm_preview(request, Client(picks)).matched_rows

    assert [(row.AREA, row.QUANTITY) for row in rows] == [("Kitchen", 14), ("WC", 0)]


def _question_ids(prompt):
    response = normalize_intake_prompt(PromptNormalizationRequest(prompt=prompt))
    return [question.id for question in response.questions]


def test_a_ceiling_height_written_after_the_word_is_not_asked_again():
    rooms = "FLOOR AREAS & ROOMS\nBedroom: 4.5 x 3.6{}\nSkim the walls."

    assert "ceiling_height" not in _question_ids(rooms.format(", ceiling 3.06 m"))
    assert "ceiling_height" in _question_ids(rooms.format(", ceiling 16 m2"))


def test_soil_connections_are_plumbing_and_soil_in_a_trench_is_groundworks():
    def sections(line):
        response = normalize_intake_prompt(PromptNormalizationRequest(prompt=line))
        return {section.key for section in response.normalized_scope.sections}

    assert "groundworks" not in sections("Include waste and soil connections")
    assert "groundworks" in sections("Cart away the soil from the trench")


def test_each_piece_carries_only_its_own_scope_sentences():
    client = Client()

    matcher._generate_llm_preview(_normalised_request(), client)

    for prompt, scope in client.calls:
        for sentence in scope.property_context.project_scopes:
            assert sentence.strip("•- .").split(",")[0] in prompt, (sentence, prompt)


def test_an_answer_listed_back_as_not_found_is_dropped():
    class Echo(Client):
        def preview_match(self, *, prompt, **_):
            answer = [
                line
                for line in prompt.splitlines()
                if line.startswith("ceiling height")
            ]
            return LLMPreviewOutput(
                matched_rows=[],
                unmatched_items=[
                    PreviewUnmatchedItem(source_text=answer[0], reason="context"),
                    PreviewUnmatchedItem(
                        source_text="Build wardrobes.", reason="no row"
                    ),
                ],
                assumptions=[],
            )

    response = matcher._generate_llm_preview(
        _normalised_request([("ceiling_height", "3.0m")]), Echo()
    )

    assert {item.source_text for item in response.unmatched_items} == {
        "Build wardrobes."
    }
