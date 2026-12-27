"""Choosing among arrangements the app has measured: the model explains, it never invents."""

import json
from unittest.mock import MagicMock

from app.services.room_layout_service import (
    LayoutCandidate,
    LayoutObject,
    LayoutSurface,
    RoomLayoutRequest,
    RoomLayoutService,
    _LLMChoice,
    _LLMChoices,
)


def _request(**overrides) -> RoomLayoutRequest:
    return RoomLayoutRequest(
        **{
            "room_name": "Bedroom",
            "aim": "Daylight",
            "candidates": [
                LayoutCandidate(
                    id="1",
                    moves=["Wardrobe: to wall 3"],
                    better=["The largest free area grows from 1,6 to 2,1 m across."],
                ),
                LayoutCandidate(id="2", moves=["Bed: to wall 2"], better=["You can see the door from the bed."]),
            ],
            **overrides,
        }
    )


def _service(*choices: tuple[str, str, str]) -> RoomLayoutService:
    service = RoomLayoutService()
    service.enabled = True
    service.client = MagicMock()
    service.client.with_options.return_value = service.client
    answer = MagicMock()
    answer.output_parsed = _LLMChoices(choices=[_LLMChoice(id=i, title=t, why=w) for i, t, w in choices])
    service.client.responses.parse.return_value = answer
    return service


def test_picks_and_explains_in_the_models_order():
    service = _service(
        ("2", "Wake up facing the door", "The bed goes to wall 2, so you see who comes in."),
        ("1", "More floor", "With the wardrobe on wall 3 the free area is 2.1 m across."),
    )
    response = service.suggest(_request())
    assert response.mode == "llm"
    assert response.variants == []
    assert [c.id for c in response.choices] == ["2", "1"]


def test_an_explanation_with_a_number_nobody_measured_is_dropped():
    service = _service(
        ("1", "More floor", "The free area is now 4.5 m across."),
        ("2", "See the door", "You can see the door from the bed."),
    )
    assert [c.id for c in service.suggest(_request()).choices] == ["2"]


def test_unknown_and_repeated_arrangements_are_dropped():
    service = _service(("9", "Made up", "No."), ("1", "More floor", "More room."), ("1", "Again", "More room."))
    assert [(c.id, c.title) for c in service.suggest(_request()).choices] == [("1", "More floor")]


def test_nothing_usable_lets_the_app_explain_itself():
    response = _service(("9", "Made up", "No.")).suggest(_request())
    assert (response.mode, response.choices) == ("mock", [])


def test_a_failed_call_lets_the_app_explain_itself():
    service = _service()
    service.client.responses.parse.side_effect = TimeoutError()
    assert service.suggest(_request()).mode == "mock"


def test_only_what_was_measured_is_sent():
    service = _service(("1", "More floor", "More room."))
    service.suggest(_request(language="uk"))
    system, user = service.client.responses.parse.call_args.kwargs["input"]
    assert "code: uk" in system["content"]
    data = json.loads(user["content"])
    assert set(data) == {"room", "what_matters_most", "how_many", "arrangements"}
    assert data["what_matters_most"] == "Daylight"


def test_an_older_app_still_gets_placements():
    service = _service()
    service._llm_response = MagicMock(return_value="old")
    old = _request(
        candidates=[],
        surfaces=[LayoutSurface(kind="wall", width_m=3, x=0, z=0, rotation_radians=0)],
        objects=[LayoutObject(id="a", category="Bed", width_m=1, depth_m=2)],
    )
    assert service.suggest(old) == "old"
