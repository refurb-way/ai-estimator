from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import app
from app.services import room_works_service as svc
from app.services.room_works_service import (
    RoomInfo,
    RoomWorksRequest,
    _LLMOutput,
    _LLMWork,
    validate,
    works_from_text,
)

ROOMS = [
    RoomInfo(name="Kitchen", area_m2=9.5, doors=1, windows=1),
    RoomInfo(name="Bedroom 1", area_m2=12.0, doors=1, windows=2),
    RoomInfo(name="Bathroom", area_m2=4.2, doors=1, windows=0),
]


def _settings(key="", model=""):
    return SimpleNamespace(
        openai_api_key=key, openai_model=model, openai_timeout_seconds=5
    )


def _work(**kw):
    base = dict(
        rooms=["Kitchen"],
        kind="paintWalls",
        custom_title="",
        custom_unit="No.",
        height_limit_m=None,
        typed_quantity=None,
        note="",
        phrase="paint the kitchen",
    )
    base.update(kw)
    return _LLMWork(**base)


def _req(text="paint the kitchen"):
    return RoomWorksRequest(text=text, rooms=ROOMS, default_room="Kitchen")


def test_a_good_answer_passes_through_with_the_real_room_spelling():
    out = _LLMOutput(
        works=[
            _work(rooms=["kitchen"]),
            _work(rooms=["Bathroom"], kind="tileWalls", height_limit_m=1.2),
            _work(rooms=["Bedroom 1"], kind="newFloor", typed_quantity=12),
        ],
        unresolved=["knock through the chimney breast"],
    )
    result = validate(out, _req())
    assert result.mode == "llm"
    assert [w.rooms for w in result.works] == [["Kitchen"], ["Bathroom"], ["Bedroom 1"]]
    assert result.works[1].height_limit_m == 1.2
    assert result.works[2].typed_quantity == 12
    assert result.unresolved == ["knock through the chimney breast"]


def test_a_room_the_project_does_not_have_drops_the_line_not_falls_back_silently():
    out = _LLMOutput(works=[_work(rooms=["Garage"]), _work(rooms=["Garage", "Kitchen"])], unresolved=[])
    result = validate(out, _req())
    assert len(result.works) == 1
    assert result.works[0].rooms == ["Kitchen"]
    assert any("not usable" in w for w in result.warnings)


def test_no_rooms_named_is_kept_empty_so_the_app_uses_the_room_the_person_is_in():
    result = validate(_LLMOutput(works=[_work(rooms=[])], unresolved=[]), _req())
    assert result.works[0].rooms == []


def test_implausible_numbers_are_dropped_and_custom_needs_a_title():
    out = _LLMOutput(
        works=[
            _work(kind="tileWalls", height_limit_m=40, typed_quantity=-3),
            _work(kind="custom", custom_title="", rooms=["Kitchen"]),
            _work(kind="custom", custom_title="  New   radiator ", custom_unit="No.", typed_quantity=1),
        ],
        unresolved=[],
    )
    result = validate(out, _req())
    assert [w.kind for w in result.works] == ["tileWalls", "custom"]
    assert result.works[0].height_limit_m is None and result.works[0].typed_quantity is None
    assert result.works[1].custom_title == "New radiator"


def test_repeats_are_merged_and_a_height_on_a_floor_work_is_ignored():
    out = _LLMOutput(
        works=[_work(), _work(), _work(kind="newFloor", height_limit_m=1.2)],
        unresolved=["", "   "],
    )
    result = validate(out, _req())
    assert len(result.works) == 2
    assert result.works[1].height_limit_m is None
    assert result.unresolved == []


def test_without_a_model_the_answer_is_an_empty_mock_so_the_app_uses_its_own_parser():
    with patch.object(svc, "settings", _settings()):
        result = works_from_text(_req())
    assert result.mode == "mock" and result.works == []


def test_a_failed_model_call_is_a_mock_answer_not_an_error():
    def boom(_request):
        raise RuntimeError("openai down; the text said: secret words")

    with patch.object(svc, "settings", _settings("k", "m")), patch.object(svc, "_llm_parse", boom):
        result = works_from_text(_req())
    assert result.mode == "mock"
    assert "secret words" not in " ".join(result.warnings)


def test_the_prompt_carries_room_facts_and_the_words_and_no_more():
    message = svc._user_message(_req("paint the kitchen"))
    assert "Kitchen: 9.5 m², 1 doors, 1 windows" in message
    assert "paint the kitchen" in message
    assert "address" not in message.lower()


def test_endpoint_needs_the_key_and_checks_the_body(monkeypatch):
    from app import security

    monkeypatch.setattr(security, "get_settings", lambda: SimpleNamespace(service_api_key="secret"))
    monkeypatch.setattr(svc, "settings", _settings())
    client = TestClient(app)
    body = {"text": "paint the kitchen", "rooms": [{"name": "Kitchen", "area_m2": 9.5, "doors": 1, "windows": 1}]}
    assert client.post("/v1/room-works/from-text", json=body).status_code == 401
    ok = client.post("/v1/room-works/from-text", json=body, headers={"x-api-key": "secret"})
    assert ok.status_code == 200 and ok.json()["mode"] == "mock"
    too_long = {"text": "x" * 2001, "rooms": []}
    assert client.post("/v1/room-works/from-text", json=too_long, headers={"x-api-key": "secret"}).status_code == 422
    empty = {"text": "", "rooms": []}
    assert client.post("/v1/room-works/from-text", json=empty, headers={"x-api-key": "secret"}).status_code == 422
