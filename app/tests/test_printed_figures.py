from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from app.services import printed_figures_service as svc


class FakeSettings:
    def __init__(self, key: str = "sk-test") -> None:
        self.openai_api_key = key
        self.openai_intake_fast_model = "gpt-6-luna"
        self.openai_timeout_seconds = 30.0


def _completion(payload: dict | str):
    message = MagicMock()
    message.content = payload if isinstance(payload, str) else json.dumps(payload)
    choice = MagicMock()
    choice.message = message
    response = MagicMock()
    response.choices = [choice]
    response.usage.prompt_tokens = 3000
    response.usage.completion_tokens = 400
    response.usage.total_tokens = 3400
    return response


def test_clean_reading_keeps_only_plausible_values():
    cleaned = svc.clean_reading(
        {
            "dimensions": [
                {"value_mm": 3000, "what": "wall length"},
                {"value_mm": 7, "what": "a note number"},
                {"value_mm": "abc", "what": "text"},
                "not a row",
            ],
            "steel": [
                {"mark": "SB1", "section": "UC 203x203x46"},
                {"mark": "SB2", "section": "see engineer"},
                {"mark": "", "section": "UB 254x146x31"},
            ],
            "ceilings": [
                {"room": "Kitchen", "height_mm": 3060},
                {"room": "Hall", "height_mm": 30},
            ],
            "foundations": [
                {"what": "strip footing", "width_mm": 450, "depth_mm": 1000},
                {"what": "x"},
            ],
            "rooms": [
                {"name": "Kitchen", "length_mm": 4510, "width_mm": 3610},
                {"name": "WC", "length_mm": None, "width_mm": 1200},
            ],
        }
    )
    assert cleaned["dimensions"] == [{"value_mm": 3000, "what": "wall length"}]
    assert cleaned["steel"] == [{"mark": "SB1", "section": "UC 203x203x46"}]
    assert cleaned["ceilings"] == [{"room": "Kitchen", "height_mm": 3060}]
    assert cleaned["foundations"] == [
        {"what": "strip footing", "width_mm": 450, "depth_mm": 1000}
    ]
    assert cleaned["rooms"] == [
        {"name": "Kitchen", "length_mm": 4510, "width_mm": 3610}
    ]


def test_clean_reading_survives_garbage():
    for garbage in (None, [], "text", {"dimensions": "x", "steel": None}):
        cleaned = svc.clean_reading(garbage)
        assert all(rows == [] for rows in cleaned.values())


def test_merge_keeps_a_figure_seen_in_two_tiles_once():
    a = svc.clean_reading(
        {
            "dimensions": [{"value_mm": 3000, "what": "Wall"}],
            "steel": [{"mark": "SB1", "section": "UC 203x203x46"}],
        }
    )
    b = svc.clean_reading(
        {
            "dimensions": [
                {"value_mm": 3000, "what": "wall"},
                {"value_mm": 6000, "what": "span"},
            ],
            "steel": [{"mark": "sb1", "section": "uc 203x203x46"}],
        }
    )
    merged = svc.merge_readings([a, b])
    assert [row["value_mm"] for row in merged["dimensions"]] == [3000, 6000]
    assert len(merged["steel"]) == 1


def test_read_printed_figures_joins_tiles_and_survives_one_failing():
    answers = [
        _completion({"dimensions": [{"value_mm": 3000, "what": "wall"}]}),
        RuntimeError("model down"),
        _completion("not json at all"),
        _completion({"steel": [{"mark": "SP1", "section": "UC 152x152x37"}]}),
    ]
    fake_client = MagicMock()
    fake_client.chat.completions.create.side_effect = answers
    tiles = [{"label": f"t{i}", "image_base64": "abc"} for i in range(4)]
    with (
        patch.object(svc, "settings", FakeSettings()),
        patch("openai.OpenAI", return_value=fake_client),
        patch.object(svc, "MAX_WORKERS", 1),
    ):
        result = svc.read_printed_figures(tiles)
    assert result["tiles_read"] == 2
    assert result["tiles_failed"] == 2
    assert result["figures"]["dimensions"] == [{"value_mm": 3000, "what": "wall"}]
    assert result["figures"]["steel"] == [{"mark": "SP1", "section": "UC 152x152x37"}]
    assert result["usage"]["prompt_tokens"] == 6000
    assert result["error"] is None


def test_without_a_key_nothing_is_invented():
    with patch.object(svc, "settings", FakeSettings(key="")):
        result = svc.read_printed_figures([{"label": "a", "image_base64": "x"}])
    assert result["tiles_read"] == 0
    assert result["error"]
    assert all(rows == [] for rows in result["figures"].values())


def test_more_than_the_limit_of_tiles_is_cut(monkeypatch):
    calls = []

    def fake_read(client, model, tile):
        calls.append(tile["label"])
        return svc.clean_reading({}), None, None

    monkeypatch.setattr(svc, "_read_tile", fake_read)
    monkeypatch.setattr(svc, "settings", FakeSettings())
    with patch("openai.OpenAI", return_value=MagicMock()):
        svc.read_printed_figures(
            [{"label": str(i), "image_base64": "x"} for i in range(20)]
        )
    assert len(calls) == svc.MAX_TILES


def test_endpoint_needs_the_key_and_returns_the_figures(monkeypatch):
    monkeypatch.setenv("SERVICE_API_KEY", "test-secret")
    from app.main import app

    client = TestClient(app)
    body = {"tiles": [{"label": "a", "image_base64": "x"}]}
    assert (
        client.post("/v1/document-analysis/printed-figures", json=body).status_code
        == 401
    )
    fake = {
        "figures": {
            "dimensions": [{"value_mm": 3000, "what": "wall"}],
            "steel": [],
            "ceilings": [],
            "foundations": [],
            "rooms": [],
        },
        "tiles_read": 1,
        "tiles_failed": 0,
        "model_name": "gpt-6-luna",
        "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        "error": None,
    }
    with patch("app.api.document_analysis.read_printed_figures", return_value=fake):
        response = client.post(
            "/v1/document-analysis/printed-figures",
            json=body,
            headers={"x-api-key": "test-secret"},
        )
    assert response.status_code == 200
    assert response.json()["figures"]["dimensions"][0]["value_mm"] == 3000
