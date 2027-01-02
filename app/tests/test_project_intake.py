from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app


def _payload(
    message: str = "Client uploaded the kitchen drawings and room schedule.",
) -> dict:
    return {
        "session_id": 1,
        "quote_id": 12,
        "knowledge_version": "demo",
        "current_project_brief_json": {},
        "assets": [
            {
                "asset_id": 101,
                "filename": "drawings.pdf",
                "asset_type": "pdf",
                "checksum": "abc",
                "extraction_status": "completed",
                "document_excerpt": (
                    "PROPERTY: Victorian house\n"
                    "Kitchen: 3.5 x 5.8\n"
                    "Bathroom: 2.2 x 2.8\n"
                    "Existing layout: retain current staircase\n"
                    "Electrical: 12 downlights, 8 sockets\n"
                    "Decorating: paint walls and ceilings\n"
                ),
                "warnings": [],
                "page_count": 2,
                "sheet_count": 0,
                "page_previews": [],
                "sheets": [],
                "table_excerpt": "",
            },
            {
                "asset_id": 102,
                "filename": "room-schedule.xlsx",
                "asset_type": "xlsx",
                "checksum": "def",
                "extraction_status": "completed",
                "document_excerpt": "Room | Length | Width | Area\nKitchen | 3.5 | 5.8 | 20.3",
                "warnings": [],
                "page_count": 0,
                "sheet_count": 1,
                "page_previews": [],
                "sheets": [
                    {
                        "name": "Room Schedule",
                        "row_count_excerpt": 2,
                        "recognized_schedule": True,
                        "rows": [
                            ["Room", "Length", "Width", "Area"],
                            ["Kitchen", "3.5", "5.8", "20.3"],
                        ],
                        "excerpt": "Room | Length | Width | Area\nKitchen | 3.5 | 5.8 | 20.3",
                    }
                ],
                "table_excerpt": "",
            },
        ],
        "turns": [],
        "message": message,
    }


def test_project_intake_chat_requires_valid_api_key(monkeypatch) -> None:
    monkeypatch.setenv("SERVICE_API_KEY", "test-secret")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("OPENAI_MODEL", "")

    from importlib import reload
    import app.config as app_config
    import app.security as app_security
    import app.services.project_intake_llm_client as intake_llm_client
    import app.services.project_intake_service as intake_service

    reload(app_config)
    reload(app_security)
    reload(intake_llm_client)
    reload(intake_service)

    client = TestClient(app)
    response = client.post("/v1/project-intake/chat", json=_payload())

    assert response.status_code == 401
    assert response.json()["detail"] == "Invalid or missing API key."


def test_project_intake_chat_returns_structured_brief_in_fallback_mode(
    monkeypatch,
) -> None:
    monkeypatch.setenv("SERVICE_API_KEY", "test-secret")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("OPENAI_MODEL", "")

    from importlib import reload
    import app.config as app_config
    import app.security as app_security
    import app.services.project_intake_llm_client as intake_llm_client
    import app.services.project_intake_service as intake_service

    reload(app_config)
    reload(app_security)
    reload(intake_llm_client)
    reload(intake_service)

    client = TestClient(app)
    response = client.post(
        "/v1/project-intake/chat", json=_payload(), headers={"x-api-key": "test-secret"}
    )

    assert response.status_code == 200
    body = response.json()
    assert body["assistant_message"]
    assert body["updated_project_brief_json"]["areas_dimensions"]["facts"]
    assert body["updated_project_brief_json"]["mep"]["facts"]
    assert body["model_name"] == "fallback-intake"


def test_project_intake_finalize_returns_structured_scope_markdown(monkeypatch) -> None:
    monkeypatch.setenv("SERVICE_API_KEY", "test-secret")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("OPENAI_MODEL", "")

    from importlib import reload
    import app.config as app_config
    import app.security as app_security
    import app.services.project_intake_llm_client as intake_llm_client
    import app.services.project_intake_service as intake_service

    reload(app_config)
    reload(app_security)
    reload(intake_llm_client)
    reload(intake_service)

    client = TestClient(app)
    response = client.post(
        "/v1/project-intake/finalize",
        json={k: v for k, v in _payload().items() if k != "message"},
        headers={"x-api-key": "test-secret"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["handoff_readiness"] is True
    assert "PROPERTY:" in body["structured_scope_markdown"]
    assert "FLOOR AREAS & ROOMS:" in body["structured_scope_markdown"]


def test_fallback_brief_keeps_the_schedule_rooms_and_the_persons_note(
    monkeypatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "")
    from app.services.project_intake_service import _build_brief_from_sources
    from app.services.project_intake_renderer import (
        render_project_brief_to_structured_scope,
    )
    from app.schemas import IntakeChatRequest

    payload = _payload(message="Client wants the chimney breast gone.")
    payload["assets"] = [
        dict(
            payload["assets"][0],
            document_excerpt=(
                "Rooms with dimensions:\n"
                "Ground Floor:\n"
                "  - Kitchen: W 3.60m × L 4.50m = 16.20m²  CH 2.4m  [p1]\n"
                "  - Hall: 5.10m²  [p1]\n"
            ),
        )
    ]
    payload["turns"] = [
        {"role": "user", "message": "Keep the old floorboards."},
        {"role": "assistant", "message": "I updated the structured project brief."},
    ]

    brief = _build_brief_from_sources(IntakeChatRequest.model_validate(payload))
    scope = render_project_brief_to_structured_scope(brief)

    assert "Kitchen: 3.60 x 4.50, ceiling 2.4 m" in scope
    assert "Hall: 5.10 m2" in scope
    assert "Keep the old floorboards." in scope
    assert "Client wants the chimney breast gone." in scope
    assert "I updated the structured project brief" not in scope
