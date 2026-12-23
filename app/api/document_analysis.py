from __future__ import annotations

import re
from typing import Annotated

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from app.security import require_api_key
from app.services.document_chat_service import chat_about_document
from app.services.document_enrichment_service import enrich_page_with_vision
from app.services.document_synthesis_service import synthesize_document_to_markdown
from app.services.printed_figures_service import MAX_TILES, read_printed_figures
from app.services.room_schedule import plausible_ceiling_height
from app.services.scope_from_pack_service import generate_scope_from_context_pack

router = APIRouter(prefix="/v1/document-analysis", tags=["document-analysis"])


class EnrichPageRequest(BaseModel):
    page_image_base64: str
    page_number: int
    source_file: str
    page_type: str = "other"
    existing_rooms: list[dict] = []
    existing_notes: list[str] = []


class EnrichedRoom(BaseModel):
    name: str
    floor_level: str | None = None
    width_m: float | None = None
    length_m: float | None = None
    ceiling_height_m: float | None = None


class EnrichedDimension(BaseModel):
    element: str
    width_m: float | None = None
    length_m: float | None = None


class EnrichedWorkItem(BaseModel):
    trade: str
    description: str


class EnrichPageResponse(BaseModel):
    page_type: str
    description: str = ""
    rooms: list[EnrichedRoom]
    dimensions: list[EnrichedDimension]
    work_items: list[EnrichedWorkItem]
    structural_notes: list[str]
    uncertainties: list[str]
    model_name: str
    used_vision: bool
    fallback_reason: str | None = None
    usage: dict[str, int] | None = None
    document_subtype: str = "other"
    classification_confidence: float = 0.0


# The ceiling bounds and the check live in services/room_schedule.py (the scope text reads them back too).


_LENGTH_UNITS = {"mm": 0.001, "cm": 0.01, "m": 1.0}
_LENGTH_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(mm|cm|m)?\s*$", re.IGNORECASE)


def _metres(value) -> float | None:
    """A length the model wrote into a numeric field, in metres. It sometimes writes text there ("300mm", or a scale
    note such as "1:50 @ A1"): a plain length with a unit is converted, anything else is left out, so one bad value
    never loses the whole page."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return float(value) if value > 0 else None
    match = _LENGTH_RE.match(value) if isinstance(value, str) else None
    if not match:
        return None
    number = float(match.group(1)) * _LENGTH_UNITS[(match.group(2) or "m").lower()]
    return round(number, 4) if number > 0 else None


def _coerce_rooms(raw: list) -> list[EnrichedRoom]:
    rooms: list[EnrichedRoom] = []
    for item in raw or []:
        if not isinstance(item, dict):
            continue
        rooms.append(
            EnrichedRoom(
                name=str(item.get("name", "")).strip(),
                floor_level=str(item.get("floor_level") or "").strip() or None,
                width_m=_metres(item.get("width_m")),
                length_m=_metres(item.get("length_m")),
                ceiling_height_m=plausible_ceiling_height(item.get("ceiling_height_m")),
            )
        )
    return [r for r in rooms if r.name]


def _coerce_dimensions(raw: list) -> list[EnrichedDimension]:
    dims: list[EnrichedDimension] = []
    for item in raw or []:
        if not isinstance(item, dict):
            continue
        dims.append(
            EnrichedDimension(
                element=str(item.get("element", "")).strip(),
                width_m=_metres(item.get("width_m")),
                length_m=_metres(item.get("length_m")),
            )
        )
    return [d for d in dims if d.element]


def _coerce_work_items(raw: list) -> list[EnrichedWorkItem]:
    items: list[EnrichedWorkItem] = []
    for item in raw or []:
        if not isinstance(item, dict):
            continue
        items.append(
            EnrichedWorkItem(
                trade=str(item.get("trade", "general")).strip(),
                description=str(item.get("description", "")).strip(),
            )
        )
    return [i for i in items if i.description]


class ChatTurn(BaseModel):
    role: str
    message: str


class ChatRequest(BaseModel):
    context_markdown: str
    turns: list[ChatTurn] = []
    message: str


class ChatResponse(BaseModel):
    assistant_message: str
    updated_markdown: str | None = None
    model_name: str
    summary_used: bool = False
    usage: dict[str, int] | None = None


@router.post("/chat", response_model=ChatResponse)
def chat(
    payload: ChatRequest,
    _authorized: Annotated[None, Depends(require_api_key)],
) -> ChatResponse:
    result = chat_about_document(
        context_markdown=payload.context_markdown,
        turns=[t.model_dump() for t in payload.turns],
        message=payload.message,
    )
    return ChatResponse(
        assistant_message=result.get("assistant_message", ""),
        updated_markdown=result.get("updated_markdown"),
        model_name=result.get("model_name", ""),
        summary_used=result.get("summary_used", False),
        usage=result.get("usage"),
    )


class PageBundle(BaseModel):
    page_number: int
    page_type: str = "other"
    source_file: str = ""
    vision_description: str = ""
    programmatic_text: str = ""
    tables_text: str = ""


class SynthesizeRequest(BaseModel):
    page_bundles: list[PageBundle]


class SynthesizeResponse(BaseModel):
    markdown: str
    model_name: str
    usage: dict[str, int] | None = None


@router.post("/synthesize", response_model=SynthesizeResponse)
def synthesize(
    payload: SynthesizeRequest,
    _authorized: Annotated[None, Depends(require_api_key)],
) -> SynthesizeResponse:
    result = synthesize_document_to_markdown(
        page_bundles=[b.model_dump() for b in payload.page_bundles],
    )
    return SynthesizeResponse(
        markdown=result.get("markdown", ""),
        model_name=result.get("model_name", ""),
        usage=result.get("usage"),
    )


class GenerateScopeRequest(BaseModel):
    context_pack_json: dict


class ScopeSection(BaseModel):
    key: str
    title: str
    lines: list[str]


class GenerateScopeResponse(BaseModel):
    scope_text: str
    sections: list[ScopeSection] = []
    model_name: str
    usage: dict[str, int] | None = None


@router.post("/generate-scope", response_model=GenerateScopeResponse)
def generate_scope(
    payload: GenerateScopeRequest,
    _authorized: Annotated[None, Depends(require_api_key)],
) -> GenerateScopeResponse:
    result = generate_scope_from_context_pack(payload.context_pack_json)
    return GenerateScopeResponse(
        scope_text=result.get("scope_text", ""),
        sections=[
            ScopeSection(**s) for s in result.get("sections", []) if isinstance(s, dict)
        ],
        model_name=result.get("model_name", ""),
        usage=result.get("usage"),
    )


@router.post("/enrich-page", response_model=EnrichPageResponse)
def enrich_page(
    payload: EnrichPageRequest,
    _authorized: Annotated[None, Depends(require_api_key)],
) -> EnrichPageResponse:
    raw = enrich_page_with_vision(
        page_image_base64=payload.page_image_base64,
        page_number=payload.page_number,
        source_file=payload.source_file,
        page_type=payload.page_type,
        existing_rooms=payload.existing_rooms,
        existing_notes=payload.existing_notes,
    )
    return EnrichPageResponse(
        page_type=str(raw.get("page_type") or "other"),
        description=str(raw.get("description") or ""),
        rooms=_coerce_rooms(raw.get("rooms", [])),
        dimensions=_coerce_dimensions(raw.get("dimensions", [])),
        work_items=_coerce_work_items(raw.get("work_items", [])),
        structural_notes=[str(n) for n in raw.get("structural_notes") or [] if n],
        uncertainties=[str(u) for u in raw.get("uncertainties") or [] if u],
        model_name=raw.get("model_name", ""),
        used_vision=raw.get("used_vision", False),
        fallback_reason=raw.get("fallback_reason"),
        usage=raw.get("usage"),
        document_subtype=str(raw.get("document_subtype") or "other"),
        classification_confidence=raw.get("classification_confidence", 0.0),
    )


class FigureTile(BaseModel):
    label: str = ""
    image_base64: str


class PrintedFiguresRequest(BaseModel):
    tiles: list[FigureTile]


class PrintedFiguresResponse(BaseModel):
    figures: dict[str, list[dict[str, str | int | None]]]
    tiles_read: int
    tiles_failed: int
    model_name: str = ""
    usage: dict[str, int] | None = None
    error: str | None = None


@router.post("/printed-figures", response_model=PrintedFiguresResponse)
def printed_figures(
    payload: PrintedFiguresRequest,
    _authorized: Annotated[None, Depends(require_api_key)],
) -> PrintedFiguresResponse:
    tiles = [tile.model_dump() for tile in payload.tiles[:MAX_TILES]]
    return PrintedFiguresResponse(**read_printed_figures(tiles))
