from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends

from app.security import require_api_key
from app.services.room_works_service import (
    RoomWorksRequest,
    RoomWorksResponse,
    works_from_text,
)

router = APIRouter(prefix="/v1/room-works", tags=["room-works"])


@router.post("/from-text", response_model=RoomWorksResponse)
def room_works_from_text(
    payload: RoomWorksRequest,
    _authorized: Annotated[None, Depends(require_api_key)],
) -> RoomWorksResponse:
    return works_from_text(payload)
