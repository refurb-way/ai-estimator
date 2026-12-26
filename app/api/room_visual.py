from __future__ import annotations

from fastapi import APIRouter, Depends

from app.security import require_api_key
from app.services.room_visual_service import (
    RoomColoursRequest,
    RoomColoursResponse,
    RoomPhotoRequest,
    RoomPhotoResponse,
    RoomVisualService,
)

router = APIRouter(prefix="/v1/room-visual", tags=["room-visual"])

_service = RoomVisualService()


@router.post("/photo", response_model=RoomPhotoResponse, dependencies=[Depends(require_api_key)])
def make_room_photo(request: RoomPhotoRequest) -> RoomPhotoResponse:
    """A realistic picture made from the plain 3D of a room, checked for things the 3D does not have."""
    return _service.photo(request)


@router.post("/colours", response_model=RoomColoursResponse, dependencies=[Depends(require_api_key)])
def read_room_colours(request: RoomColoursRequest) -> RoomColoursResponse:
    """The colours of walls, floor and furniture in a photo of a real room."""
    return _service.colours(request)
