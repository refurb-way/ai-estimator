"""Opening, shrinking and cutting the pictures of a room (no model calls here)."""

from __future__ import annotations

import base64
import binascii
import io
import math

import numpy as np
from PIL import Image

MAX_SIDE = 4096
MAX_BYTES = 12_000_000
CHECK_SIDE = 1024
VIEW_SIDE = 896
SIDES = ("front", "right", "back", "left")


class BadPictureError(ValueError):
    """What came in is not a picture this service will send on."""


def decode(picture_base64: str) -> bytes:
    if len(picture_base64) > MAX_BYTES * 4 // 3 + 4:
        raise BadPictureError("too large")
    try:
        return base64.b64decode(picture_base64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise BadPictureError("not base64") from exc


def open_picture(data: bytes) -> Image.Image:
    """Only JPEG and PNG, and the size is read from the header before the whole picture is unpacked."""
    try:
        picture = Image.open(io.BytesIO(data), formats=("JPEG", "PNG"))
        if max(picture.size) > MAX_SIDE or min(picture.size) < 64:
            raise BadPictureError("wrong size")
        picture.load()
    except BadPictureError:
        raise
    except Exception as exc:
        raise BadPictureError("not a picture") from exc
    return picture.convert("RGB")


def jpeg(picture: Image.Image, quality: int = 85) -> bytes:
    out = io.BytesIO()
    picture.save(out, "JPEG", quality=quality)
    return out.getvalue()


def clean_png(picture: Image.Image) -> bytes:
    """The picture without anything that travelled in the file beside it (place, camera, time)."""
    out = io.BytesIO()
    Image.fromarray(np.asarray(picture)).save(out, "PNG")
    return out.getvalue()


def small_jpeg(picture: Image.Image, side: int = CHECK_SIDE) -> bytes:
    copy = picture.copy()
    copy.thumbnail((side, side), Image.Resampling.LANCZOS)
    return jpeg(copy)


def is_all_round(picture: Image.Image) -> bool:
    return abs(picture.width / picture.height - 2) < 0.02


def cut_views(picture: Image.Image, side: int = VIEW_SIDE) -> list[bytes]:
    """Four ordinary views (front, right, back, left) out of a picture taken all the way round.

    On the unrolled picture things are small and bent, and an extra chair slipped past the check. Each view covers 110
    degrees, so neighbours overlap, and looks slightly down: furniture stands on the floor."""
    pano = np.asarray(picture)
    height, width = pano.shape[:2]
    half, pitch = math.tan(math.radians(55)), -0.25
    line = ((np.arange(side, dtype=np.float32) + 0.5) / side * 2 - 1) * half
    px, py = np.meshgrid(line, -line)
    dy = py * math.cos(pitch) + math.sin(pitch)
    dz = py * math.sin(pitch) - math.cos(pitch)
    up = np.arcsin(dy / np.sqrt(px * px + dy * dy + dz * dz))
    rows = np.clip(((0.5 - up / math.pi) * height).astype(np.int32), 0, height - 1)
    across = np.arctan2(px, -dz)
    views = []
    for turn in range(4):
        u = ((across + turn * math.pi / 2) / (2 * math.pi) + 0.5) % 1.0
        columns = np.clip((u * width).astype(np.int32), 0, width - 1)
        views.append(jpeg(Image.fromarray(pano[rows, columns])))
    return views
