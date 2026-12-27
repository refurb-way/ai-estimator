"""Realistic pictures of a room from its plain 3D (refurbway designer, "Make a photo") and colours read from a photo.

One picture = one image call, one cheap check for invented things and, if the check finds any, one more try with the
mistakes named; the better of the two is returned together with what is still wrong. The answer never pretends: `checked`
is false when the check itself failed, and `problems` lists what the check still sees. Measured prices: an ordinary picture about 2.5
cents, one taken all the way round about 3.5, double with the second try; the check is under a tenth of a cent.

Trying it with the real model costs money: ask the owner first. The tests here use a stub."""

from __future__ import annotations

import base64
import io
import json
import logging
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field, field_validator

from app.config import settings
from app.services import room_picture, room_visual_prompts as prompts
from app.services.llm_params import llm_kwargs
from app.services.llm_usage import log_llm_usage
from app.services.openai_failures import is_account_problem
from app.services.retry import call_with_request_retries

if TYPE_CHECKING:
    from openai import OpenAI

logger = logging.getLogger(__name__)

IMAGE_MODEL = "gpt-image-2.5-sunburst"
TEXT_MODEL = "gpt-6-luna"
MODERATION_MODEL = "omni-moderation-latest"
IMAGE_TIMEOUT_SECONDS = 150
CHECK_TIMEOUT_SECONDS = 40
# The phone waits five minutes: a second try starts only while there is time for it, and both have to be drawn by DRAWN_BY.
REDO_NOT_AFTER_SECONDS = 100
DRAWN_BY_SECONDS = 200
# This service also answers the estimating app. A picture holds a thread for up to a couple of minutes, so only a few at a time.
MAX_AT_ONCE = 6

_HEX = re.compile(r"^#[0-9A-Fa-f]{6}$")


class ChosenFloor(BaseModel):
    code: str = Field(default="", max_length=40)
    pattern: str = Field(default="", max_length=40)
    hex: str = ""

    @field_validator("hex")
    @classmethod
    def _only_a_colour(cls, value: str) -> str:
        return value.upper() if _HEX.match(value) else ""


class RoomPhotoRequest(BaseModel):
    image_base64: str = Field(repr=False)
    view: Literal["around", "inside", "above"]
    style: str = Field(default="", max_length=40)
    floor: ChosenFloor | None = None
    furniture: list[str] = Field(default_factory=list, max_length=80)
    wishes: str = Field(default="", max_length=1000, repr=False)


class PictureProblem(BaseModel):
    kind: str
    thing: str
    place: str
    side: str = ""  # front/right/back/left of a picture taken all the way round
    item: str = ""  # the checking model's own English words; the app shows the codes in the person's language


class RoomPhotoResponse(BaseModel):
    # "llm": a real picture came back (the only answer that is counted). "refused": the wish or the picture is not allowed.
    # "mock": nothing was made, `code` says why.
    mode: Literal["llm", "refused", "mock"]
    code: str = ""
    image_base64: str | None = None
    checked: bool = False
    problems: list[PictureProblem] = Field(default_factory=list)
    tries: int = 0


class RoomColoursRequest(BaseModel):
    image_base64: str = Field(repr=False)


class FloorColour(BaseModel):
    type: str
    hex: str


class FurnitureColour(BaseModel):
    kind: str
    hex: str


class RoomColoursResponse(BaseModel):
    mode: Literal["llm", "refused", "mock"]
    code: str = ""
    walls: str | None = None
    floor: FloorColour | None = None
    furniture: list[FurnitureColour] = Field(default_factory=list)


class RefusedError(RuntimeError):
    """The provider's safety rules, or ours, do not allow this request."""


def _is_refusal(exc: BaseException) -> bool:
    return getattr(exc, "code", None) in {"moderation_blocked", "content_policy_violation"}


class RoomVisualService:
    def __init__(self) -> None:
        self.client: OpenAI | None = None
        self._places = threading.BoundedSemaphore(MAX_AT_ONCE)
        if settings.openai_api_key:
            from openai import OpenAI

            self.client = OpenAI(
                api_key=settings.openai_api_key, timeout=CHECK_TIMEOUT_SECONDS, max_retries=0
            )

    # ── A picture from the 3D ────────────────────────────────────────────────

    def photo(self, request: RoomPhotoRequest) -> RoomPhotoResponse:
        if request.style and request.style not in prompts.STYLES:
            return RoomPhotoResponse(mode="mock", code="unknown_style")
        try:
            render = room_picture.open_picture(room_picture.decode(request.image_base64))
        except room_picture.BadPictureError:
            return RoomPhotoResponse(mode="mock", code="bad_picture")
        if request.view == "around" and not room_picture.is_all_round(render):
            return RoomPhotoResponse(mode="mock", code="bad_picture")
        if self.client is None:
            return RoomPhotoResponse(mode="mock", code="not_configured")
        if not self._places.acquire(blocking=False):
            return RoomPhotoResponse(mode="mock", code="busy")
        try:
            return self._make(request, render)
        except RefusedError:
            return RoomPhotoResponse(mode="refused", code="refused")
        except Exception as exc:
            logger.exception("Room picture failed (view=%s)", request.view)
            return RoomPhotoResponse(
                mode="mock", code="unavailable" if is_account_problem(exc) else "failed"
            )
        finally:
            self._places.release()

    def _make(self, request: RoomPhotoRequest, render: Any) -> RoomPhotoResponse:
        started = perf_counter()
        wish = prompts.clean_wish(request.wishes)
        if wish:
            self._refuse_if_flagged(wish)
        around = request.view == "around"
        floor = (
            prompts.floor_text(request.floor.code, request.floor.pattern, request.floor.hex)
            if request.floor
            else None
        )
        prompt = prompts.picture_prompt(
            view=request.view,
            style=request.style,
            floor=floor,
            furniture=prompts.furniture_text(request.furniture),
            wish=wish,
        )
        png = room_picture.clean_png(render)

        def checked(picture: bytes) -> list[PictureProblem] | None:
            """None: could not be checked."""
            try:
                return self._check(
                    render, picture, around=around, style=request.style, floor=floor, wish=wish
                )
            except Exception:
                logger.exception("Room picture could not be checked")
                return None

        best = self._draw(png, prompt, around, IMAGE_TIMEOUT_SECONDS)
        problems, tries = checked(best), 1
        spent = perf_counter() - started
        if problems and spent < REDO_NOT_AFTER_SECONDS:
            redo = prompts.redo_prompt(prompt, _in_words(problems))
            try:
                second = self._draw(png, redo, around, min(IMAGE_TIMEOUT_SECONDS, DRAWN_BY_SECONDS - spent))
            except Exception:
                logger.exception("The second try of a room picture failed; keeping the first")
            else:
                tries = 2
                again = checked(second)
                # A second picture nobody could check is not better than a first one with known mistakes.
                if again is not None and len(again) <= len(problems):
                    best, problems = second, again
        logger.info(
            "Room picture made in %.0f s (view=%s style=%s tries=%d checked=%s problems=%d)",
            perf_counter() - started,
            request.view,
            request.style or "own",
            tries,
            problems is not None,
            len(problems or []),
        )
        return RoomPhotoResponse(
            mode="llm",
            image_base64=base64.b64encode(best).decode("ascii"),
            checked=problems is not None,
            problems=problems or [],
            tries=tries,
        )

    def _refuse_if_flagged(self, wish: str) -> None:
        """A wish nobody could check is not sent on either: the error goes up and nothing is made."""
        assert self.client is not None
        client = self.client
        answer = call_with_request_retries(
            lambda: client.moderations.create(model=MODERATION_MODEL, input=wish), label="Wish check"
        )
        if any(result.flagged for result in answer.results):
            raise RefusedError("wish")

    def _draw(self, png: bytes, prompt: str, around: bool, timeout: float) -> bytes:
        assert self.client is not None
        file = io.BytesIO(png)
        file.name = "view.png"
        try:
            answer = self.client.images.edit(
                model=IMAGE_MODEL,
                image=file,
                prompt=prompt,
                size="3840x1920" if around else "auto",
                quality="medium",
                output_format="jpeg",
                timeout=timeout,
            )
        except Exception as exc:
            if _is_refusal(exc):
                raise RefusedError("picture") from exc
            raise
        log_llm_usage("room_visual_picture", getattr(answer, "usage", None))
        data = answer.data or []
        if not data or not data[0].b64_json:
            raise RuntimeError("The model returned no picture.")
        picture = base64.b64decode(data[0].b64_json)
        if around and not room_picture.is_all_round(room_picture.open_picture(picture)):
            raise RuntimeError("The model returned an ordinary picture instead of one taken all the way round.")
        return picture

    # ── The check ────────────────────────────────────────────────────────────

    def _check(
        self, render: Any, picture: bytes, *, around: bool, style: str, floor: str | None, wish: str
    ) -> list[PictureProblem]:
        photo = room_picture.open_picture(picture)
        text = prompts.check_prompt(style=style, floor=floor, wish=wish, part=around)
        if not around:
            return self._compare(text, room_picture.small_jpeg(render), room_picture.small_jpeg(photo))
        pairs = list(zip(room_picture.cut_views(render), room_picture.cut_views(photo), strict=True))
        with ThreadPoolExecutor(max_workers=len(pairs)) as pool:
            found = list(pool.map(lambda pair: self._compare(text, *pair), pairs))
        # A thin strip of floor often misleads: another floor is believed only when it is seen from two sides or more.
        floor_seen = sum(any(p.kind == "floor_material" for p in one) for one in found)
        problems: list[PictureProblem] = []
        floor_said = False
        for side, one in zip(room_picture.SIDES, found, strict=True):
            for problem in one:
                if problem.kind == "floor_material":
                    if floor_seen < 2 or floor_said:
                        continue
                    floor_said = True
                problems.append(problem.model_copy(update={"side": side}))
        return problems

    def _compare(self, text: str, render: bytes, photo: bytes) -> list[PictureProblem]:
        answer = self._ask(text, [render, photo], "photo_review", prompts.CHECK_SCHEMA)
        return [
            PictureProblem(kind=p["kind"], thing=p["thing"], place=p["place"], item=p["item"][:120])
            for p in answer["c_problems"]
            if p["kind"] in prompts.PROBLEM_KINDS
        ][:12]

    # ── Colours from a photo of a real room ──────────────────────────────────

    def colours(self, request: RoomColoursRequest) -> RoomColoursResponse:
        try:
            photo = room_picture.open_picture(room_picture.decode(request.image_base64))
        except room_picture.BadPictureError:
            return RoomColoursResponse(mode="mock", code="bad_picture")
        if self.client is None:
            return RoomColoursResponse(mode="mock", code="not_configured")
        try:
            answer = self._ask(
                prompts.COLOURS_PROMPT,
                [room_picture.small_jpeg(photo)],
                "room_colours",
                prompts.COLOURS_SCHEMA,
            )
        except Exception as exc:
            if _is_refusal(exc):
                return RoomColoursResponse(mode="refused", code="refused")
            logger.exception("Reading colours from a photo failed")
            return RoomColoursResponse(
                mode="mock", code="unavailable" if is_account_problem(exc) else "failed"
            )
        if not answer["is_room"]:
            return RoomColoursResponse(mode="mock", code="not_a_room")
        floor = answer["floor"]
        kinds: set[str] = set()
        furniture = []
        for thing in answer["furniture"]:
            if thing["kind"] in prompts.FURNITURE and thing["kind"] not in kinds and _HEX.match(thing["hex"]):
                kinds.add(thing["kind"])
                furniture.append(FurnitureColour(kind=thing["kind"], hex=thing["hex"].upper()))
        return RoomColoursResponse(
            mode="llm",
            walls=answer["walls"].upper() if _HEX.match(answer["walls"]) else None,
            floor=FloorColour(type=floor["type"], hex=floor["hex"].upper()) if _HEX.match(floor["hex"]) else None,
            furniture=furniture,
        )

    def _ask(self, text: str, pictures: list[bytes], name: str, schema: dict) -> dict:
        assert self.client is not None
        content: list[dict] = [{"type": "input_text", "text": text}]
        content += [
            {
                "type": "input_image",
                "image_url": "data:image/jpeg;base64," + base64.b64encode(p).decode("ascii"),
            }
            for p in pictures
        ]
        client = self.client
        answer = call_with_request_retries(
            lambda: client.responses.create(
                store=False,  # OpenAI keeps no answer history of it
                model=TEXT_MODEL,
                input=[{"role": "user", "content": content}],
                text={"format": {"type": "json_schema", "name": name, "strict": True, "schema": schema}},
                **llm_kwargs(TEXT_MODEL, api="responses", max_tokens=3000),
            ),
            label=name,
        )
        log_llm_usage(name, getattr(answer, "usage", None))
        return json.loads(answer.output_text)


_KIND_WORDS = {
    "extra_furniture": "invented",
    "missing_furniture": "missing",
    "moved_furniture": "in the wrong place",
    "window_or_door": "window or door not as in the render",
    "room_shape": "room shape changed",
    "floor_material": "wrong floor",
}


def _in_words(problems: list[PictureProblem]) -> list[str]:
    """For the second try: the checking model's words, on one line and without quotes."""
    return [
        f"{_KIND_WORDS[p.kind]}: {prompts.clean_wish(p.item) or p.thing}"
        + (f" ({p.side} of the viewer)" if p.side else "")
        for p in problems
    ]
